"""
Input Handler — keyboard & mouse state tracking with key-combo detection.

The handler polls pygame every frame and caches button states. Press/release
transitions are stored so systems can react to the exact frame a key was
pressed (not just that it's currently held down).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MouseEvent:
    kind: str  # "mouse_move", "button_press", "button_release"
    x: int
    y: int
    button: int = 0          # 0=move, 1=left, 2=middle, 3=right
    delta_x: int = 0
    delta_y: int = 0


@dataclass(frozen=True)
class KeyCombo:
    """A named key combination like 'Ctrl+C'."""
    name: str
    keys: FrozenSet[int]     # pygame key constants


class InputHandler:
    """Tracks keyboard and mouse state across frames."""

    def __init__(self) -> None:
        self._keys_down: Set[int] = set()           # currently held
        self._keys_just_pressed: Set[int] = set()   # pressed this frame
        self._keys_just_released: Set[int] = set()   # released this frame

        self._mouse_x: int = 0
        self._mouse_y: int = 0
        self._last_mouse_x: int = 0
        self._last_mouse_y: int = 0
        self._mouse_buttons: Dict[int, bool] = {}   # button -> is_down
        self._mouse_events: List[MouseEvent] = []

        self._key_combos: Dict[str, KeyCombo] = {}

    # ------------------------------------------------------------------
    # Frame sync — called every frame from pygame events
    # ------------------------------------------------------------------

    # Event type constants (mirrors pygame.event) so we can work without import.
    _KEYDOWN = 2
    _KEYUP = 3
    _MOUSEMOTION = 4
    _MOUSEBUTTONDOWN = 5
    _MOUSEBUTTONUP = 6

    def process_pygame_event(self, event) -> None:
        """Forward a pygame.event.Event (or any object with .type / .key / .pos) into the handler."""
        etype = event.type
        if etype == self._KEYDOWN:
            self._keys_down.add(event.key)
            self._keys_just_pressed.add(event.key)
            for name, combo in self._key_combos.items():
                if combo.keys.issubset(self._keys_down):
                    logger.info("Key combo triggered: %s", name)
        elif etype == self._KEYUP:
            self._keys_down.discard(event.key)
            self._keys_just_released.add(event.key)
        elif etype == self._MOUSEMOTION:
            self._last_mouse_x, self._last_mouse_y = self._mouse_x, self._mouse_y
            self._mouse_x, self._mouse_y = event.pos
            self._mouse_events.append(MouseEvent(
                kind="mouse_move",
                x=self._mouse_x, y=self._mouse_y,
                delta_x=event.rel[0], delta_y=event.rel[1],
            ))
        elif etype == self._MOUSEBUTTONDOWN:
            self._mouse_buttons[event.button] = True
            self._mouse_events.append(MouseEvent(
                kind="button_press", x=self._mouse_x, y=self._mouse_y,
                button=event.button,
            ))
        elif event.type == pygame.MOUSEBUTTONUP:
            self._mouse_buttons[event.button] = False
            self._mouse_events.append(MouseEvent(
                kind="button_release", x=self._mouse_x, y=self._mouse_y,
                button=event.button,
            ))

    def update(self) -> None:
        """Advance frame — clears transient state."""
        self._last_mouse_x, self._last_mouse_y = self._mouse_x, self._mouse_y
        self._keys_just_pressed.clear()
        self._keys_just_released.clear()
        self._mouse_events.clear()

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def is_down(self, key: int) -> bool:
        return key in self._keys_down

    def just_pressed(self, key: int) -> bool:
        return key in self._keys_just_pressed

    def just_released(self, key: int) -> bool:
        return key in self._keys_just_released

    @property
    def mouse_x(self) -> int:
        return self._mouse_x

    @property
    def mouse_y(self) -> int:
        return self._mouse_y

    @property
    def mouse_delta(self) -> Tuple[int, int]:
        return (self._mouse_x - self._last_mouse_x, self._mouse_y - self._last_mouse_y)

    @property
    def mouse_events(self) -> List[MouseEvent]:
        return list(self._mouse_events)

    # ------------------------------------------------------------------
    # Key combos
    # ------------------------------------------------------------------

    def register_combo(self, name: str, keys: Set[int]) -> None:
        self._key_combos[name] = KeyCombo(name=name, keys=frozenset(keys))
