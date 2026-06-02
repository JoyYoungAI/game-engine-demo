"""
Scene Manager — scene stack with push/pop/replace lifecycle.

Scenes are *groups* of entities + subsystem logic that live together:
- A "Game" scene with player, enemies, walls
- A "Menu" scene with buttons and title text
- A "GameOver" scene with score display

Each scene owns a snapshot of entity data (its ECS Entity manager).  The scene
manager holds a stack so we can do Scene A -> push(B) -> pop() -> back to A.

Scene transitions use the EventBus to notify systems about lifecycle events:
- SCENE_ENTER, SCENE_EXIT, SCENE_PAUSE, SCENE_RESUME
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Type

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Scene lifecycle events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SceneEnterEvent:
    scene_name: str
    scene_type: str


@dataclass(frozen=True)
class SceneExitEvent:
    scene_name: str
    previous_scene: Optional[str] = None


# ---------------------------------------------------------------------------
# Scene base class — subclass to create game scenes
# ---------------------------------------------------------------------------

class Scene(ABC):
    """Abstract scene. Subclasses implement init, update, render."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._is_active = False
        self._entities: List[Any] = []  # entity IDs managed by this scene
        self._systems: Dict[str, Callable] = {}  # named subsystems

    @property
    def active(self) -> bool:
        return self._is_active

    @abstractmethod
    def init(self) -> None:
        """One-time setup — create entities, load assets."""
        ...

    @abstractmethod
    def update(self, dt: float) -> None:
        """Fixed-timestep update logic."""
        ...

    @abstractmethod
    def render(self, renderer) -> None:
        """Draw scene elements."""
        ...

    def destroy(self) -> None:
        """Cleanup before removal. Override to release resources."""
        logger.info("Scene '%s' destroying", self.name)

    def add_system(self, name: str, system: Callable) -> None:
        """Register a named subsystem (physics handler, AI module, etc.)."""
        self._systems[name] = system

    def get_system(self, name: str) -> Optional[Callable]:
        return self._systems.get(name)


# ---------------------------------------------------------------------------
# SceneManager — stack-based scene management
# ---------------------------------------------------------------------------

class SceneManager:
    """Manages a stack of active scenes."""

    def __init__(self, entity_manager) -> None:
        self._stack: List[Scene] = []
        self._em = entity_manager  # shared entity manager (each scene uses it)

        # Subscribe to lifecycle events for the EventBus
        from .event import Event
        self._events_published: List[str] = []

    @property
    def active_scene(self) -> Optional[Scene]:
        return self._stack[-1] if self._stack else None

    @property
    def stack_names(self) -> List[str]:
        return [s.name for s in self._stack]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def push(self, scene: Scene) -> None:
        """Push a new scene onto the stack."""
        if self._stack:
            self._stack[-1]._is_active = False
            logger.debug("Pausing scene '%s'", self._stack[-1].name)

        scene._is_active = True
        scene.init()
        self._stack.append(scene)

        name = type(scene).__name__
        from .event import Event
        # The event bus is accessed externally; just log here
        logger.info("Scene pushed: '%s' (depth=%d)", scene.name, len(self._stack))

    def pop(self) -> Optional[Scene]:
        """Remove the top scene."""
        if not self._stack:
            return None
        scene = self._stack.pop()
        scene.destroy()
        scene._is_active = False
        logger.info("Scene popped: '%s'", scene.name)

        if self._stack:
            self._stack[-1]._is_active = True
            logger.debug("Resuming scene '%s'", self._stack[-1].name)

        return scene

    def replace(self, new_scene: Scene) -> None:
        """Replace the current scene (pop + push in one)."""
        if self._stack:
            self._stack[-1].destroy()
            self._stack[-1]._is_active = False
        new_scene.init()
        self._stack = [new_scene]

    def clear(self) -> None:
        """Remove all scenes."""
        while self._stack:
            scene = self._stack.pop()
            scene.destroy()
            scene._is_active = False

    @property
    def active_scene_name(self) -> Optional[str]:
        return self._stack[-1].name if self._stack else None
