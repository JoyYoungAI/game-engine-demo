"""
Renderer — abstract drawing API with pygame fallback.

The renderer exposes a simple drawing surface that subsystems use for debugging:
- `fill_rect(x, y, w, h, color)`
- `draw_circle(cx, cy, r, color)`
- `draw_text(text, x, y, font_size, color)`
- `clear(color)`

It also renders entities' SpriteComponents (color blocks).  If pygame is not
available, all operations are no-ops — the engine still runs, just invisible.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DrawCommand:
    """Immutable drawing instruction."""
    type: str  # "rect", "circle", "text"
    x: float
    y: float
    color: Tuple[int, int, int]
    width: float = 0.0
    height: float = 0.0
    radius: float = 0.0
    text: str = ""
    font_size: int = 12


@dataclass(frozen=True)
class Camera:
    """Viewport and transform for the render pipeline."""
    x: float = 0.0
    y: float = 0.0
    width: float = 1280.0
    height: float = 720.0
    zoom: float = 1.0

    @property
    def aspect_ratio(self) -> float:
        return self.width / max(self.height, 1)

    @property
    def center(self) -> Tuple[float, float]:
        return (self.x + self.width / 2, self.y + self.height / 2)

    def screen_to_world(self, sx: float, sy: float) -> Tuple[float, float]:
        """Convert screen coordinates to world space."""
        wx = (sx - self.x) / self.zoom
        wy = (sy - self.y) / self.zoom
        return (wx, wy)

    def is_visible(self, cx: float, cy: float, radius: float) -> bool:
        """Frustum cull — is the entity within the viewport?"""
        half_w = radius * self.zoom
        half_h = radius * self.zoom
        return not (cx + half_w < self.x or cx - half_w > self.x + self.width or
                     cy + half_h < self.y or cy - half_h > self.y + self.height)


class Renderer:
    """Rendering pipeline — accumulates draw commands and flushes them."""

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self._screen_width = width
        self._screen_height = height
        self._draw_commands: List[DrawCommand] = []
        self._background_color = (30, 30, 46)  # dark blue-gray

        # Camera
        self.camera = Camera(x=0, y=-height / 2, width=width, height=height)

        # Pygame surface (lazy init)
        self._surface: Optional[Any] = None
        self._pygame_available = False

    def init(self) -> bool:
        """Initialize the rendering backend. Returns True if pygame is available."""
        try:
            import pygame
            pygame.init()
            pygame.display.set_mode((self._screen_width, self._screen_height), pygame.DOUBLEBUF)
            self._surface = pygame.display.get_surface()
            self._pygame_available = True
            logger.info("Renderer initialized (pygame)")
            return True
        except ImportError:
            logger.warning("Pygame not available — rendering as no-op")
            self._surface = None
            return False

    def shutdown(self) -> None:
        if self._pygame_available and hasattr(self, "_screen"):
            import pygame
            pygame.quit()

    # ------------------------------------------------------------------
    # Frame lifecycle
    # ------------------------------------------------------------------

    def begin_frame(self, dt: float) -> None:
        """Clear the buffer for a new frame."""
        self._draw_commands.clear()
        if self._surface is not None:
            self._surface.fill(self._background_color)

    def end_frame(self) -> None:
        """Present the frame (blit pygame surface)."""
        if self._pygame_available and self._surface is not None:
            import pygame
            pygame.display.flip()

    # ------------------------------------------------------------------
    # Drawing API
    # ------------------------------------------------------------------

    def fill_rect(self, x: float, y: float, w: float, h: float, color: Tuple[int, int, int]) -> None:
        cmd = DrawCommand(type="rect", x=x, y=y, width=w, height=h, color=color)
        self._draw_commands.append(cmd)

    def draw_circle(self, cx: float, cy: float, r: float, color: Tuple[int, int, int]) -> None:
        cmd = DrawCommand(type="circle", x=cx, y=cy, radius=r, color=color)
        self._draw_commands.append(cmd)

    def draw_text(self, text: str, x: float, y: float, font_size: int = 12, color: Tuple[int, int, int] = (255, 255, 255)) -> None:
        cmd = DrawCommand(type="text", x=x, y=y, text=text, font_size=font_size, color=color)
        self._draw_commands.append(cmd)

    def clear(self, color: Tuple[int, int, int]) -> None:
        self._background_color = color

    @property
    def draw_commands(self) -> List[DrawCommand]:
        return list(self._draw_commands)

    @property
    def is_available(self) -> bool:
        return self._pygame_available
