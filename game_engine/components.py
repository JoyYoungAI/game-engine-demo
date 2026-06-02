"""
Component definitions — concrete dataclasses that store game state.

These are *pure data* with no methods beyond construction. They live in their own
module so the ECS core stays completely decoupled from domain logic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .core.ecs import Component


# ---------------------------------------------------------------------------
# Transform — position, rotation, scale (the most common component)
# ---------------------------------------------------------------------------

@dataclass
class TransformComponent(Component):
    _component_type: str = "Transform"

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    rotation_z: float = 0.0       # 2D rotation (radians)
    scale_x: float = 1.0
    scale_y: float = 1.0

    @property
    def position(self) -> Tuple[float, float]:
        return (self.x, self.y)

    @position.setter
    def position(self, pos: Tuple[float, float]) -> None:
        self.x, self.y = pos

    @property
    def rotated_x(self) -> float:
        """Return x-coordinate transformed by rotation + scale."""
        return self.scale_x * (self.x * math.cos(self.rotation_z) - self.y * math.sin(self.rotation_z))

    @property
    def rotated_y(self) -> float:
        return self.scale_y * (self.x * math.sin(self.rotation_z) + self.y * math.cos(self.rotation_z))

    @property
    def size(self) -> Tuple[float, float]:
        return (self.scale_x, self.scale_y)


# ---------------------------------------------------------------------------
# Physics — velocity and acceleration
# ---------------------------------------------------------------------------

@dataclass
class VelocityComponent(Component):
    _component_type: str = "Velocity"
    vx: float = 0.0
    vy: float = 0.0

    @property
    def speed(self) -> float:
        return math.sqrt(self.vx ** 2 + self.vy ** 2)

    @property
    def direction(self) -> Tuple[float, float]:
        """Normalized direction vector."""
        s = self.speed
        if s == 0:
            return (1.0, 0.0)
        return (self.vx / s, self.vy / s)


@dataclass
class AccelerationComponent(Component):
    _component_type: str = "Acceleration"
    ax: float = 0.0
    ay: float = 0.0


# ---------------------------------------------------------------------------
# Collider — collision geometry
# ---------------------------------------------------------------------------

@dataclass
class AABB(Component):
    """Axis-aligned bounding box (relative to the entity's center)."""
    _component_type: str = "AABB"
    width: float = 32.0
    height: float = 32.0

    def get_rect(self) -> RectLike:
        """Return a (x, y, w, h) tuple in world space."""
        return (-self.width / 2, -self.height / 2, self.width, self.height)

    @property
    def area(self) -> float:
        return abs(self.width * self.height)


@dataclass
class CircleCollider(Component):
    _component_type: str = "Circle"
    radius: float = 16.0

    @property
    def diameter(self) -> float:
        return self.radius * 2


# ---------------------------------------------------------------------------
# Rendering — visual representation
# ---------------------------------------------------------------------------

@dataclass
class SpriteComponent(Component):
    _component_type: str = "Sprite"
    color: Tuple[int, int, int] = (255, 255, 255)     # RGB
    width: float = 32.0
    height: float = 32.0
    shape: str = "rect"                                  # "rect", "circle", "line"
    outline_color: Optional[Tuple[int, int, int]] = None
    layer: int = 0                                       # draw order

    def get_render_size(self) -> Tuple[float, float]:
        return (self.width, self.height)


@dataclass
class AnimationComponent(Component):
    _component_type: str = "Animation"
    frames: List[Tuple[int, int, int]] = field(default_factory=list)  # list of RGB colors
    frame_duration: float = 0.1                            # seconds per frame
    loop: bool = True
    current_frame_index: int = 0
    elapsed: float = 0.0

    def tick(self, dt: float) -> Tuple[int, int, int]:
        """Advance animation by dt. Returns the current frame color."""
        self.elapsed += dt
        while self.elapsed >= self.frame_duration:
            self.elapsed -= self.frame_duration
            self.current_frame_index += 1
            if self.loop and self.current_frame_index >= len(self.frames):
                self.current_frame_index = 0
        return self.frames[self.current_frame_index]


# ---------------------------------------------------------------------------
# Behavior — game-specific logic
# ---------------------------------------------------------------------------

@dataclass
class HealthComponent(Component):
    _component_type: str = "Health"
    current: float = 100.0
    maximum: float = 100.0
    dead: bool = False

    def take_damage(self, amount: float) -> None:
        self.current = max(0.0, self.current - amount)
        if self.current <= 0:
            self.dead = True

    def heal(self, amount: float) -> None:
        self.current = min(self.maximum, self.current + amount)


@dataclass
class ScoreComponent(Component):
    _component_type: str = "Score"
    value: int = 0

    def add(self, delta: int) -> None:
        self.value += delta


@dataclass
class ColliderGroup(Component):
    """Groups collision shapes by category for broad-phase filtering."""
    _component_type: str = "ColliderGroup"
    group_name: str = "default"  # e.g., "player", "enemy", "wall"
    collide_mask: int = 0xFFFFFFFF


# ---------------------------------------------------------------------------
# Type aliases (no pygame dependency)
# ---------------------------------------------------------------------------

RectLike = Tuple[float, float, float, float]  # x, y, w, h
