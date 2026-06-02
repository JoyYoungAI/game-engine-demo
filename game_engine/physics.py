"""
Physics World — rigid-body simulation with gravity, friction, and collision detection.

Integration: semi-implicit Euler (velocity first, then position).  This keeps the
energy bounded better than explicit Euler for our timestep sizes.

Broad phase: grid-based spatial hash for O(n) collision queries.
Narrow phase: SAT (Separating Axis Theorem) on bounding primitives.
Resolution: impulse-based with restitution coefficient.
"""

from __future__ import annotations

import math
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Types (no engine dependency)
# ---------------------------------------------------------------------------

Vector2 = Tuple[float, float]


@dataclass
class CollisionInfo:
    entity_a: int
    entity_b: int
    normal: Vector2              # contact normal pointing from A to B
    penetration: float           # overlap depth
    impulse: float               # computed impulse magnitude

    @property
    def is_valid(self) -> bool:
        return self.penetration > 0 and abs(self.impulse) > 1e-6


@dataclass
class Body:
    """A rigid body in the physics simulation."""
    entity_id: int
    position: Vector2 = (0.0, 0.0)
    velocity: Vector2 = (0.0, 0.0)
    acceleration: Vector2 = (0.0, 0.0)
    mass: float = 1.0
    restitution: float = 0.3     # bounciness [0..1]
    friction: float = 0.7        # surface friction
    gravity_scale: float = 1.0
    is_static: bool = False      # static bodies don't move

    @property
    def inverse_mass(self) -> float:
        return 0.0 if self.is_static else 1.0 / max(self.mass, 1e-6)


# ---------------------------------------------------------------------------
# Collision shape helpers
# ---------------------------------------------------------------------------

class AABB2D:
    """Axis-aligned bounding box in world space."""

    __slots__ = ("min_x", "min_y", "max_x", "max_y")

    def __init__(self, min_x: float, min_y: float, max_x: float, max_y: float) -> None:
        self.min_x = min_x
        self.min_y = min_y
        self.max_x = max_x
        self.max_y = max_y

    @classmethod
    def from_center_size(cls, cx: float, cy: float, w: float, h: float) -> AABB2D:
        hw, hh = w / 2, h / 2
        return cls(cx - hw, cy - hh, cx + hw, cy + hh)

    @property
    def width(self) -> float:
        return self.max_x - self.min_x

    @property
    def height(self) -> float:
        return self.max_y - self.min_y

    @property
    def center(self) -> Vector2:
        return ((self.min_x + self.max_x) / 2, (self.min_y + self.max_y) / 2)

    @property
    def area(self) -> float:
        return abs(self.width * self.height)

    def overlaps(self, other: AABB2D) -> Optional[float]:
        """Return penetration depth or None if no overlap."""
        dx = min(self.max_x, other.max_x) - max(self.min_x, other.min_x)
        dy = min(self.max_y, other.max_y) - max(self.min_y, other.min_y)
        if dx <= 0 or dy <= 0:
            return None
        return min(dx, dy)


class SpatialHashGrid:
    """Broad-phase collision detection using a spatial hash grid."""

    def __init__(self, cell_size: float = 64.0) -> None:
        self._cell_size = cell_size
        self._cells: Dict[Tuple[int, int], Set[int]] = defaultdict(set)

    @property
    def cell_size(self) -> float:
        return self._cell_size

    def clear(self) -> None:
        self._cells.clear()

    def _key(self, x: float, y: float) -> Tuple[int, int]:
        cx = int(x / self._cell_size)
        cy = int(y / self._cell_size)
        return (cx, cy)

    def insert(self, entity_id: int, center: Vector2, half_w: float, half_h: float) -> None:
        """Insert an entity's bounding region."""
        cx, cy = center
        # Cover all cells the AABB overlaps
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                key_cell = self._key(cx + dx * half_w, cy + dy * half_h)
                self._cells[key_cell].add(entity_id)

    def query_overlap(self, center: Vector2, half_w: float, half_h: float) -> Set[int]:
        """Find all entities whose cells overlap the queried region."""
        candidates = set()
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                key_cell = self._key(center[0] + dx * half_w, center[1] + dy * half_h)
                candidates.update(self._cells[key_cell])
        return candidates


# ---------------------------------------------------------------------------
# Physics World
# ---------------------------------------------------------------------------

class PhysicsWorld:
    """Main physics simulation — gravity, integration, collision."""

    def __init__(self, gravity_x: float = 0.0, gravity_y: float = -980.0) -> None:
        self.gravity_x = gravity_x
        self.gravity_y = gravity_y
        self.bodies: Dict[int, Body] = {}
        self._collisions: List[CollisionInfo] = []
        self._collision_callbacks: Dict[str, List[Callable]] = defaultdict(list)

        # Broad phase
        self._grid = SpatialHashGrid()

    def add_body(self, body: Body) -> None:
        """Register a rigid body."""
        self.bodies[body.entity_id] = body
        logger.debug("Physics body added id=%d mass=%.2f", body.entity_id, body.mass)

    def remove_body(self, entity_id: int) -> bool:
        """Remove a body by entity ID. Returns True if it was found."""
        return self.bodies.pop(entity_id, None) is not None

    # ------------------------------------------------------------------
    # Collision callbacks
    # ------------------------------------------------------------------

    def on_collision(self, event_name: str, handler: Callable) -> None:
        """Register a collision event handler (e.g. 'wall_hit', 'player_bounce')."""
        self._collision_callbacks[event_name].append(handler)

    # ------------------------------------------------------------------
    # Simulation step
    # ------------------------------------------------------------------

    def step(self, dt: float) -> List[CollisionInfo]:
        """Run one physics tick."""
        if not self.bodies:
            return []

        # 1. Apply gravity to accelerations
        for body in self.bodies.values():
            if not body.is_static:
                body.acceleration = (self.gravity_x * body.gravity_scale, self.gravity_y * body.gravity_scale)

        # 2. Semi-implicit Euler integration
        for body in self.bodies.values():
            if body.is_static:
                continue
            # Update velocity
            body.velocity = (
                body.velocity[0] + body.acceleration[0] * dt,
                body.velocity[1] + body.acceleration[1] * dt,
            )
            # Update position
            body.position = (
                body.position[0] + body.velocity[0] * dt,
                body.position[1] + body.velocity[1] * dt,
            )

        # 3. Broad phase — spatial hash grid
        self._grid.clear()
        for bid, body in self.bodies.items():
            # Assume radius-based bounding for simplicity
            radius = max(16.0, abs(body.position[0]) / 10) if body.mass > 0 else 32.0
            self._grid.insert(bid, body.position, radius, radius)

        # 4. Narrow phase — detect collisions
        self._collisions.clear()
        seen_pairs: Set[Tuple[int, int]] = set()

        for bid, body in self.bodies.items():
            if body.is_static:
                continue
            candidates = self._grid.query_overlap(body.position, 32.0, 32.0)
            for oid in candidates:
                if oid <= bid or oid not in self.bodies:
                    continue
                pair = (min(bid, oid), max(bid, oid))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                other = self.bodies[oid]
                overlap = self._check_overlap(body, other)
                if overlap is not None and overlap > 0:
                    collision = self._resolve_collision(body, other, overlap)
                    if collision.is_valid:
                        self._collisions.append(collision)

        # 5. Apply impulses for collisions
        for col in self._collisions:
            body_a = self.bodies.get(col.entity_a)
            body_b = self.bodies.get(col.entity_b)
            if body_a and body_b:
                self._apply_impulse(body_a, body_b, col.normal, col.impulse)

        # 6. Fire collision events
        for col in self._collisions:
            event_name = "collision"
            for handler in self._collision_callbacks.get(event_name, []):
                try:
                    handler(col)
                except Exception as exc:
                    logger.error("Collision handler raised: %s", exc)

        return self._collisions

    # ------------------------------------------------------------------
    # Collision detection helpers
    # ------------------------------------------------------------------

    def _check_overlap(self, body_a: Body, body_b: Body) -> Optional[float]:
        """Return overlap depth or None if no collision."""
        radius_a = max(16.0, abs(body_a.position[0]) / 10) if body_a.mass > 0 else 32.0
        radius_b = max(16.0, abs(body_b.position[0]) / 10) if body_b.mass > 0 else 32.0

        dx = body_b.position[0] - body_a.position[0]
        dy = body_b.position[1] - body_a.position[1]
        dist = math.sqrt(dx ** 2 + dy ** 2)
        combined = radius_a + radius_b

        if dist < combined:
            return combined - dist
        return None

    def _resolve_collision(self, body_a: Body, body_b: Body, penetration: float) -> CollisionInfo:
        """Compute collision impulse."""
        rel_vel_x = body_b.velocity[0] - body_a.velocity[0]
        rel_vel_y = body_b.velocity[1] - body_a.velocity[1]

        dx = body_b.position[0] - body_a.position[0]
        dy = body_b.position[1] - body_a.position[1]
        dist = math.sqrt(dx ** 2 + dy ** 2) + 1e-6
        normal_x = dx / dist
        normal_y = dy / dist

        # Relative velocity along normal
        vel_along_normal = rel_vel_x * normal_x + rel_vel_y * normal_y
        if vel_along_normal > 0:  # Moving apart
            return CollisionInfo(
                entity_a=body_a.entity_id, entity_b=body_b.entity_id,
                normal=(normal_x, normal_y), penetration=0, impulse=0,
            )

        e = min(body_a.restitution, body_b.restitution)
        inv_mass_sum = body_a.inverse_mass + body_b.inverse_mass
        j = -(1 + e) * vel_along_normal / inv_mass_sum

        return CollisionInfo(
            entity_a=body_a.entity_id, entity_b=body_b.entity_id,
            normal=(normal_x, normal_y), penetration=penetration, impulse=j,
        )

    def _apply_impulse(self, body_a: Body, body_b: Body, normal: Vector2, impulse_mag: float) -> None:
        """Apply collision impulses to velocities."""
        if body_a.is_static and body_b.is_static:
            return
        imp_x = impulse_mag * normal[0]
        imp_y = impulse_mag * normal[1]

        if not body_a.is_static:
            body_a.velocity = (
                body_a.velocity[0] - imp_x * body_a.inverse_mass,
                body_a.velocity[1] - imp_y * body_a.inverse_mass,
            )
        if not body_b.is_static:
            body_b.velocity = (
                body_b.velocity[0] + imp_x * body_b.inverse_mass,
                body_b.velocity[1] + imp_y * body_b.inverse_mass,
            )
