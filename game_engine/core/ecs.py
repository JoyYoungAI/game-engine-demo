"""
Entity Component System (ECS) implementation.

Design:
- Entities are opaque integer IDs, not objects. This keeps them lightweight
  and cache-friendly when iterating over component arrays.
- Components are plain data containers with no behavior — pure DTOs that
  store state only. A `transform.py` or similar module can provide base
  components (position, velocity, etc.).
- The EntityManager owns a *registry* of per-component-type storage. Each
  component type gets its own dict mapping entity_id -> component instance.
  This gives O(1) lookup by type and entity.
- ComponentMask is a bitmask used to quickly filter entities that possess
  all components of interest — the first-pass query before full iteration.

Why not a pure struct-of-arrays (SoA)?  Python's per-object overhead makes
dict lookups competitive with list indexing, and SoA brings complexity in
memory management. This hybrid dict-based approach keeps things simple while
still fast enough for our game scope.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple, Type, TypeVar, Generic, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Component base class
# ---------------------------------------------------------------------------

@runtime_checkable
class Component(Protocol):
    """All components must support these attributes."""

    _component_type: str


def _hash_component(c: Component) -> int:
    """Return a hash of all public dict items — used for equality checks."""
    data = tuple(sorted(getattr(c, "__dict__", {}).items()))
    return int(hashlib.md5(str(data).encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------------------
# ComponentMask — bitmask over component types
# ---------------------------------------------------------------------------

class ComponentMask:
    """Fixed-size bitset (32 bits by default) that marks which component
    types are present. Used for fast entity filtering."""

    def __init__(self, *, bits: int = 64) -> None:
        self._bits: int = 0
        self._total_bits = bits

    @classmethod
    def from_types(cls, component_types: List[Type["Component"]], max_types: int = 128) -> "ComponentMask":
        """Create a mask where each component type maps to a unique bit."""
        type_to_bit: Dict[str, int] = {}
        for i, t in enumerate(component_types):
            type_to_bit[t.__name__] = i
        mask = cls(bits=max_types)
        for t in component_types:
            mask._set_bit(type_to_bit[t.__name__])
        return mask

    def _set_bit(self, bit: int) -> None:
        if 0 <= bit < self._total_bits:
            self._bits |= (1 << bit)

    def matches(self, other: "ComponentMask") -> bool:
        """True when every bit set in *other* is also set in *self*."""
        return (self._bits & other._bits) == other._bits

    def __repr__(self) -> str:
        return f"ComponentMask({bin(self._bits)})"


# ---------------------------------------------------------------------------
# Entity — an opaque integer ID
# ---------------------------------------------------------------------------

Entity = int


class EntityManager:
    """Central registry for all entities and their components.

    The manager holds three parallel maps:
      - _components[type_id] -> {entity_id -> component}   per-type storage
      - _alive[entity_id]    -> bool                       entity lifecycle
      - _generation[entity_id]-> int                        reuse counter
    """

    def __init__(self) -> None:
        self._next_id: int = 0
        self._generations: Dict[Entity, int] = {}

        # Component storage: key is type name string
        self._components: Dict[str, Dict[Entity, Component]] = {}
        self._type_order: List[str] = []  # insertion order for determinism

        # All entity IDs ever created (liveness determined by component presence)
        self._all_ids: Set[Entity] = set()

    # ------------------------------------------------------------------
    # Entity lifecycle
    # ------------------------------------------------------------------

    def create_entity(self) -> Entity:
        """Spawn a new entity and return its ID.

        IDs start at 0 and increment monotonically. An entity is *alive* only
        after it has received at least one component.
        """
        eid: int = self._next_id
        self._next_id += 1
        self._all_ids.add(eid)
        self._generations[eid] = 1
        logger.debug("Entity created id=%d gen=%d", eid, self._generations[eid])
        return eid

    def destroy_entity(self, eid: Entity) -> bool:
        """Remove an entity. Returns True if it existed."""
        if not self.is_alive(eid):
            return False
        for cid in list(self._components.keys()):
            self._components[cid].pop(eid, None)
        self._generations[eid] += 1
        logger.debug("Entity destroyed id=%d", eid)
        return True

    def is_alive(self, eid: Entity) -> bool:
        """Check whether an entity still exists."""
        if eid not in self._all_ids:
            return False
        # An entity is alive iff it has at least one component or was just created
        generation = self._generations.get(eid, 0)
        has_components = any(eid in s for s in self._components.values())
        return has_components or (generation > 0)

    @property
    def alive_entities(self) -> Iterator[Entity]:
        """Yield all currently alive entity IDs."""
        for eid in self._all_ids:
            if self.is_alive(eid):
                yield eid

    def _is_valid(self, eid: Entity) -> bool:
        """Confirm an entity hasn't been overwritten by a newer one."""
        return eid in self._all_ids and self._generations.get(eid, 0) > 0

    # ------------------------------------------------------------------
    # Component operations
    # ------------------------------------------------------------------

    def add_component(self, eid: Entity, component: Component) -> bool:
        """Attach a component to an entity. Returns False if already present."""
        cid = type(component).__name__
        if not self.is_alive(eid):
            return False
        if cid not in self._components:
            self._components[cid] = {}
            self._type_order.append(cid)
        if eid in self._components[cid]:
            logger.warning("Component %s already attached to entity %d", cid, eid)
            return False
        self._components[cid][eid] = component
        logger.debug("Added component %s to entity %d", cid, eid)
        return True

    def remove_component(self, eid: Entity, component_type: Type[Component]) -> Optional[Component]:
        """Remove a specific component type from an entity."""
        cid = component_type.__name__
        if cid not in self._components:
            return None
        comp = self._components[cid].pop(eid, None)
        if comp is not None:
            logger.debug("Removed component %s from entity %d", cid, eid)
        return comp

    def get_component(self, eid: Entity, component_type: Type[Component]) -> Optional[Component]:
        """Fetch one component, or None."""
        cid = component_type.__name__
        storage = self._components.get(cid)
        if storage is None:
            return None
        return storage.get(eid)

    def get_components(self, eid: Entity, *component_types: Type[Component]) -> Tuple[Optional[Component], ...]:
        """Fetch multiple components at once. Returns (comp1, comp2, ...)."""
        return tuple(self.get_component(eid, t) for t in component_types)

    def has_component(self, eid: Entity, component_type: Type[Component]) -> bool:
        """Check if an entity possesses a given component type."""
        cid = component_type.__name__
        storage = self._components.get(cid)
        return storage is not None and eid in storage

    @property
    def component_types(self) -> List[str]:
        """List of registered component type names (insertion order)."""
        return list(self._type_order)

    # ------------------------------------------------------------------
    # Queries — the query engine
    # ------------------------------------------------------------------

    def query(
        self,
        *component_types: Type[Component],
        exclude: Optional[Tuple[Type[Component], ...]] = None,
    ) -> List[Tuple[Entity, ...]]:
        """Return list of (entity_id, comp1, comp2, ...) tuples matching the query.

        Components are returned in the same order as component_types. Entities that
        lack any of the requested components are skipped.

        Optional *exclude* filters out entities possessing those types.
        """
        type_names = [t.__name__ for t in component_types]
        exclude_names = {t.__name__ for t in (exclude or [])}

        results: List[Tuple[Entity, ...]] = []
        alive_ids = list(self.alive_entities)  # snapshot to avoid mutation during iteration

        for eid in alive_ids:
            all_present = all(eid in self._components.get(cid, {}) for cid in type_names)
            if not all_present:
                continue
            has_any_excluded = any(eid in self._components.get(en, set()) for en in exclude_names)
            if has_any_excluded:
                continue

            comps = tuple(self._components[cid][eid] for cid in type_names)
            results.append((eid, *comps))

        return results

    def query_one(self, eid: Entity, *component_types: Type[Component]) -> Optional[tuple]:
        """Fetch one entity's components or None if not alive."""
        if not self.is_alive(eid):
            return None
        result = self.query(*component_types)
        for row in result:
            if row[0] == eid:
                return row
        return None

    # ------------------------------------------------------------------
    # Systems — component iteration via a protocol
    # ------------------------------------------------------------------

    def iter_components(
        self, component_type: Type[Component]
    ) -> Iterator[Tuple[Entity, Component]]:
        """Yield (entity_id, component) pairs for a single type."""
        cid = component_type.__name__
        storage = self._components.get(cid, {})
        for eid in sorted(storage.keys()):
            if self.is_alive(eid):
                yield eid, storage[eid]

    def get_stats(self) -> Dict[str, Any]:
        """Return ECS statistics for debugging."""
        entity_count = sum(1 for a in self._alive.values() if a and self._is_valid(a))
        component_counts: Dict[str, int] = {}
        for cid, storage in self._components.items():
            component_counts[cid] = len(storage)
        return {
            "total_components": sum(component_counts.values()),
            "component_types": dict(sorted(component_counts.items())),
            "entity_count": entity_count,
        }
