"""
Entity Factory — prefab system for creating reusable entities.

Prefabs are templates that define which components to attach to an entity.
The factory handles the boilerplate of `entity_manager.create_entity()` +
`add_component(...)` calls so game code stays declarative.

Usage:
    factory = EntityFactory(manager)

    @factory.prefab("wall")
    def make_wall():
        eid = manager.create_entity()
        manager.add_component(eid, TransformComponent(x=100, y=200))
        manager.add_component(eid, AABB(width=64, height=64))
        manager.add_component(eid, SpriteComponent(color=(80, 80, 90), shape="rect"))
        return eid

    # Spawn a wall instance:
    wall_id = factory.instantiate("wall")
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class PrefabRegistry:
    """Stores and instantiates prefab templates."""

    def __init__(self) -> None:
        self._prefabs: Dict[str, Callable] = {}

    def register(self, name: str, factory_fn: Callable[["EntityManager"], int]) -> None:
        self._prefabs[name] = factory_fn

    def unregister(self, name: str) -> bool:
        return self._prefabs.pop(name, None) is not None

    def instantiate(self, name: str, manager: "EntityManager") -> Optional[int]:
        fn = self._prefabs.get(name)
        if fn is None:
            logger.warning("Prefab '%s' not found", name)
            return None
        eid = fn(manager)
        logger.debug("Instantiated prefab '%s' as entity %d", name, eid)
        return eid

    @property
    def names(self) -> List[str]:
        return list(self._prefabs.keys())


class EntityFactory:
    """Convenient wrapper around PrefabRegistry + EntityManager."""

    def __init__(self, entity_manager: "EntityManager") -> None:
        self._em = entity_manager
        self._registry = PrefabRegistry()

    @property
    def registry(self) -> PrefabRegistry:
        return self._registry

    # ------------------------------------------------------------------
    # Decorator API
    # ------------------------------------------------------------------

    def prefab(self, name: str):
        """Decorator to register a prefab."""
        def decorator(fn):
            self._registry.register(name, fn)
            return fn
        return decorator

    # ------------------------------------------------------------------
    # Instantiation
    # ------------------------------------------------------------------

    def create_entity(self) -> int:
        """Convenience — create a bare entity."""
        eid = self._em.create_entity()
        self._registry.register(f"_tracked_{eid}", lambda m: eid)
        return eid

    @property
    def prefab_names(self) -> List[str]:
        return self._registry.names

    def instantiate(self, prefab_name: str) -> Optional[int]:
        return self._registry.instantiate(prefab_name, self._em)

    @property
    def prefab_names(self) -> List[str]:
        return self._registry.names
