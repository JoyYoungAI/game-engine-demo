"""
Game engine — top-level orchestrator that wires everything together.

Responsibilities:
  - Lifecycle management (init → update → render → shutdown)
  - Scene stack (push / pop / replace)
  - Service locator for subsystems (physics, renderer, input, audio, events)
  - Metrics collection (FPS, entity count, draw calls)
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Type

logger = logging.getLogger(__name__)


class Engine:
    """Central hub that owns all subsystems and drives the game loop."""

    def __init__(self, window_title: str = "Game Engine", width: int = 1280, height: int = 720) -> None:
        self._window_title = window_title
        self._dimensions = (width, height)

        # Subsystems
        from .ecs import EntityManager
        self._entity_manager = EntityManager()

        # Scene management
        from ..scene import SceneManager
        self._scene_manager = SceneManager(self._entity_manager)

        # Event system
        from ..event import EventBus
        self._event_bus = EventBus()

        # Input handler
        from ..input_handler import InputHandler
        self._input_handler = InputHandler()

        # Physics
        from ..physics import PhysicsWorld
        self._physics_world = PhysicsWorld()

        # Renderer (stub until pygame is available)
        from ..renderer import Renderer
        self._renderer = Renderer(width, height)

        # Audio (stub)
        from ..audio import AudioManager
        self._audio_manager = AudioManager()

        # Metrics
        self._fps_samples: List[float] = []
        self._start_time = 0.0

    # ------------------------------------------------------------------
    # Accessor properties
    # ------------------------------------------------------------------

    @property
    def entity_manager(self) -> EntityManager:
        return self._entity_manager

    @property
    def scene_manager(self) -> SceneManager:
        return self._scene_manager

    @property
    def event_bus(self) -> EventBus:
        return self._event_bus

    @property
    def input_handler(self) -> InputHandler:
        return self._input_handler

    @property
    def physics_world(self) -> PhysicsWorld:
        return self._physics_world

    @property
    def renderer(self) -> Renderer:
        return self._renderer

    @property
    def audio_manager(self) -> AudioManager:
        return self._audio_manager

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def init(self) -> bool:
        """One-shot initialization — must be called before running."""
        logger.info("Initializing engine '%s' (%dx%d)", self._window_title, *self._dimensions)

        if not self._renderer.init():
            logger.error("Renderer initialization failed")
            return False

        if not self._audio_manager.init():
            logger.warning("Audio init skipped (no backend)")

        self._scene_manager.push("default")
        self._start_time = time.perf_counter()
        return True

    def shutdown(self) -> None:
        """Cleanup all subsystems."""
        from ..scene import Scene
        self._scene_manager.clear()
        self._event_bus.clear()
        self._audio_manager.shutdown()
        self._renderer.shutdown()
        logger.info("Engine shut down")

    # ------------------------------------------------------------------
    # Frame callbacks (called by GameLoop each tick)
    # ------------------------------------------------------------------

    def _update(self, dt: float) -> None:
        """Fixed-timestep update — physics + scene logic."""
        scene = self._scene_manager.active_scene
        if scene is not None:
            scene.update(dt)

        # Physics step (separate pass for correctness)
        self._physics_world.step(dt)

    def _render(self, dt: float) -> None:
        """Draw current frame."""
        scene = self._scene_manager.active_scene
        if scene is not None:
            self._renderer.begin_frame(dt)
            scene.render(self._renderer)
            self._renderer.end_frame()

        # Update metrics
        self._fps_samples.append(1.0 / max(dt, 1e-6))
        if len(self._fps_samples) > 120:
            self._fps_samples.pop(0)

    def _on_init(self) -> bool:
        return self.init()

    def _on_shutdown(self) -> None:
        self.shutdown()

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def get_average_fps(self) -> float:
        """Mean FPS over the last ~2 minutes."""
        if not self._fps_samples:
            return 0.0
        return sum(self._fps_samples) / len(self._fps_samples)

    def get_stats(self) -> Dict[str, Any]:
        """Comprehensive engine statistics for debugging HUD."""
        return {
            "avg_fps": round(self.get_average_fps(), 1),
            "entity_count": self._entity_manager.get_stats()["total_components"],
            "current_scene": self._scene_manager.active_scene_name or "none",
            "scene_stack": list(self._scene_manager.stack_names),
            "physics_bodies": len(self._physics_world.bodies),
        }

    def run(self) -> None:
        """Boot the engine and hand control to the game loop."""
        from .game_loop import GameLoop

        loop = GameLoop()
        loop.set_callbacks(self._on_init, self._update, self._render, self._on_shutdown)

        logger.info("Starting game loop — press Ctrl+C to exit")
        loop.run()

    def quit(self) -> None:
        """Signal shutdown from any subsystem."""
        self.event_bus.publish(Event("QUIT_REQUESTED"))
        # Game loop will pick this up and call stop()
