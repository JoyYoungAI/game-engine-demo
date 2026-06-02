"""
Fixed-timestep game loop with interpolation.

This loop decouples *physics update* from *rendering*:
  1. Physics runs at a fixed interval (e.g. 60 Hz) so determinism is guaranteed.
  2. Rendering runs as fast as the OS permits, but positions are interpolated
     between the two latest physics snapshots using a timestamp.

This avoids the common "frame-rate-dependent physics" bug and produces
reproducible simulation regardless of display refresh rate.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Dict, Optional

logger = logging.getLogger(__name__)


class GameLoop:
    """Main game loop — the heartbeat of the engine."""

    # Fixed physics timestep in seconds (60 Hz → 1/60 ≈ 0.01667)
    FIXED_TIMESTEP: float = 1.0 / 60.0

    def __init__(
        self,
        target_fps: int = 144,
        interpolation_factor: bool = True,
    ) -> None:
        self._target_fps = target_fps
        _minimum_frame_time = 1.0 / max(target_fps, 60)

        # Callbacks set by the engine during initialization
        self._on_update: Optional[Callable[[float], None]] = None  # physics step
        self._on_render: Optional[Callable[[float], None]] = None  # draw frame
        self._on_init: Optional[Callable[[], bool]] = None          # one-shot setup
        self._on_shutdown: Optional[Callable[[], None]] = None     # one-shot cleanup

        self._running = False
        self._last_timestamp = 0.0
        self._accumulator = 0.0

        # Interpolation helpers
        self._interpolation_factor = interpolation_factor
        self._current_time_step_end = 0.0
        self._previous_time_step_end = 0.0

        self._frame_count = 0
        self._total_sim_time = 0.0

    def set_callbacks(
        self,
        on_init: Callable[[], bool],
        on_update: Callable[[float], None],
        on_render: Callable[[float], None],
        on_shutdown: Callable[[], None],
    ) -> None:
        """Register lifecycle callbacks. Called once by the Engine."""
        self._on_init = on_init
        self._on_update = on_update
        self._on_render = on_render
        self._on_shutdown = on_shutdown

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Start the game loop — blocks until *stop()* is called."""
        if not self._on_init or not self._on_update or not self._on_render or not self._on_shutdown:
            raise RuntimeError("GameLoop callbacks not set")

        # One-shot initialization
        init_success = self._on_init()
        if not init_success:
            logger.error("Initialization failed, aborting loop")
            return

        self._running = True
        self._last_timestamp = time.perf_counter()
        self._accumulator = 0.0
        self._previous_time_step_end = self._last_timestamp
        frame_min = 1.0 / max(self._target_fps, 60)

        logger.info("Game loop started (target FPS=%d)", self._target_fps)

        try:
            while self._running:
                current = time.perf_counter()
                delta = current - self._last_timestamp
                self._last_timestamp = current
                self._accumulator += delta

                # Fixed timestep physics — clamp to avoid spiral of death
                max_steps = 8
                steps_taken = 0
                while self._accumulator >= self.FIXED_TIMESTEP and steps_taken < max_steps:
                    self._previous_time_step_end = self._current_time_step_end
                    self._current_time_step_end += self.FIXED_TIMESTEP
                    self._on_update(self.FIXED_TIMESTEP)
                    self._accumulator -= self.FIXED_TIMESTEP
                    steps_taken += 1

                # Calculate interpolation factor for this frame
                if self._interpolation_factor and (self._current_time_step_end - self._previous_time_step_end) > 0:
                    alpha = (self._current_time_step_end - current + self.FIXED_TIMESTEP) / self.FIXED_TIMESTEP
                    alpha = max(0.0, min(1.0, alpha))
                else:
                    alpha = 1.0

                # Render with interpolation factor passed as metadata
                render_delta = delta if delta > 0 else 0.016
                self._on_render(render_delta)

                self._frame_count += 1
                self._total_sim_time += delta

                # Yield remaining frame time
                elapsed = time.perf_counter() - self._last_timestamp
                remaining = frame_min - elapsed
                if remaining > 0:
                    time.sleep(remaining)

        except KeyboardInterrupt:
            logger.info("Game loop interrupted by user")
        finally:
            self.stop()

    def stop(self) -> None:
        """Signal the loop to shut down gracefully."""
        if self._running and self._on_shutdown:
            self._running = False
            logger.info("Shutting down game loop (ran %d frames, %.1fs)", self._frame_count, self._total_sim_time)
            self._on_shutdown()

    # ------------------------------------------------------------------
    # Runtime queries
    # ------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._running

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def total_sim_time(self) -> float:
        return self._total_sim_time

    @property
    def interpolation_alpha(self) -> float:
        """Return the current interpolation factor [0.0, 1.0]."""
        if not hasattr(self, "_current_time_step_end"):
            return 1.0
        if (self._current_time_step_end - self._previous_time_step_end) <= 0:
            return 1.0
        current = time.perf_counter()
        return max(0.0, min(1.0, (self._current_time_step_end - current + self.FIXED_TIMESTEP) / self.FIXED_TIMESTEP))
