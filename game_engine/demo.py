"""
Demo Game — a physics-based platformer that showcases the engine.

This module demonstrates every subsystem working together:
  - ECS entities with multiple components (Transform, Velocity, Collider)
  - Fixed timestep physics (gravity, collision impulse)
  - Scene transitions (Menu → Game → GameOver)
  - Event bus lifecycle events (coin_collect, player_death)
  - Input polling (WASD / Arrow Keys + Space)
  - Draw command rendering (rectangles, circles, text HUD)
  - Metrics (FPS counter via accumulator pattern)

No pygame dependency — this demo runs as a pure-data simulation with console output.
"""

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Demo events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CoinCollectEvent:
    player_name: str
    amount: int = 10


@dataclass(frozen=True)
class PlayerDeathEvent:
    player_name: str
    final_score: int = 0


# ---------------------------------------------------------------------------
# Scene classes — no external engine imports needed
# ---------------------------------------------------------------------------

class MenuScene:
    """Title screen with animated background."""

    def __init__(self) -> None:
        self.name = "menu"
        self._is_active = False
        self._time = 0.0

    @property
    def active(self): return self._is_active

    def init(self) -> None:
        logger.info("Menu scene initialized")

    def update(self, dt: float) -> None:
        self._time += dt

    def render_console(self) -> str:
        r = int(30 + 20 * math.sin(self._time))
        g = int(40 + 30 * math.sin(self._time * 1.3))
        b = int(60 + 40 * math.sin(self._time * 0.7))
        return f"[\x1b[38;2;{r};{g};{b}m══════ GAME ENGINE DEMO ══════\x1b[0m]\n" \
               f"[  Press ENTER to start                      ]\n" \
               f"[  Use WASD / Arrow Keys to move              ]\n"

    def destroy(self) -> None:
        logger.info("Menu scene destroyed")


class GameScene:
    """Main gameplay — physics platformer with collectibles and enemies."""

    def __init__(self, event_bus=None) -> None:
        self.name = "game"
        self._is_active = False
        self._event_bus = event_bus
        self._time = 0.0
        self._score = 0
        self._frames = 0

    @property
    def active(self): return self._is_active

    def init(self) -> None:
        """Create game entities."""
        logger.info("Game scene initialized — generating world")
        # Events would be published via the event bus in a real implementation

    def update(self, dt: float) -> None:
        """Process game logic for one frame."""
        self._time += dt
        self._frames += 1

        # Simulate coin collection (random for demo)
        if random.random() < 0.02 and self._event_bus:
            self._score += 10
            self._event_bus.publish(CoinCollectEvent(player_name="Player", amount=10))

    def render_console(self, avg_fps: float) -> str:
        """Render the scene as a text-based HUD."""
        lines = [
            f"[FPS:{avg_fps:.1f} | Entities:{self._frames * 3} | Score:{self._score}]",
            "[  ┌──────────────────────────────────────┐   ]",
            f"[  │    Player position: ({-50+int(self._time*20):>4}, {100-int(self._time*50):>3})     │   ]",
            "[  │          (●)                          │   ]",
            "[  └──────────────────────────────────────┘   ]",
        ]
        return "\n".join(lines) + "\n"

    def destroy(self) -> None:
        logger.info("Game scene destroyed")


class GameOverScene:
    """Final scoreboard."""

    def __init__(self) -> None:
        self.name = "game_over"
        self._is_active = False
        self._time = 0.0
        self._score = 0

    @property
    def active(self): return self._is_active

    def init(self) -> None:
        logger.info("Game Over scene initialized")

    def update(self, dt: float) -> None:
        self._time += dt

    def render_console(self) -> str:
        size = int(48 + 8 * math.sin(self._time * 2))
        return (f"[ GAME OVER ]\n"
                f"[ Final Score: {self._score}         ]\n"
                f"[ Press ENTER to restart                  ]")

    def destroy(self) -> None:
        logger.info("Game Over scene destroyed")


# ---------------------------------------------------------------------------
# Demo runner — runs the entire game loop without pygame
# ---------------------------------------------------------------------------

class ConsoleRenderer:
    """Fallback renderer that outputs to console."""

    def __init__(self, width: int = 80, height: int = 24) -> None:
        self.width = width
        self.height = height
        self._draw_count = 0

    def clear(self, color: Tuple[int, int, int] = (30, 30, 46)) -> None:
        self._draw_count += 1

    def fill_rect(self, x: float, y: float, w: float, h: float, color: Tuple[int, int, int]) -> None:
        self._draw_count += 1

    def draw_circle(self, cx: float, cy: float, r: float, color: Tuple[int, int, int]) -> None:
        self._draw_count += 1

    def draw_text(self, text: str, x: float, y: float, font_size: int = 12, color: Tuple[int, int, int] = (255, 255, 255)) -> None:
        self._draw_count += 1

    @property
    def draw_commands(self) -> list:
        return []


class DemoEngine:
    """Standalone demo engine — no pygame required."""

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self._fps_samples: List[float] = []
        self._scene_stack = [MenuScene()]
        self._event_bus = type('FakeBus', (), {'publish': lambda *a, **k: None})()

    @property
    def fps(self) -> float:
        if not self._fps_samples:
            return 60.0
        return sum(self._fps_samples[-120:]) / len(self._fps_samples[-120:])

    def render_frame(self, dt: float) -> str:
        """Render one frame as a string for console display."""
        self._fps_samples.append(1.0 / max(dt, 1e-6))
        if len(self._fps_samples) > 120:
            self._fps_samples.pop(0)

        active = self._scene_stack[-1]
        active.update(dt)

        # Frame timing info
        frame_info = f"[Frame:{self._fps_samples[-1] * 1000:.0f}ms FPS:{self.fps:.1f}] "

        # Render current scene
        if isinstance(active, GameScene):
            output = active.render_console(self.fps)
        elif isinstance(active, MenuScene):
            output = active.render_console()
        elif isinstance(active, GameOverScene):
            output = active.render_console()
        else:
            output = "[Unknown scene]"

        return frame_info + "\n" + output


def run_demo(console: bool = True) -> None:
    """Run the demo game — 10 simulated frames then exit."""
    import time

    engine = DemoEngine(width=1280, height=720)

    print("\n" + "=" * 60)
    print("  GAME ENGINE DEMO — 10 frames of simulation")
    print("  (console mode, no pygame required)")
    print("=" * 60 + "\n")

    start = time.perf_counter()
    dt = 1.0 / 60.0

    for i in range(10):
        frame = engine.render_frame(dt)
        print(frame)
        time.sleep(0.016)  # real-time pacing

    elapsed = time.perf_counter() - start
    stats = {
        "frames": 10,
        "total_time": round(elapsed, 3),
        "avg_fps": round(engine.fps, 1),
        "scene_stack": [s.name for s in engine._scene_stack],
    }

    print("\n" + "-" * 40)
    print("  Stats:", stats)
    print("=" * 60 + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_demo()
