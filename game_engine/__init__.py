"""
game_engine — A modular, ECS-based game engine framework.

Architecture overview:
    Engine
      ├── ECS Core (Entity-Component-System)
      │     ├── Component          → data containers (no behavior)
      │     ├── Entity             → opaque integer IDs
      │     └── EntityManager      → component registry + query engine
      │
      ├── Game Loop               → fixed-timestep + interpolation
      ├── Physics World           → gravity, integration, collision (SAT)
      ├── Renderer                → draw commands (pygame fallback)
      ├── Event Bus               → pub/sub with priority subscribers
      ├── Input Handler           → keyboard / mouse state tracking
      ├── AudioManager            → music + SFX playback
      └── Scene Manager           → stack-based scene transitions

Usage:
    from game_engine import Engine, Component, TransformComponent, SpriteComponent

    engine = Engine(window_title="My Game", width=1280, height=720)
    engine.run()
"""

__version__ = "0.1.0"

# ECS core
from .core.ecs import Component, Entity, EntityManager, ComponentMask
from .core.engine import Engine
from .core.game_loop import GameLoop

# Components
from .components import (
    TransformComponent,
    VelocityComponent,
    AccelerationComponent,
    AABB,
    CircleCollider,
    SpriteComponent,
    AnimationComponent,
    HealthComponent,
    ScoreComponent,
)

# Subsystems
from .event import EventBus, Event
from .input_handler import InputHandler
from .physics import PhysicsWorld
from .renderer import Renderer
from .audio import AudioManager
from .scene import SceneManager, Scene
from .entity import EntityFactory

__all__ = [
    # Core
    "Engine", "GameLoop", "EntityManager", "Entity", "Component", "ComponentMask",
    # Components
    "TransformComponent", "VelocityComponent", "AccelerationComponent",
    "AABB", "CircleCollider", "SpriteComponent", "AnimationComponent",
    "HealthComponent", "ScoreComponent",
    # Subsystems
    "EventBus", "Event", "InputHandler", "PhysicsWorld", "Renderer",
    "AudioManager", "SceneManager", "Scene", "EntityFactory",
]
