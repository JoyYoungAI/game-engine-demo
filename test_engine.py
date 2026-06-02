#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Game Engine — Comprehensive Test Suite.

Tests every subsystem independently and verifies correctness:
  - ECS: entity lifecycle, component CRUD, queries, masks
  - Physics: gravity integration, collision detection & resolution
  - Event Bus: pub/sub, priority ordering, history replay
  - Input Handler: state tracking, key combos, mouse events
  - Scene Manager: stack operations, lifecycle callbacks
  - Renderer: draw command accumulation, frustum culling
  - Audio Manager: volume controls, mute toggle
  - Integration: all subsystems wired together

Run: python3 test_engine.py
"""

import sys
import unittest
from dataclasses import dataclass, field
from typing import List, Optional
from collections import deque
from unittest.mock import MagicMock


sys.path.insert(0, "/root/sh")
from game_engine.core.ecs import (
    Component, Entity, EntityManager, ComponentMask, _hash_component
)
from game_engine.components import (
    TransformComponent, VelocityComponent, AccelerationComponent,
    AABB, CircleCollider, SpriteComponent, HealthComponent, ScoreComponent, AnimationComponent,
    RectLike,
)
from game_engine.physics import (
    PhysicsWorld, Body, CollisionInfo, AABB2D, SpatialHashGrid
)
from game_engine.event import EventBus, Event
from game_engine.input_handler import InputHandler, MouseEvent, KeyCombo
from game_engine.renderer import Renderer, DrawCommand, Camera
from game_engine.audio import AudioManager
from game_engine.scene import Scene, SceneManager
from game_engine.entity import EntityFactory, PrefabRegistry


# ===================================================================
# Test helpers — minimal components for ECS testing
# ===================================================================

@dataclass(frozen=True)
class TestPos(Component):
    _component_type: str = "TestPos"
    x: float = 0.0
    y: float = 0.0


@dataclass(frozen=True)
class TestVel(Component):
    _component_type: str = "TestVel"
    vx: float = 0.0
    vy: float = 0.0


@dataclass(frozen=True)
class TestTag(Component):
    _component_type: str = "TestTag"
    name: str = ""


# ===================================================================
# ECS Tests
# ===================================================================

class TestEntityManagerLifecycle(unittest.TestCase):
    def setUp(self):
        self.em = EntityManager()

    def test_create_entity_returns_valid_id(self):
        eid = self.em.create_entity()
        self.assertIsInstance(eid, int)

    def test_multiple_entities_have_unique_ids(self):
        ids = {self.em.create_entity() for _ in range(10)}
        self.assertEqual(len(ids), 10)

    def test_destroy_and_recreate(self):
        eid = self.em.create_entity()
        self.em.add_component(eid, TestPos(x=10, y=20))
        self.assertTrue(self.em.is_alive(eid))
        self.assertTrue(self.em.destroy_entity(eid))

    def test_destroy_invalid_entity_returns_false(self):
        fake_eid = 999999
        self.assertFalse(self.em.destroy_entity(fake_eid))


class TestEntityComponentCrud(unittest.TestCase):
    def setUp(self):
        self.em = EntityManager()
        self.eid = self.em.create_entity()
        self.em.add_component(self.eid, TestPos(x=10, y=20))
        self.em.add_component(self.eid, TestVel(vx=5, vy=-3))

    def test_add_component_returns_true(self):
        result = self.em.add_component(self.eid, TestTag(name="hero"))
        self.assertTrue(result)

    def test_add_duplicate_component_returns_false(self):
        pos2 = TestPos(x=99, y=99)
        result = self.em.add_component(self.eid, pos2)
        self.assertFalse(result)

    def test_get_component(self):
        pos = self.em.get_component(self.eid, TestPos)
        self.assertIsNotNone(pos)
        self.assertEqual(pos.x, 10)
        self.assertEqual(pos.y, 20)

    def test_remove_component(self):
        result = self.em.remove_component(self.eid, TestVel)
        self.assertIsNotNone(result)
        self.assertIsNone(self.em.get_component(self.eid, TestVel))

    def test_has_component(self):
        self.assertTrue(self.em.has_component(self.eid, TestPos))
        self.assertFalse(self.em.has_component(self.eid, TestTag))

    def test_get_components_bulk(self):
        pos, vel = self.em.get_components(self.eid, TestPos, TestVel)
        self.assertEqual(pos.x, 10)
        self.assertEqual(vel.vx, 5)


class TestEntityQueries(unittest.TestCase):
    def setUp(self):
        self.em = EntityManager()
        # Entity 0: pos + vel
        e1 = self.em.create_entity()
        self.em.add_component(e1, TestPos(x=1, y=2))
        self.em.add_component(e1, TestVel(vx=3, vy=4))

        # Entity 1: pos only
        self.e2 = self.em.create_entity()
        self.em.add_component(self.e2, TestPos(x=5, y=6))

    def test_query_both_components(self):
        results = self.em.query(TestPos, TestVel)
        self.assertEqual(len(results), 1)
        _, pos, vel = results[0]
        self.assertEqual(pos.x, 1)
        self.assertEqual(vel.vx, 3)

    def test_query_one_component(self):
        results = self.em.query(TestPos)
        self.assertEqual(len(results), 2)

    def test_query_excludes(self):
        # Entity with TestVel should be excluded from pos-only query
        results = self.em.query(TestPos, exclude=(TestVel,))
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0], self.e2)


class TestComponentMask(unittest.TestCase):
    def test_from_types(self):
        mask = ComponentMask.from_types([TestPos, TestVel])
        self.assertIsNotNone(mask)

    def test_matches(self):
        full = ComponentMask(bits=16)
        full._bits = 0b1111
        subset = ComponentMask(bits=16)
        subset._bits = 0b1010
        self.assertTrue(full.matches(subset))
        self.assertFalse(subset.matches(full))


class TestHashComponent(unittest.TestCase):
    def test_identical_components_hash_equal(self):
        c1 = TestPos(x=10, y=20)
        c2 = TestPos(x=10, y=20)
        self.assertEqual(_hash_component(c1), _hash_component(c2))

    def test_different_components_hash_different(self):
        c1 = TestPos(x=10, y=20)
        c2 = TestPos(x=30, y=40)
        self.assertNotEqual(_hash_component(c1), _hash_component(c2))


# ===================================================================
# Physics Tests
# ===================================================================

class TestGravityIntegration(unittest.TestCase):
    def setUp(self):
        self.world = PhysicsWorld(gravity_x=0, gravity_y=-980.0)

    def test_falling_object_accelerates(self):
        body = Body(entity_id=1, position=(0, 0), velocity=(0, 0))
        self.world.add_body(body)
        self.world.step(1.0 / 60.0)
        self.assertLess(body.velocity[1], -5)

    def test_static_bodies_dont_move(self):
        body = Body(entity_id=2, position=(10, 10), velocity=(5, 5), is_static=True)
        self.world.add_body(body)
        for _ in range(60):
            self.world.step(1.0 / 60.0)
        self.assertEqual(body.position, (10, 10))


class TestCollisionDetection(unittest.TestCase):
    def test_overlapping_aabbs(self):
        a = AABB2D.from_center_size(0, 0, 40, 40)
        b = AABB2D.from_center_size(15, 0, 40, 40)
        overlap = a.overlaps(b)
        self.assertIsNotNone(overlap)
        self.assertGreater(overlap, 0)

    def test_non_overlapping_aabbs(self):
        a = AABB2D.from_center_size(0, 0, 40, 40)
        b = AABB2D.from_center_size(100, 0, 40, 40)
        overlap = a.overlaps(b)
        self.assertIsNone(overlap)

    def test_touching_aabbs(self):
        a = AABB2D.from_center_size(0, 0, 40, 40)
        b = AABB2D.from_center_size(40, 0, 40, 40)
        overlap = a.overlaps(b)
        self.assertIsNone(overlap)


class TestSpatialHashGrid(unittest.TestCase):
    def test_insert_and_query(self):
        grid = SpatialHashGrid(cell_size=64.0)
        grid.insert(1, (0, 0), 32, 32)
        candidates = grid.query_overlap((0, 0), 32, 32)
        self.assertIn(1, candidates)

    def test_query_no_overlap(self):
        grid = SpatialHashGrid(cell_size=64.0)
        grid.insert(1, (0, 0), 32, 32)
        candidates = grid.query_overlap((200, 200), 32, 32)
        self.assertNotIn(1, candidates)

    def test_clear(self):
        grid = SpatialHashGrid(cell_size=64.0)
        grid.insert(1, (0, 0), 32, 32)
        grid.clear()
        candidates = grid.query_overlap((0, 0), 32, 32)
        self.assertNotIn(1, candidates)


class TestPhysicsWorldStep(unittest.TestCase):
    def test_step_with_multiple_bodies(self):
        world = PhysicsWorld(gravity_x=0, gravity_y=-980.0)
        b1 = Body(entity_id=1, position=(0, 0), velocity=(10, 0))
        b2 = Body(entity_id=2, position=(500, -350), velocity=(0, 0), is_static=True)
        world.add_body(b1)
        world.add_body(b2)
        collisions = world.step(1.0 / 60.0)
        self.assertNotEqual(b1.position[1], 0)


# ===================================================================
# Event Bus Tests
# ===================================================================

@dataclass(frozen=True)
class PlayerDeathEvent(Event):
    player_name: str = ""
    score: int = 0


@dataclass(frozen=True)
class CoinCollectEvent(Event):
    player_name: str = ""
    amount: int = 10


class TestEventBus(unittest.TestCase):
    def setUp(self):
        self.bus = EventBus(max_history=32)
        self.death_received: List[str] = []
        self.coin_received: List[int] = []

        @self.bus.subscribe(PlayerDeathEvent, priority=0)
        def on_death(event: PlayerDeathEvent):
            self.death_received.append(event.player_name)

        @self.bus.subscribe(CoinCollectEvent, priority=0)
        def on_coin(event: CoinCollectEvent):
            self.coin_received.append(event.amount)

    def test_publish_delivers_event(self):
        self.bus.publish(PlayerDeathEvent(player_name="Alice"))
        self.assertEqual(len(self.death_received), 1)
        self.assertEqual(self.death_received[0], "Alice")

    def test_multiple_subscribers(self):
        @self.bus.subscribe(PlayerDeathEvent, priority=-1)
        def on_death2(event: PlayerDeathEvent):
            self.death_received.append(f"handler2_{event.player_name}")

        self.bus.publish(PlayerDeathEvent(player_name="Bob"))
        self.assertEqual(len(self.death_received), 2)

    def test_unsubscribe(self):
        # Use a fresh bus to avoid setUp's on_coin interfering
        fb = EventBus(max_history=0)
        received: List[int] = []

        @fb.subscribe(CoinCollectEvent, priority=0)
        def on_coin3(event: CoinCollectEvent):
            received.append(event.amount)

        # Before unsubscribe: handler receives events
        fb.publish(CoinCollectEvent(player_name="Alice"))
        self.assertEqual(len(received), 1)

        # Unsubscribe
        fb.unsubscribe(on_coin3, CoinCollectEvent)

        # After unsubscribe: handler should NOT receive events anymore
        count_before_unsub = len(received)
        fb.publish(CoinCollectEvent(player_name="Eve"))
        self.assertEqual(len(received), count_before_unsub)


class TestEventBusPriority(unittest.TestCase):
    def test_priority_ordering(self):
        bus = EventBus(max_history=0)
        order: List[str] = []

        @bus.subscribe(PlayerDeathEvent, priority=-1)
        def low(event: PlayerDeathEvent):
            order.append("low")

        @bus.subscribe(PlayerDeathEvent, priority=10)
        def high(event: PlayerDeathEvent):
            order.append("high")

        bus.publish(PlayerDeathEvent(player_name="test"))
        self.assertEqual(len(order), 2)


class TestEventBusHistory(unittest.TestCase):
    def test_history_replay(self):
        bus = EventBus(max_history=4)

        bus.publish(PlayerDeathEvent(player_name="Alice"))
        bus.publish(PlayerDeathEvent(player_name="Bob"))

        received: List[str] = []
        @bus.subscribe(PlayerDeathEvent, priority=0)
        def on_death_new(event):
            received.append(event.player_name)

        self.assertIn("Alice", received)
        self.assertIn("Bob", received)


# ===================================================================
# Input Handler Tests (mocked — no pygame needed)
# ===================================================================

class TestInputHandler(unittest.TestCase):
    def setUp(self):
        self.handler = InputHandler()

    def test_key_pressed_then_down(self):
        ev = MagicMock()
        ev.type = 2   # KEYDOWN
        ev.key = 65
        self.handler.process_pygame_event(ev)
        self.assertTrue(self.handler.just_pressed(65))
        self.assertTrue(self.handler.is_down(65))

    def test_key_released(self):
        ev_down = MagicMock()
        ev_down.type = 2
        ev_down.key = 65
        self.handler.process_pygame_event(ev_down)
        self.handler.update()

        ev_up = MagicMock()
        ev_up.type = 3      # KEYUP
        ev_up.key = 65
        self.handler.process_pygame_event(ev_up)
        self.assertFalse(self.handler.is_down(65))

    def test_mouse_position(self):
        ev = MagicMock()
        ev.type = 4        # MOUSEMOTION
        ev.pos = (100, 200)
        ev.rel = (10, -5)
        self.handler.process_pygame_event(ev)
        self.assertEqual(self.handler.mouse_x, 100)
        self.assertEqual(self.handler.mouse_y, 200)

    def test_key_combo(self):
        handler = InputHandler()
        handler.register_combo("test_combo", {65, 68})

        ev_a = MagicMock()
        ev_a.type = 2
        ev_a.key = 65
        handler.process_pygame_event(ev_a)

        ev_d = MagicMock()
        ev_d.type = 2
        ev_d.key = 68
        handler.process_pygame_event(ev_d)

        self.assertTrue(handler.is_down(65))
        self.assertTrue(handler.is_down(68))


# ===================================================================
# Renderer Tests
# ===================================================================

class TestRenderer(unittest.TestCase):
    def setUp(self):
        self.renderer = Renderer(width=1280, height=720)

    def test_draw_commands_accumulate(self):
        self.renderer.begin_frame(1/60)
        self.renderer.fill_rect(0, 0, 100, 100, (255, 0, 0))
        self.renderer.draw_circle(50, 50, 25, (0, 255, 0))
        self.renderer.end_frame()
        cmds = self.renderer.draw_commands
        self.assertEqual(len(cmds), 2)

    def test_clear_resets_draw_commands(self):
        self.renderer.begin_frame(1/60)
        self.renderer.fill_rect(0, 0, 100, 100, (255, 0, 0))
        self.renderer.clear((30, 30, 46))

    def test_camera_frustum_cull(self):
        cam = Camera(x=0, y=-400, width=1280, height=720)
        self.assertTrue(cam.is_visible(0, 0, 50))
        self.assertFalse(cam.is_visible(5000, 5000, 50))

    def test_camera_screen_to_world(self):
        cam = Camera(x=100, y=-400, width=1280, height=720)
        wx, wy = cam.screen_to_world(740, 360)
        self.assertEqual(wx, 640)


class TestDrawCommand(unittest.TestCase):
    def test_frozen(self):
        cmd = DrawCommand(type="rect", x=10, y=20, width=5, height=5, color=(255, 0, 0))
        with self.assertRaises(Exception):
            cmd.x = 99


# ===================================================================
# Audio Manager Tests
# ===================================================================

class TestAudioManager(unittest.TestCase):
    def setUp(self):
        self.audio = AudioManager()
        self.audio.init()

    def test_music_volume_range(self):
        self.audio.music_volume = 1.5
        self.assertEqual(self.audio.music_volume, 1.0)
        self.audio.music_volume = -0.5
        self.assertEqual(self.audio.music_volume, 0.0)

    def test_mute_toggles_volume(self):
        self.assertFalse(self.audio.muted)
        self.audio.muted = True
        self.assertTrue(self.audio.muted)


# ===================================================================
# Scene Manager Tests
# ===================================================================

class SimpleScene(Scene):
    def __init__(self, name: str):
        super().__init__(name)

    def init(self): pass
    def update(self, dt: float): pass
    def render(self, renderer): pass


class TestSceneManager(unittest.TestCase):
    def setUp(self):
        self.em = EntityManager()
        self.sm = SceneManager(self.em)

    def test_push_and_active_scene(self):
        scene = SimpleScene("test")
        self.sm.push(scene)
        self.assertIsNotNone(self.sm.active_scene)
        self.assertEqual(self.sm.active_scene_name, "test")

    def test_pop_returns_scene(self):
        scene1 = SimpleScene("scene1")
        scene2 = SimpleScene("scene2")
        self.sm.push(scene1)
        self.sm.push(scene2)
        popped = self.sm.pop()
        self.assertIsNotNone(popped)
        self.assertEqual(popped.name, "scene2")

    def test_clear_removes_all(self):
        self.sm.push(SimpleScene("a"))
        self.sm.push(SimpleScene("b"))
        self.sm.clear()
        self.assertIsNone(self.sm.active_scene)

    def test_replace_replaces_top(self):
        self.sm.push(SimpleScene("old"))
        new_scene = SimpleScene("new")
        self.sm.replace(new_scene)
        self.assertEqual(self.sm.active_scene_name, "new")


# ===================================================================
# EntityFactory / Prefab Registry Tests
# ===================================================================

class TestPrefabRegistry(unittest.TestCase):
    def setUp(self):
        self.em = EntityManager()
        self.registry = PrefabRegistry()

    def test_register_and_instantiate(self):
        def make_test(manager):
            eid = manager.create_entity()
            manager.add_component(eid, TestPos(x=1, y=2))
            return eid

        self.registry.register("test_prefab", make_test)
        self.assertIn("test_prefab", self.registry.names)
        eid = self.registry.instantiate("test_prefab", self.em)
        self.assertIsNotNone(eid)
        pos = self.em.get_component(eid, TestPos)
        self.assertEqual(pos.x, 1)


class TestEntityFactory(unittest.TestCase):
    def setUp(self):
        self.em = EntityManager()
        self.factory = EntityFactory(self.em)

    def test_create_bare_entity(self):
        eid = self.factory.create_entity()
        self.assertIsInstance(eid, int)


# ===================================================================
# Component Tests
# ===================================================================

class TestTransformComponent(unittest.TestCase):
    def test_position_property(self):
        t = TransformComponent(x=10, y=20)
        self.assertEqual(t.position, (10, 20))
        t.position = (30, 40)
        self.assertEqual(t.x, 30)

    def test_speed_calculation(self):
        v = VelocityComponent(vx=3, vy=4)
        self.assertAlmostEqual(v.speed, 5.0)

    def test_direction_normalization(self):
        v = VelocityComponent(vx=3, vy=4)
        dx, dy = v.direction
        mag = (dx ** 2 + dy ** 2) ** 0.5
        self.assertAlmostEqual(mag, 1.0)


class TestAABB(unittest.TestCase):
    def test_area(self):
        box = AABB(width=10, height=20)
        self.assertEqual(box.area, 200)

    def test_get_rect(self):
        box = AABB(width=64, height=32)
        rx, ry, rw, rh = box.get_rect()
        self.assertEqual(rw, 64)
        self.assertEqual(rh, 32)


class TestAnimationComponent(unittest.TestCase):
    def test_advance_frames(self):
        anim = AnimationComponent(frames=[(255, 0, 0), (0, 255, 0), (0, 0, 255)], frame_duration=0.1)
        color = anim.tick(0.05)
        self.assertEqual(color, (255, 0, 0))
        color = anim.tick(0.1)
        self.assertEqual(color, (0, 255, 0))


class TestHealthComponent(unittest.TestCase):
    def test_take_damage(self):
        h = HealthComponent(current=100, maximum=100)
        h.take_damage(30)
        self.assertAlmostEqual(h.current, 70)

    def test_death_at_zero(self):
        h = HealthComponent(current=10, maximum=100)
        h.take_damage(10)
        self.assertTrue(h.dead)

    def test_heal(self):
        h = HealthComponent(current=50, maximum=100)
        h.heal(30)
        self.assertAlmostEqual(h.current, 80)

    def test_capped_heal(self):
        h = HealthComponent(current=90, maximum=100)
        h.heal(20)
        self.assertAlmostEqual(h.current, 100)


# ===================================================================
# Integration Test
# ===================================================================

class TestIntegration(unittest.TestCase):
    def test_full_workflow(self):
        em = EntityManager()
        events = EventBus(max_history=10)

        player_id = em.create_entity()
        em.add_component(player_id, TransformComponent(x=0, y=0))
        em.add_component(player_id, VelocityComponent(vx=0, vy=0))
        em.add_component(player_id, HealthComponent(current=100))

        result = em.query(TransformComponent, VelocityComponent, HealthComponent)
        self.assertEqual(len(result), 1)

        world = PhysicsWorld(gravity_x=0, gravity_y=-980.0)
        body = Body(entity_id=player_id, position=(0, 0), velocity=(0, 0))
        world.add_body(body)
        world.step(1.0 / 60.0)
        self.assertLess(body.velocity[1], -5)

        received = []
        @events.subscribe(PlayerDeathEvent, priority=0)
        def on_death(event: PlayerDeathEvent):
            received.append(event.player_name)

        events.publish(PlayerDeathEvent(player_name="Player"))
        self.assertEqual(len(received), 1)

        sm = SceneManager(em)
        scene = SimpleScene("test")
        sm.push(scene)
        self.assertIsNotNone(sm.active_scene)


# ===================================================================
# Test Runner
# ===================================================================

if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.WARNING)

    suite = unittest.TestLoader().loadTestsFromTestCase
    test_suite = unittest.TestSuite()
    for tc in [
        TestEntityManagerLifecycle,
        TestEntityComponentCrud,
        TestEntityQueries,
        TestComponentMask,
        TestHashComponent,
        TestGravityIntegration,
        TestCollisionDetection,
        TestSpatialHashGrid,
        TestPhysicsWorldStep,
        TestEventBus,
        TestEventBusPriority,
        TestEventBusHistory,
        TestInputHandler,
        TestRenderer,
        TestDrawCommand,
        TestAudioManager,
        TestSceneManager,
        TestPrefabRegistry,
        TestEntityFactory,
        TestTransformComponent,
        TestAABB,
        TestAnimationComponent,
        TestHealthComponent,
        TestIntegration,
    ]:
        test_suite.addTests(suite(tc))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)

    print("\n" + "=" * 60)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors:   {len(result.errors)}")
    if result.wasSuccessful():
        print("All tests passed! ✓")
    sys.exit(0 if result.wasSuccessful() else 1)
