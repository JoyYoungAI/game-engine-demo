"""
Event Bus — typed, asynchronous event system.

Design principles:
- Events are immutable dataclasses (frozen). No mutation after creation prevents subtle bugs.
- Priority subscribers run first (higher number = higher priority).  Default is 0.
- Late subscription uses the 'max_history' buffer to receive recent events.
- All handlers for a given event must succeed; if one raises, the error is caught and
  logged so other handlers still execute.

Usage:
    bus = EventBus(max_history=10)

    @bus.subscribe(PlayerDeathEvent)
    def on_player_death(event: PlayerDeathEvent):
        ...

    # Fire event
    bus.publish(PlayerDeathEvent(player="Alice", score=9001))
"""

from __future__ import annotations

import functools
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


def _now_ts() -> float:
    return time.time()


# ---------------------------------------------------------------------------
# Event — base class for all game events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Event:
    """Base event type. All events must be frozen (immutable)."""

    timestamp: float = field(default_factory=_now_ts)

    def __repr__(self) -> str:
        cls_name = type(self).__name__
        return f"{cls_name}(t={self.timestamp:.3f})"


# ---------------------------------------------------------------------------
# Handler metadata
# ---------------------------------------------------------------------------

class _Subscriber:
    """Internal subscriber record."""

    __slots__ = ("fn", "event_type_name", "priority")

    def __init__(self, fn: Callable, event_type_name: str, priority: int) -> None:
        self.fn = fn
        self.event_type_name = event_type_name
        self.priority = priority

    def __repr__(self) -> str:
        return f"<Subscriber:{self.fn.__name__}({self.priority})>"


def _infer_event_type(fn: Callable) -> Optional[str]:
    """Try to infer the event type from the function name (e.g. on_player_death → PlayerDeathEvent)."""
    if fn.__name__.startswith("on_"):
        return fn.__name__[3:].title().replace("_", "") + "Event"
    return None


# ---------------------------------------------------------------------------
# EventBus
# ---------------------------------------------------------------------------

class EventBus:
    """Central pub/sub bus. Stores events by type with optional history."""

    def __init__(self, max_history: int = 64) -> None:
        self._subscribers: Dict[str, List[_Subscriber]] = {}
        self._history: Dict[str, Deque[Event]] = {}
        self._max_history = max_history

    # ------------------------------------------------------------------
    # Subscription API
    # ------------------------------------------------------------------

    def subscribe(self, event_type: Optional[type] = None, priority: int = 0) -> Callable:
        """Decorator factory to register a subscriber.

        Usage::

            @bus.subscribe(PlayerDeathEvent, priority=10)
            def on_death(event: PlayerDeathEvent):
                ...
        """
        event_type_name: Optional[str] = None
        if event_type is not None and isinstance(event_type, type):
            # Pass a type class (e.g. PlayerDeathEvent)
            event_type_name = event_type.__name__

        def decorator(fn: Callable) -> Callable:
            etn = event_type_name or _infer_event_type(fn)
            if not etn:
                raise ValueError(f"Cannot infer event type for {fn}")

            sub = _Subscriber(fn=fn, event_type_name=etn, priority=priority)

            subs_list = self._subscribers.setdefault(etn, [])
            subs_list.append(sub)
            subs_list.sort(key=lambda s: -s.priority)

            if etn in self._history:
                for ev in self._history[etn]:
                    fn(ev)

            logger.debug("Subscribed %s to %s (priority=%d)", fn.__name__, etn, priority)
            return fn

        return decorator

    # ------------------------------------------------------------------
    # Publishing API
    # ------------------------------------------------------------------

    def publish(self, event: Event) -> int:
        """Deliver *event* to all matching subscribers. Returns count delivered."""
        etn = type(event).__name__
        subs = self._subscribers.get(etn, [])

        hist = self._history.setdefault(etn, deque(maxlen=self._max_history))
        hist.append(event)

        delivered = 0
        for sub in subs:
            try:
                import inspect
                sig = inspect.signature(sub.fn)
                params = list(sig.parameters.values())
                event_param = None
                for p in params:
                    if p.name == "self":
                        continue
                    event_param = p
                    break
                if event_param:
                    sub.fn(**{event_param.name: event})
                else:
                    sub.fn(event)
                delivered += 1
            except Exception as exc:
                logger.error("Handler %s for event %s raised: %s", sub.fn.__name__, etn, exc)
        return delivered

    def unsubscribe(self, fn: Callable, event_type: Optional[type] = None) -> bool:
        """Remove a subscriber. Returns True if it was found."""
        etn = event_type.__name__ if isinstance(event_type, type) else _infer_event_type(fn)
        if not etn:
            return False
        subs = self._subscribers.get(etn, [])
        found = next((s for s in subs if s.fn is fn), None)
        if found is None:
            return False
        subs.remove(found)
        logger.debug("Unsubscribed %s from %s", fn.__name__, etn)
        return True

    def clear(self) -> None:
        """Remove all subscriptions and flush history."""
        self._subscribers.clear()
        self._history.clear()

    @property
    def subscriber_count(self) -> int:
        return sum(len(s) for s in self._subscribers.values())

