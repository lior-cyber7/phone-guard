"""Thread-safe internal publish/subscribe Event Bus for decoupled modules."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import threading
import time
from typing import Any, Callable, Optional

EventHandler = Callable[["Event"], None]


@dataclass(frozen=True)
class Event:
    """Immutable event message published across internal modules."""

    name: str
    payload: dict[str, Any] = field(default_factory=dict)
    source: str = "system"
    timestamp: float = field(default_factory=time.time)


class EventBus:
    """Thread-safe synchronous publish/subscribe event bus.

    Supports exact event names (e.g. ``"app.started"``) and wildcard ``"*"``
    listeners that receive every published event.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._subscribers: dict[str, list[EventHandler]] = {}
        self._logger = logging.getLogger("phoneguard.event_bus")

    def subscribe(self, event_name: str, handler: EventHandler) -> Callable[[], None]:
        """Register a handler for ``event_name`` and return an unsubscribe callback."""
        if not event_name or not event_name.strip():
            raise ValueError("event_name must not be empty.")
        if not callable(handler):
            raise TypeError("handler must be callable.")

        with self._lock:
            handlers = self._subscribers.setdefault(event_name, [])
            if handler not in handlers:
                handlers.append(handler)

        return lambda: self.unsubscribe(event_name, handler)

    def unsubscribe(self, event_name: str, handler: EventHandler) -> bool:
        """Remove a previously registered handler. Returns True if it was present."""
        with self._lock:
            handlers = self._subscribers.get(event_name)
            if not handlers or handler not in handlers:
                return False
            handlers.remove(handler)
            if not handlers:
                del self._subscribers[event_name]
            return True

    def publish(
        self,
        event_name: str,
        payload: Optional[dict[str, Any]] = None,
        source: str = "system",
    ) -> int:
        """Publish an event to matching and wildcard subscribers.

        Returns the number of handlers that were invoked without error.
        """
        if not event_name or not event_name.strip():
            raise ValueError("event_name must not be empty.")

        event = Event(
            name=event_name,
            payload=dict(payload) if payload is not None else {},
            source=source,
        )

        with self._lock:
            exact = list(self._subscribers.get(event_name, ()))
            wildcard = list(self._subscribers.get("*", ())) if event_name != "*" else []
            targets = exact + wildcard

        delivered = 0
        for handler in targets:
            try:
                handler(event)
                delivered += 1
            except Exception:
                self._logger.exception(
                    "Unhandled exception in subscriber %r for event %r",
                    handler,
                    event_name,
                )
        return delivered

    def subscriber_count(self, event_name: Optional[str] = None) -> int:
        """Return number of registered handlers (total or for a specific event name)."""
        with self._lock:
            if event_name is not None:
                return len(self._subscribers.get(event_name, ()))
            return sum(len(handlers) for handlers in self._subscribers.values())

    def clear(self) -> None:
        """Remove all subscribers."""
        with self._lock:
            self._subscribers.clear()
