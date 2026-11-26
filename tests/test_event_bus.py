"""Unit tests for the thread-safe internal EventBus."""

from __future__ import annotations

import threading
import unittest

from phoneguard.event_bus import Event, EventBus


class TestEventBus(unittest.TestCase):
    """Tests for publish/subscribe delivery, wildcard listeners, error isolation, and concurrency."""

    def test_exact_and_wildcard_delivery(self) -> None:
        bus = EventBus()
        exact_received: list[Event] = []
        wildcard_received: list[Event] = []

        bus.subscribe("app.started", exact_received.append)
        bus.subscribe("*", wildcard_received.append)

        delivered = bus.publish("app.started", payload={"session_id": 1}, source="test")
        self.assertEqual(delivered, 2)
        self.assertEqual(len(exact_received), 1)
        self.assertEqual(len(wildcard_received), 1)
        self.assertEqual(exact_received[0].payload["session_id"], 1)
        self.assertEqual(exact_received[0].source, "test")

    def test_unsubscribe_callback_and_explicit_unsubscribe(self) -> None:
        bus = EventBus()
        seen: list[str] = []

        def handler(event: Event) -> None:
            seen.append(event.name)

        unsub = bus.subscribe("ping", handler)
        # Subscribing the same handler twice does not duplicate it.
        bus.subscribe("ping", handler)
        self.assertEqual(bus.subscriber_count("ping"), 1)

        bus.publish("ping")
        unsub()
        self.assertEqual(bus.subscriber_count("ping"), 0)
        self.assertFalse(bus.unsubscribe("ping", handler))

        bus.publish("ping")
        self.assertEqual(seen, ["ping"])

    def test_exception_in_one_subscriber_does_not_block_others(self) -> None:
        bus = EventBus()
        called: list[str] = []

        def broken_handler(_event: Event) -> None:
            raise RuntimeError("boom")

        def healthy_handler(event: Event) -> None:
            called.append(event.name)

        bus.subscribe("tick", broken_handler)
        bus.subscribe("tick", healthy_handler)

        delivered = bus.publish("tick")
        self.assertEqual(delivered, 1)
        self.assertEqual(called, ["tick"])

    def test_reentrant_publish_and_validation(self) -> None:
        bus = EventBus()
        sequence: list[str] = []

        def on_first(event: Event) -> None:
            sequence.append(event.name)
            bus.publish("second")

        bus.subscribe("first", on_first)
        bus.subscribe("second", lambda e: sequence.append(e.name))

        bus.publish("first")
        self.assertEqual(sequence, ["first", "second"])

        with self.assertRaises(ValueError):
            bus.subscribe("   ", lambda _e: None)
        with self.assertRaises(TypeError):
            bus.subscribe("valid", "not-callable")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bus.publish("")

    def test_multithreaded_concurrent_publish(self) -> None:
        bus = EventBus()
        lock = threading.Lock()
        received_count = 0

        def worker_handler(_event: Event) -> None:
            nonlocal received_count
            with lock:
                received_count += 1

        bus.subscribe("work.item", worker_handler)

        threads: list[threading.Thread] = []
        per_thread = 50
        num_threads = 6

        def publisher() -> None:
            for idx in range(per_thread):
                bus.publish("work.item", payload={"idx": idx})

        for _ in range(num_threads):
            t = threading.Thread(target=publisher)
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        self.assertEqual(received_count, per_thread * num_threads)
        bus.clear()
        self.assertEqual(bus.subscriber_count(), 0)


if __name__ == "__main__":
    unittest.main()
