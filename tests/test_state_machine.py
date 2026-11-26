"""Unit tests for DetectionStateMachine anti-flicker confirmation and transitions."""

from __future__ import annotations

import unittest

from phoneguard.detector import DetectionResult
from phoneguard.event_bus import Event, EventBus
from phoneguard.state_machine import DetectionStateMachine, DetectorState


def _make_result(
    frame_id: int,
    pickup_candidate: bool,
    is_fresh: bool = True,
    confidence: float = 0.85,
) -> DetectionResult:
    return DetectionResult(
        frame_id=frame_id,
        timestamp=float(frame_id),
        is_fresh=is_fresh,
        phone_detected=pickup_candidate,
        pickup_candidate=pickup_candidate,
        confidence=confidence if pickup_candidate else 0.0,
        phone_boxes=(),
        person_boxes=(),
        strategy="hybrid",
        device="cpu",
    )


class TestDetectionStateMachine(unittest.TestCase):
    """Tests for confirmation frames, stale-frame immunity, disappearance delay, and control states."""

    def test_consecutive_confirmation_and_flicker_reset(self) -> None:
        bus = EventBus()
        events: list[Event] = []
        bus.subscribe("state.changed", events.append)

        fsm = DetectionStateMachine(
            confirm_frames=3,
            absence_timeout_sec=2.0,
            cooldown_sec=5.0,
            event_bus=bus,
        )
        self.assertEqual(fsm.state, DetectorState.IDLE)

        # Two detections followed by a miss resets back to IDLE (anti-flicker).
        t1 = fsm.update(_make_result(1, True), now=1.0)
        self.assertIsNotNone(t1)
        self.assertEqual(fsm.state, DetectorState.DETECTING)

        fsm.update(_make_result(2, True), now=1.1)
        self.assertEqual(fsm.consecutive_confirmations, 2)

        t_reset = fsm.update(_make_result(3, False), now=1.2)
        self.assertIsNotNone(t_reset)
        self.assertEqual(fsm.state, DetectorState.IDLE)
        self.assertEqual(fsm.consecutive_confirmations, 0)

        # Three consecutive fresh detections reach PLAYING.
        fsm.update(_make_result(4, True), now=2.0)
        fsm.update(_make_result(5, True), now=2.1)
        t_play = fsm.update(_make_result(6, True), now=2.2)
        self.assertIsNotNone(t_play)
        self.assertEqual(fsm.state, DetectorState.PLAYING)
        self.assertEqual([e.payload["current_state"] for e in events][-1], "PLAYING")

    def test_stale_or_duplicate_results_do_not_inflate_confirmations(self) -> None:
        fsm = DetectionStateMachine(confirm_frames=3, absence_timeout_sec=2.0, cooldown_sec=4.0)

        fsm.update(_make_result(1, True, is_fresh=True), now=1.0)
        self.assertEqual(fsm.consecutive_confirmations, 1)

        # Skipped interval frames (is_fresh=False) and duplicate frame_id=1 must NOT advance count.
        fsm.update(_make_result(2, True, is_fresh=False), now=1.1)
        fsm.update(_make_result(1, True, is_fresh=True), now=1.2)
        fsm.update(_make_result(3, False, is_fresh=False), now=1.3)
        self.assertEqual(fsm.state, DetectorState.DETECTING)
        self.assertEqual(fsm.consecutive_confirmations, 1)

        # Two more genuinely fresh frames complete confirmation.
        fsm.update(_make_result(4, True, is_fresh=True), now=1.4)
        fsm.update(_make_result(5, True, is_fresh=True), now=1.5)
        self.assertEqual(fsm.state, DetectorState.PLAYING)

    def test_absence_timeout_and_cooldown_hysteresis(self) -> None:
        fsm = DetectionStateMachine(confirm_frames=2, absence_timeout_sec=3.0, cooldown_sec=5.0)
        fsm.update(_make_result(1, True), now=10.0)
        fsm.update(_make_result(2, True), now=10.1)
        self.assertEqual(fsm.state, DetectorState.PLAYING)

        # Brief misses (< 3.0s) keep state in PLAYING.
        fsm.update(_make_result(3, False), now=11.5)
        self.assertEqual(fsm.state, DetectorState.PLAYING)

        # Phone reappears before timeout -> resets absence timer.
        fsm.update(_make_result(4, True), now=12.0)
        fsm.update(_make_result(5, False), now=14.5)
        self.assertEqual(fsm.state, DetectorState.PLAYING)

        # At 15.1s (3.1s since last seen at 12.0s) -> transitions to COOLDOWN.
        t_cool = fsm.update(_make_result(6, False), now=15.1)
        self.assertIsNotNone(t_cool)
        self.assertEqual(fsm.state, DetectorState.COOLDOWN)

        # Detections during cooldown are ignored.
        fsm.update(_make_result(7, True), now=17.0)
        self.assertEqual(fsm.state, DetectorState.COOLDOWN)

        # After cooldown_sec (5.0s from 15.1s = 20.1s), tick() returns to IDLE.
        t_idle = fsm.tick(now=20.2)
        self.assertIsNotNone(t_idle)
        self.assertEqual(fsm.state, DetectorState.IDLE)

    def test_paused_and_focus_locked_states(self) -> None:
        fsm = DetectionStateMachine(confirm_frames=1, absence_timeout_sec=1.0, cooldown_sec=1.0)
        fsm.pause()
        self.assertEqual(fsm.state, DetectorState.PAUSED)

        fsm.update(_make_result(1, True), now=1.0)
        self.assertEqual(fsm.state, DetectorState.PAUSED)

        fsm.resume()
        self.assertEqual(fsm.state, DetectorState.IDLE)

        fsm.lock_focus()
        self.assertEqual(fsm.state, DetectorState.FOCUS_LOCKED)
        fsm.update(_make_result(2, True), now=2.0)
        self.assertEqual(fsm.state, DetectorState.FOCUS_LOCKED)

        # Pausing while focus-locked and resuming restores FOCUS_LOCKED.
        fsm.pause()
        self.assertEqual(fsm.state, DetectorState.PAUSED)
        fsm.resume()
        self.assertEqual(fsm.state, DetectorState.FOCUS_LOCKED)

        fsm.unlock_focus()
        self.assertEqual(fsm.state, DetectorState.IDLE)


if __name__ == "__main__":
    unittest.main()
