"""Unit tests for Phase 4 MediaPipe Hands gesture mapping, hold/cooldown logic, and player integration."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from phoneguard.camera import FrameSnapshot
from phoneguard.config import GesturesConfig, PlaybackConfig, load_config
from phoneguard.event_bus import Event, EventBus
from phoneguard.gestures import (
    GestureRecognizer,
    GestureTracker,
    GestureType,
    classify_hand_landmarks,
)
from phoneguard.meme_engine import MemeEngine, MemeItem, MemeSelection, RarityTier
from phoneguard.player import BasePlayerBackend, MemePlayer, MonitorInfo, PlaybackController, PlaybackStatus, PlayerCapabilities
from phoneguard.state_machine import DetectionStateMachine, DetectorState


def _make_hand_landmarks(
    index_ext: bool = False,
    middle_ext: bool = False,
    ring_ext: bool = False,
    pinky_ext: bool = False,
    thumb_spread: bool = False,
    thumb_up: bool = False,
):
    """Build 21 normalized landmarks matching MediaPipe Hands geometry."""
    pts = [(0.5, 0.8)] * 21  # wrist at (0.5, 0.8)

    # MCP joints
    pts[2] = (0.42, 0.65)  # thumb_mcp
    pts[5] = (0.44, 0.55)  # index_mcp
    pts[9] = (0.50, 0.55)  # middle_mcp
    pts[13] = (0.56, 0.55)  # ring_mcp
    pts[17] = (0.62, 0.55)  # pinky_mcp

    # Thumb IP/Tip
    if thumb_up:
        pts[3] = (0.44, 0.52)
        pts[4] = (0.44, 0.35)
    elif thumb_spread:
        pts[3] = (0.34, 0.60)
        pts[4] = (0.24, 0.55)
    else:
        pts[3] = (0.48, 0.62)
        pts[4] = (0.52, 0.62)

    def _finger(mcp_x: float, pip_idx: int, tip_idx: int, extended: bool) -> None:
        pts[pip_idx] = (mcp_x, 0.45)
        if extended:
            pts[tip_idx] = (mcp_x, 0.20)
        else:
            pts[tip_idx] = (mcp_x, 0.62)

    _finger(0.44, 6, 8, index_ext)
    _finger(0.50, 10, 12, middle_ext)
    _finger(0.56, 14, 16, ring_ext)
    _finger(0.62, 18, 20, pinky_ext)
    return [SimpleNamespace(x=x, y=y, z=0.0) for x, y in pts]


class _SpyBackend(BasePlayerBackend):
    capabilities = PlayerCapabilities("spy", True, True, True, True, True, ())

    def __init__(self) -> None:
        self.stop_calls = 0
        self.skip_calls = 0
        self.mute_values: list[bool] = []
        self.play_calls = 0
        self._status = PlaybackStatus.IDLE

    def play(self, items, loop, monitor, volume, muted, **_kwargs) -> None:
        self.play_calls += 1
        self._status = PlaybackStatus.PLAYING

    def stop(self) -> None:
        self.stop_calls += 1
        self._status = PlaybackStatus.STOPPED

    def pause(self) -> None:
        self._status = PlaybackStatus.PAUSED

    def resume(self) -> None:
        self._status = PlaybackStatus.PLAYING

    def skip(self) -> None:
        self.skip_calls += 1

    def set_volume(self, volume: int) -> None:
        pass

    def set_muted(self, muted: bool) -> None:
        self.mute_values.append(muted)

    def status(self) -> PlaybackStatus:
        return self._status


class TestHandGestures(unittest.TestCase):
    """Tests for Phase 4 hand gesture classification, hold/cooldown, and player routing."""

    def test_landmark_classification_all_four_gestures(self) -> None:
        palm = _make_hand_landmarks(True, True, True, True, thumb_spread=True)
        peace = _make_hand_landmarks(True, True, False, False)
        fist = _make_hand_landmarks(False, False, False, False)
        thumbs_up = _make_hand_landmarks(False, False, False, False, thumb_up=True)

        self.assertEqual(classify_hand_landmarks(palm, 0.95)[0], GestureType.OPEN_PALM)
        self.assertEqual(classify_hand_landmarks(peace, 0.95)[0], GestureType.PEACE_SIGN)
        self.assertEqual(classify_hand_landmarks(fist, 0.95)[0], GestureType.FIST)
        self.assertEqual(classify_hand_landmarks(thumbs_up, 0.95)[0], GestureType.THUMBS_UP)

        # Low confidence rejected cleanly.
        self.assertEqual(classify_hand_landmarks(palm, 0.30, min_confidence=0.65)[0], GestureType.NONE)

    def test_hold_duration_latch_prevents_continuous_retrigger_and_enforces_cooldown(self) -> None:
        bus = EventBus()
        recognized: list[Event] = []
        indicators: list[Event] = []
        bus.subscribe("gesture.recognized", recognized.append)
        bus.subscribe("gesture.indicator", indicators.append)

        cfg = GesturesConfig(
            enabled=True,
            hold_duration_sec=0.5,
            cooldown_sec=2.0,
            stability_frames=2,
        )
        tracker = GestureTracker(cfg, event_bus=bus)

        # Frame 1 & 2: held 0.2s (< 0.5s) -> indicator only, no trigger.
        obs1 = tracker.update(GestureType.OPEN_PALM, 0.9, frame_id=1, now=1.0)
        obs2 = tracker.update(GestureType.OPEN_PALM, 0.9, frame_id=2, now=1.2)
        self.assertFalse(obs1.triggered)
        self.assertFalse(obs2.triggered)
        self.assertGreater(len(indicators), 0)

        # Frame 3 at 1.6s (held 0.6s >= 0.5s, stability=3 >= 2) -> recognized!
        obs3 = tracker.update(GestureType.OPEN_PALM, 0.9, frame_id=3, now=1.6)
        self.assertTrue(obs3.triggered)
        self.assertEqual(len(recognized), 1)

        # Still holding OPEN_PALM even after cooldown expires -> latched, must NOT fire continuously!
        obs4 = tracker.update(GestureType.OPEN_PALM, 0.9, frame_id=4, now=5.0)
        self.assertFalse(obs4.triggered)
        self.assertEqual(obs4.reason, "latched_until_released")
        self.assertEqual(len(recognized), 1)

        # Release hand (NONE), then immediately raise OPEN_PALM before cooldown expires -> blocked.
        tracker.update(GestureType.NONE, 0.0, frame_id=5, now=5.1)
        # Re-test cooldown window right after an earlier trigger at t=1.6 (cooldown until 3.6):
        tracker2 = GestureTracker(cfg, event_bus=bus)
        tracker2.update(GestureType.FIST, 0.9, frame_id=1, now=1.0)
        tracker2.update(GestureType.FIST, 0.9, frame_id=2, now=1.6)  # triggers, cooldown until 3.6
        tracker2.update(GestureType.NONE, 0.0, frame_id=3, now=1.7)
        blocked = tracker2.update(GestureType.FIST, 0.9, frame_id=4, now=2.5)
        self.assertEqual(blocked.reason, "cooldown_active")

    def test_disabled_gestures_and_recognizer_interval_skipping(self) -> None:
        disabled_cfg = GesturesConfig(enabled=False)
        rec_disabled = GestureRecognizer(
            disabled_cfg,
            hands_factory=lambda _c: (_ for _ in ()).throw(AssertionError("Should not init when disabled")),
        )
        obs = rec_disabled.analyze(FrameSnapshot(1, 1.0, frame="f", source=0), now=1.0)
        self.assertEqual(obs.reason, "gestures_disabled")

        # Per-gesture filtering: FIST excluded from enabled_gestures.
        partial_cfg = GesturesConfig(enabled=True, enabled_gestures=("OPEN_PALM",), hold_duration_sec=0.0, stability_frames=1)
        tracker = GestureTracker(partial_cfg)
        obs_fist = tracker.update(GestureType.FIST, 0.95, frame_id=1, now=1.0)
        self.assertEqual(obs_fist.gesture, GestureType.NONE)

        # Mock MediaPipe Hands with process_every_n_frames=2.
        palm = _make_hand_landmarks(True, True, True, True, thumb_spread=True)
        calls = 0

        class _FakeHands:
            def process(self, _rgb):
                nonlocal calls
                calls += 1
                return SimpleNamespace(
                    multi_hand_landmarks=[SimpleNamespace(landmark=palm)],
                    multi_handedness=[SimpleNamespace(classification=[SimpleNamespace(score=0.92)])],
                )

            def close(self):
                pass

        rec = GestureRecognizer(
            GesturesConfig(enabled=True, process_every_n_frames=2, hold_duration_sec=0.0, stability_frames=1),
            hands_factory=lambda _c: _FakeHands(),
        )
        o1 = rec.analyze(FrameSnapshot(1, 1.0, frame="f1", source=0), now=1.0)
        o2 = rec.analyze(FrameSnapshot(2, 1.1, frame="f2", source=0), now=1.1)
        self.assertTrue(o1.triggered)
        self.assertFalse(o2.is_fresh)
        self.assertEqual(calls, 1)
        rec.close()

    def test_gesture_events_route_to_existing_player_and_meme_engine_controls(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vid = Path(tmpdir) / "meme1.mp4"
            vid.write_bytes(b"video")

            base = load_config(None)
            cfg = replace(
                base,
                playback=PlaybackConfig(memes_dir=tmpdir, mode="until_gone", muted=False),
                gestures=GesturesConfig(
                    enabled=True,
                    like_score_delta=0.5,
                    thumbs_up_action="like_and_replay",
                ),
            )
            bus = EventBus()
            spy = _SpyBackend()
            player = MemePlayer(cfg.playback, event_bus=bus, backend=spy)
            item = MemeItem(path=str(vid), name="meme1.mp4", rarity=RarityTier.COMMON, weight=1.0)
            engine = MemeEngine(cfg.playback, cfg.meme_engine, event_bus=bus, items=[item])
            fsm = DetectionStateMachine(confirm_frames=1, absence_timeout_sec=2.0, cooldown_sec=3.0, event_bus=bus)

            controller = PlaybackController(
                cfg,
                event_bus=bus,
                state_machine=fsm,
                meme_engine=engine,
                player=player,
            )
            controller.start()
            try:
                # Start playing a meme.
                player.play_selection(MemeSelection(items=(item,), selected_tier=RarityTier.COMMON))
                self.assertEqual(spy.play_calls, 1)

                # PEACE_SIGN -> skip
                bus.publish("gesture.recognized", payload={"gesture": GestureType.PEACE_SIGN.value})
                self.assertEqual(spy.skip_calls, 1)

                # FIST -> toggle mute (False -> True -> False)
                bus.publish("gesture.recognized", payload={"gesture": GestureType.FIST.value})
                self.assertTrue(player.is_muted)
                bus.publish("gesture.recognized", payload={"gesture": GestureType.FIST.value})
                self.assertFalse(player.is_muted)

                # THUMBS_UP -> boosts meme score and replays
                bus.publish("gesture.recognized", payload={"gesture": GestureType.THUMBS_UP.value})
                self.assertAlmostEqual(engine.enabled_items[0].weight, 1.5, places=3)
                self.assertEqual(spy.play_calls, 2)

                # OPEN_PALM -> stops current meme
                bus.publish("gesture.recognized", payload={"gesture": GestureType.OPEN_PALM.value})
                self.assertGreaterEqual(spy.stop_calls, 1)
            finally:
                controller.stop()


if __name__ == "__main__":
    unittest.main()
