"""Unit tests for Phase 5 opt-in head-pose classification, thresholds, cooldowns, and MemeEngine integration."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

from phoneguard.camera import FrameSnapshot
from phoneguard.config import HeadPoseConfig, MemeEngineConfig, PlaybackConfig, RarityProbabilitiesConfig, load_config
from phoneguard.detector import DetectionResult
from phoneguard.event_bus import Event, EventBus
from phoneguard.head_pose import (
    HeadDirection,
    HeadPoseEstimator,
    HeadPoseTracker,
    classify_head_pose,
)
from phoneguard.meme_engine import MemeEngine, MemeItem, RarityTier
from phoneguard.player import BasePlayerBackend, MemePlayer, PlaybackController, PlaybackStatus, PlayerCapabilities
from phoneguard.state_machine import DetectionStateMachine


class _SilentSpyBackend(BasePlayerBackend):
    capabilities = PlayerCapabilities("spy", True, True, True, True, True, ())

    def play(self, items, loop, monitor, volume, muted, **_kwargs) -> None:
        pass

    def stop(self) -> None:
        pass

    def pause(self) -> None:
        pass

    def resume(self) -> None:
        pass

    def skip(self) -> None:
        pass

    def set_volume(self, volume: int) -> None:
        pass

    def set_muted(self, muted: bool) -> None:
        pass

    def status(self) -> PlaybackStatus:
        return PlaybackStatus.IDLE


class TestHeadPose(unittest.TestCase):
    """Tests for head-pose angle classification, opt-in enforcement, hold/cooldown, and MemeEngine hooks."""

    def test_direction_classification_and_thresholds(self) -> None:
        self.assertEqual(classify_head_pose(0.0, 0.0), HeadDirection.LOOKING_FORWARD)
        self.assertEqual(classify_head_pose(-25.0, 0.0, yaw_threshold_deg=20.0), HeadDirection.LOOKING_LEFT)
        self.assertEqual(classify_head_pose(22.0, 0.0, yaw_threshold_deg=20.0), HeadDirection.LOOKING_RIGHT)
        self.assertEqual(classify_head_pose(5.0, 18.0, pitch_up_threshold_deg=15.0), HeadDirection.LOOKING_UP)
        self.assertEqual(classify_head_pose(0.0, -20.0, pitch_down_threshold_deg=-15.0), HeadDirection.LOOKING_DOWN)

    def test_disabled_by_default_and_requires_explicit_opt_in(self) -> None:
        default_cfg = HeadPoseConfig()
        self.assertFalse(default_cfg.enabled)
        self.assertFalse(default_cfg.explicit_opt_in)

        est = HeadPoseEstimator(
            default_cfg,
            facemesh_factory=lambda _c: (_ for _ in ()).throw(AssertionError("Must not load FaceMesh when disabled")),
        )
        self.assertFalse(est.is_active)
        obs = est.analyze(FrameSnapshot(1, 1.0, frame=SimpleNamespace(shape=(480, 640, 3)), source=0), now=1.0)
        self.assertEqual(obs.reason, "head_pose_disabled")

        # enabled=True without explicit_opt_in=True also stays inactive.
        no_opt_in = HeadPoseEstimator(HeadPoseConfig(enabled=True, explicit_opt_in=False))
        self.assertFalse(no_opt_in.is_active)

    def test_hold_duration_cooldown_and_rule_events(self) -> None:
        bus = EventBus()
        events: list[Event] = []
        bus.subscribe("*", events.append)

        cfg = HeadPoseConfig(
            enabled=True,
            explicit_opt_in=True,
            hold_duration_sec=1.0,
            cooldown_sec=5.0,
            stability_frames=2,
            emit_looking_down=True,
            emit_looking_away=True,
            emit_looking_forward=True,
            mapped_tag="posture",
            rarity_boost_tier="epic",
            rarity_boost_multiplier=2.0,
        )
        tracker = HeadPoseTracker(cfg, event_bus=bus)

        # Looking down for < 1.0s does not emit rule yet.
        o1 = tracker.update(0.0, -22.0, 0.0, 0.9, frame_id=1, now=1.0)
        o2 = tracker.update(0.0, -22.0, 0.0, 0.9, frame_id=2, now=1.5)
        self.assertEqual(o2.triggered_events, ())

        # At 2.1s (held 1.1s >= 1.0s, stability 3 >= 2) -> emits head_pose.looking_down.
        o3 = tracker.update(0.0, -22.0, 0.0, 0.9, frame_id=3, now=2.1)
        self.assertEqual(o3.triggered_events, ("head_pose.looking_down",))

        down_events = [e for e in events if e.name == "head_pose.looking_down"]
        self.assertEqual(len(down_events), 1)
        self.assertEqual(down_events[0].payload["mapped_tag"], "posture")
        self.assertEqual(down_events[0].payload["rarity_boost_tier"], "epic")

        # Holding continuously does not re-trigger; switching to LOOKING_LEFT and holding fires looking_away.
        o4 = tracker.update(0.0, -22.0, 0.0, 0.9, frame_id=4, now=9.0)
        self.assertEqual(o4.reason, "latched_until_changed")

        tracker.update(-30.0, 0.0, 0.0, 0.9, frame_id=5, now=10.0)
        o6 = tracker.update(-30.0, 0.0, 0.0, 0.9, frame_id=6, now=11.2)
        self.assertEqual(o6.triggered_events, ("head_pose.looking_away",))

        # Returning to forward emits head_pose.looking_forward after hold.
        tracker.update(0.0, 0.0, 0.0, 0.9, frame_id=7, now=12.0)
        o8 = tracker.update(0.0, 0.0, 0.0, 0.9, frame_id=8, now=13.1)
        self.assertEqual(o8.triggered_events, ("head_pose.looking_forward",))

        # Cooldown blocks immediate re-trigger of looking_down before 2.1 + 5.0 = 7.1 (tested on fresh tracker).
        t2 = HeadPoseTracker(cfg)
        t2.update(0.0, -25.0, 0.0, 0.9, frame_id=1, now=1.0)
        t2.update(0.0, -25.0, 0.0, 0.9, frame_id=2, now=2.1)  # fires, cooldown until 7.1
        t2.update(0.0, 0.0, 0.0, 0.9, frame_id=3, now=2.5)
        blocked = t2.update(0.0, -25.0, 0.0, 0.9, frame_id=4, now=4.0)
        self.assertEqual(blocked.reason, "cooldown_active")

    def test_mocked_facemesh_estimator_and_meme_engine_tag_rarity_integration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            normal_vid = root / "normal.mp4"
            posture_vid = root / "posture_epic.mp4"
            normal_vid.write_bytes(b"v")
            posture_vid.write_bytes(b"v")

            bus = EventBus()
            cfg = replace(
                load_config(None),
                playback=PlaybackConfig(memes_dir=tmpdir, mode="until_gone"),
                meme_engine=MemeEngineConfig(
                    rarity_probabilities=RarityProbabilitiesConfig(common=0.5, rare=0.0, epic=0.5, legendary=0.0),
                ),
                head_pose=HeadPoseConfig(
                    enabled=True,
                    explicit_opt_in=True,
                    hold_duration_sec=0.0,
                    cooldown_sec=0.0,
                    stability_frames=1,
                    process_every_n_frames=2,
                    mapped_tag="posture",
                    rarity_boost_tier="epic",
                    rarity_boost_multiplier=10.0,
                ),
            )

            fake_landmarks = [SimpleNamespace(x=0.5, y=0.5)] * 300

            class _FakeFaceMesh:
                def process(self, _rgb):
                    return SimpleNamespace(multi_face_landmarks=[SimpleNamespace(landmark=fake_landmarks)])

                def close(self):
                    pass

            est = HeadPoseEstimator(
                cfg.head_pose,
                event_bus=bus,
                facemesh_factory=lambda _c: _FakeFaceMesh(),
                solvepnp_fn=lambda _lm, _w, _h: (0.0, -25.0, 0.0),  # LOOKING_DOWN
            )

            items = [
                MemeItem(path=str(normal_vid), name="normal.mp4", rarity=RarityTier.COMMON, tags=("general",)),
                MemeItem(path=str(posture_vid), name="posture_epic.mp4", rarity=RarityTier.EPIC, tags=("posture",)),
            ]
            engine = MemeEngine(cfg.playback, cfg.meme_engine, event_bus=bus, rng=random.Random(1), items=items)
            player = MemePlayer(cfg.playback, event_bus=bus, backend=_SilentSpyBackend())
            fsm = DetectionStateMachine(confirm_frames=1, absence_timeout_sec=1.0, cooldown_sec=1.0, event_bus=bus)
            controller = PlaybackController(cfg, event_bus=bus, state_machine=fsm, meme_engine=engine, player=player)
            controller.start()
            try:
                obs = est.analyze(FrameSnapshot(1, 1.0, frame=SimpleNamespace(shape=(480, 640, 3)), source=0), now=1.0)
                self.assertEqual(obs.direction, HeadDirection.LOOKING_DOWN)
                self.assertEqual(obs.triggered_events, ("head_pose.looking_down",))

                # Frame 2 skipped due to process_every_n_frames=2.
                obs2 = est.analyze(FrameSnapshot(2, 1.1, frame=SimpleNamespace(shape=(480, 640, 3)), source=0), now=1.1)
                self.assertFalse(obs2.is_fresh)

                # Trigger phone detection -> PlaybackController routes mapped_tag='posture' to MemeEngine.
                fsm.update(
                    DetectionResult(1, 1.0, True, True, True, 0.9, (), (), "hybrid", "cpu"),
                    now=2.0,
                )
                self.assertIsNotNone(player.current_selection)
                assert player.current_selection is not None
                self.assertEqual(player.current_selection.primary.name, "posture_epic.mp4")
            finally:
                est.close()
                controller.stop()


if __name__ == "__main__":
    unittest.main()
