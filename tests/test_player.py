"""Unit tests for Phase 3 MemePlayer (VLC mock, OpenCV fallback, 9:16 fit) and PlaybackController."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import threading
import time
import unittest

from phoneguard.config import (
    AppConfig,
    DatabaseConfig,
    LoggingConfig,
    MemeEngineConfig,
    PlaybackConfig,
    RarityProbabilitiesConfig,
    load_config,
)
from phoneguard.database import DatabaseManager, MemeHistoryRepository, SessionRepository
from phoneguard.detector import DetectionResult
from phoneguard.event_bus import Event, EventBus
from phoneguard.meme_engine import MemeEngine, MemeItem, RarityTier
from phoneguard.player import (
    MemePlayer,
    MonitorInfo,
    OpenCVFallbackBackend,
    PlaybackController,
    PlaybackStatus,
    VLCPlayerBackend,
    compute_fit_geometry,
)
from phoneguard.state_machine import DetectionStateMachine, DetectorState


class _FakeVLCMediaPlayer:
    def __init__(self, finish_quickly: bool = True) -> None:
        self.finish_quickly = finish_quickly
        self.media = None
        self.volume = 100
        self.muted = False
        self.fullscreen = False
        self.paused = False
        self.stopped = False
        self.play_calls = 0
        self._state = "State.NothingSpecial"

    def set_media(self, media) -> None:
        self.media = media

    def play(self) -> int:
        self.play_calls += 1
        self.stopped = False
        self._state = "State.Playing"
        return 0

    def is_playing(self) -> bool:
        return self._state == "State.Playing"

    def get_state(self) -> str:
        if self.finish_quickly and self._state == "State.Playing" and not self.paused:
            self._state = "State.Ended"
        return self._state

    def set_pause(self, flag: int) -> None:
        self.paused = bool(flag)

    def stop(self) -> None:
        self.stopped = True
        self._state = "State.Stopped"

    def audio_set_volume(self, volume: int) -> None:
        self.volume = volume

    def audio_set_mute(self, muted: bool) -> None:
        self.muted = muted

    def set_fullscreen(self, fs: bool) -> None:
        self.fullscreen = fs

    def release(self) -> None:
        pass


class _FakeVLCModule:
    def __init__(self, finish_quickly: bool = True) -> None:
        self.player = _FakeVLCMediaPlayer(finish_quickly=finish_quickly)

    def Instance(self, *_args):
        player = self.player

        class _Inst:
            def media_player_new(self):
                return player

            def media_new(self, path: str):
                return {"path": path}

            def release(self):
                pass

        return _Inst()


class _BrokenCV2:
    WINDOW_NORMAL = 0
    WND_PROP_FULLSCREEN = 1
    WINDOW_FULLSCREEN = 1
    CAP_PROP_FPS = 5

    def namedWindow(self, *_args):
        pass

    def moveWindow(self, *_args):
        pass

    def setWindowProperty(self, *_args):
        pass

    def VideoCapture(self, _path):
        class _BadCap:
            def isOpened(self) -> bool:
                return False

            def release(self) -> None:
                pass

        return _BadCap()

    def destroyWindow(self, *_args):
        pass


class TestMemePlayerAndController(unittest.TestCase):
    """Tests for 9:16 fit math, mocked VLC playback, OpenCV fallback, and trigger/cooldown integration."""

    def test_vertical_video_fit_geometry_preserves_aspect_without_stretching(self) -> None:
        # 9:16 vertical clip (1080x1920) on a 1920x1080 monitor.
        geom_blur = compute_fit_geometry(1080, 1920, 1920, 1080, fit_mode="blur_pad")
        self.assertTrue(geom_blur.is_vertical)
        self.assertEqual((geom_blur.scale_w, geom_blur.scale_h), (608, 1080))
        self.assertEqual(geom_blur.offset_x, (1920 - 608) // 2)
        self.assertEqual(geom_blur.offset_y, 0)

        geom_contain = compute_fit_geometry(1080, 1920, 1920, 1080, fit_mode="contain")
        self.assertEqual((geom_contain.scale_w, geom_contain.scale_h), (608, 1080))

        geom_cover = compute_fit_geometry(1080, 1920, 1920, 1080, fit_mode="cover")
        self.assertEqual((geom_cover.crop_w, geom_cover.crop_h), (1920, 1080))
        self.assertGreater(geom_cover.scale_h, 1080)

    def test_vlc_backend_playback_controls_and_fallback_when_vlc_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vid = Path(tmpdir) / "clip.mp4"
            vid.write_bytes(b"video")

            fake_vlc = _FakeVLCModule(finish_quickly=False)
            cfg = PlaybackConfig(volume=70, muted=False, mode="until_gone", preferred_backend="vlc")
            bus = EventBus()
            player = MemePlayer(
                cfg,
                event_bus=bus,
                vlc_module=fake_vlc,
                monitors=[MonitorInfo(index=0, x=0, y=0, width=1280, height=720)],
            )
            self.assertEqual(player.backend_name, "vlc")
            self.assertTrue(player.capabilities.audio)

            item = MemeItem(path=str(vid), name="clip.mp4", rarity=RarityTier.RARE)
            from phoneguard.meme_engine import MemeSelection

            player.play_selection(MemeSelection(items=(item,), selected_tier=RarityTier.RARE))
            deadline = time.monotonic() + 1.5
            while player.status() != PlaybackStatus.PLAYING and time.monotonic() < deadline:
                time.sleep(0.01)

            self.assertEqual(player.status(), PlaybackStatus.PLAYING)
            player.set_volume(40)
            player.set_muted(True)
            self.assertEqual(fake_vlc.player.volume, 40)
            self.assertTrue(fake_vlc.player.muted)

            player.pause()
            self.assertEqual(player.status(), PlaybackStatus.PAUSED)
            player.resume()
            self.assertEqual(player.status(), PlaybackStatus.PLAYING)
            player.skip()
            player.shutdown()
            self.assertEqual(player.status(), PlaybackStatus.STOPPED)

            # Fallback when VLC raises / is missing:
            class _MissingVLC:
                def Instance(self, *_a):
                    raise OSError("libvlc.dll not found")

            fallback_player = MemePlayer(
                PlaybackConfig(preferred_backend="auto"),
                vlc_module=_MissingVLC(),
                cv2_module=_BrokenCV2(),
            )
            self.assertEqual(fallback_player.backend_name, "opencv")
            self.assertFalse(fallback_player.capabilities.audio)
            self.assertFalse(fallback_player.capabilities.volume_control)
            self.assertGreater(len(fallback_player.capabilities.limitations), 0)

    def test_opencv_fallback_reports_corrupt_or_unsupported_file_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_vid = Path(tmpdir) / "corrupt.mp4"
            bad_vid.write_bytes(b"not-a-real-codec")

            bus = EventBus()
            errors: list[Event] = []
            bus.subscribe("playback.error", errors.append)

            player = MemePlayer(
                PlaybackConfig(preferred_backend="opencv", mode="play_once"),
                event_bus=bus,
                cv2_module=_BrokenCV2(),
            )
            from phoneguard.meme_engine import MemeSelection

            done = threading.Event()
            player.play_selection(
                MemeSelection(
                    items=(MemeItem(path=str(bad_vid), name="corrupt.mp4"),),
                    selected_tier=RarityTier.COMMON,
                ),
                on_finished=done.set,
            )
            self.assertTrue(done.wait(timeout=1.5))
            self.assertTrue(any("missing codec" in e.payload["message"] for e in errors))

    def test_trigger_play_once_until_gone_cooldown_and_sqlite_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            vid = root / "funny.mp4"
            vid.write_bytes(b"video")

            base = load_config(None)
            cfg = replace(
                base,
                playback=PlaybackConfig(
                    memes_dir=str(root),
                    mode="play_once",
                    cooldown_sec=5.0,
                    volume=65,
                    muted=False,
                    preferred_backend="vlc",
                ),
                meme_engine=MemeEngineConfig(
                    rarity_probabilities=RarityProbabilitiesConfig(common=0.0, rare=0.0, epic=0.0, legendary=1.0),
                ),
                database=DatabaseConfig(path=str(root / "db.sqlite"), wal_mode=False),
                logging=LoggingConfig(log_dir=str(root / "logs")),
            )

            db = DatabaseManager(cfg.database)
            db.initialize()
            try:
                session = SessionRepository(db).create_session({})
                history = MemeHistoryRepository(db)
                bus = EventBus()
                fsm = DetectionStateMachine(
                    confirm_frames=1,
                    absence_timeout_sec=2.0,
                    cooldown_sec=cfg.playback.cooldown_sec,
                    event_bus=bus,
                )
                fake_vlc = _FakeVLCModule(finish_quickly=True)
                player = MemePlayer(cfg.playback, event_bus=bus, vlc_module=fake_vlc)
                engine = MemeEngine(
                    cfg.playback,
                    cfg.meme_engine,
                    event_bus=bus,
                    items=[MemeItem(path=str(vid), name="funny.mp4", rarity=RarityTier.LEGENDARY)],
                )

                finished_cooldown = threading.Event()
                bus.subscribe(
                    "state.changed",
                    lambda e: finished_cooldown.set()
                    if e.payload.get("current_state") == DetectorState.COOLDOWN.value
                    else None,
                )

                controller = PlaybackController(
                    cfg,
                    event_bus=bus,
                    state_machine=fsm,
                    meme_engine=engine,
                    player=player,
                    meme_history=history,
                    session_id=session.id,
                )
                controller.start()
                try:
                    # Trigger PLAYING -> play_once completes -> auto-transitions to COOLDOWN.
                    fsm.update(
                        DetectionResult(
                            frame_id=1,
                            timestamp=1.0,
                            is_fresh=True,
                            phone_detected=True,
                            pickup_candidate=True,
                            confidence=0.92,
                            phone_boxes=(),
                            person_boxes=(),
                            strategy="hybrid",
                            device="cpu",
                        ),
                        now=10.0,
                    )
                    self.assertTrue(finished_cooldown.wait(timeout=2.0), "play_once did not transition to COOLDOWN")
                    self.assertEqual(fsm.state, DetectorState.COOLDOWN)
                    self.assertEqual(history.count_plays(session.id), 1)
                    rec = history.list_recent(limit=1, session_id=session.id)[0]
                    self.assertTrue(rec.is_jackpot)
                    self.assertEqual(rec.rarity, "legendary")
                    self.assertEqual(rec.backend, "vlc")

                    # Detections during cooldown must NOT trigger playback again.
                    fsm.update(
                        DetectionResult(
                            frame_id=2,
                            timestamp=2.0,
                            is_fresh=True,
                            phone_detected=True,
                            pickup_candidate=True,
                            confidence=0.95,
                            phone_boxes=(),
                            person_boxes=(),
                            strategy="hybrid",
                            device="cpu",
                        ),
                        now=11.0,
                    )
                    self.assertEqual(fsm.state, DetectorState.COOLDOWN)
                    self.assertEqual(history.count_plays(session.id), 1)
                finally:
                    controller.stop()
            finally:
                db.close()

    def test_until_gone_stops_playback_when_phone_absent(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vid = Path(tmpdir) / "loop_meme.mp4"
            vid.write_bytes(b"video")

            base = load_config(None)
            cfg = replace(
                base,
                playback=PlaybackConfig(
                    memes_dir=tmpdir,
                    mode="until_gone",
                    cooldown_sec=4.0,
                    volume=80,
                    muted=True,
                    preferred_backend="vlc",
                ),
            )
            bus = EventBus()
            fsm = DetectionStateMachine(
                confirm_frames=1,
                absence_timeout_sec=2.0,
                cooldown_sec=cfg.playback.cooldown_sec,
                event_bus=bus,
            )
            fake_vlc = _FakeVLCModule(finish_quickly=False)
            player = MemePlayer(cfg.playback, event_bus=bus, vlc_module=fake_vlc)
            engine = MemeEngine(
                cfg.playback,
                cfg.meme_engine,
                event_bus=bus,
                items=[MemeItem(path=str(vid), name="loop_meme.mp4", rarity=RarityTier.COMMON)],
            )
            controller = PlaybackController(cfg, event_bus=bus, state_machine=fsm, meme_engine=engine, player=player)
            controller.start()
            try:
                fsm.update(
                    DetectionResult(1, 1.0, True, True, True, 0.9, (), (), "hybrid", "cpu"),
                    now=1.0,
                )
                deadline = time.monotonic() + 1.5
                while player.status() != PlaybackStatus.PLAYING and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertEqual(player.status(), PlaybackStatus.PLAYING)
                self.assertTrue(fake_vlc.player.muted)

                # Absence timeout reached -> PLAYING -> COOLDOWN -> player stopped immediately.
                fsm.update(
                    DetectionResult(2, 3.5, True, False, False, 0.0, (), (), "hybrid", "cpu"),
                    now=3.5,
                )
                self.assertEqual(fsm.state, DetectorState.COOLDOWN)
                self.assertEqual(player.status(), PlaybackStatus.STOPPED)
            finally:
                controller.stop()


if __name__ == "__main__":
    unittest.main()
