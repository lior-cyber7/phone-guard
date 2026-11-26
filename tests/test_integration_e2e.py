"""End-to-end Phase 8 integration tests covering PhoneGuardApp, vision, playback, Focus, Dashboard, and edge cases."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import socket
import struct
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

from phoneguard.app import PhoneGuardApp
from phoneguard.camera import CameraCapture
from phoneguard.config import (
    CameraConfig,
    DashboardConfig,
    DatabaseConfig,
    DetectionConfig,
    FocusConfig,
    GesturesConfig,
    LoggingConfig,
    MemeEngineConfig,
    PlaybackConfig,
    load_config,
)
from phoneguard.detector import CELL_PHONE_CLASS_ID, PERSON_CLASS_ID, PhoneDetector
from phoneguard.event_bus import EventBus
from phoneguard.meme_engine import MemeEngine
from phoneguard.pipeline import DetectionPipeline
from phoneguard.player import MemePlayer, PlaybackController, VLCPlayerBackend
from phoneguard.state_machine import DetectorState
from phoneguard.web.app import DashboardTestClient, _parse_multipart_form_data


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_gif_bytes(width: int = 320, height: int = 180, tag: bytes = b"A") -> bytes:
    header = b"GIF89a" + struct.pack("<HHBBB", width, height, 0x80, 0, 0)
    palette = b"\x00\x00\x00\xff\xff\xff"
    gce = b"\x21\xf9\x04\x00\x0a\x00\x00\x00"
    tail = b"\x2c\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x44\x01\x00;" + tag
    return header + palette + gce + tail


class _FakeFrame:
    def __init__(self) -> None:
        self.shape = (240, 320, 3)


class _LoopingFakeCap:
    def __init__(self) -> None:
        self._opened = True
        self._frame = _FakeFrame()

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        time.sleep(0.005)
        return True, self._frame

    def set(self, _prop, _val) -> bool:
        return True

    def release(self) -> None:
        self._opened = False


class _BrokenCap:
    def isOpened(self) -> bool:
        return False

    def read(self):
        return False, None

    def set(self, _prop, _val) -> bool:
        return False

    def release(self) -> None:
        pass


class _FakeVLCMediaPlayer:
    def __init__(self) -> None:
        self.media = None
        self.volume = 85
        self.muted = False
        self.fullscreen = False
        self.play_calls = 0
        self.stop_calls = 0
        self._state = "State.NothingSpecial"

    def set_media(self, media) -> None:
        self.media = media

    def play(self) -> int:
        self.play_calls += 1
        self._state = "State.Playing"
        return 0

    def is_playing(self) -> bool:
        return self._state == "State.Playing"

    def get_state(self) -> str:
        return self._state

    def set_pause(self, _flag: int) -> None:
        pass

    def stop(self) -> None:
        self.stop_calls += 1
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
    def __init__(self) -> None:
        self.player = _FakeVLCMediaPlayer()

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


def _wait_until(predicate, timeout: float = 4.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


class TestPhase8EndToEndIntegration(unittest.TestCase):
    """Full-stack integration and edge-case tests for PhoneGuard Memes."""

    def test_full_app_flow_focus_suppression_stats_and_live_settings_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            memes_dir = tmp / "memes"
            memes_dir.mkdir(parents=True, exist_ok=True)
            meme_file = memes_dir / "solo_meme.gif"
            meme_file.write_bytes(_make_gif_bytes(tag=b"solo"))

            cfg_path = tmp / "config.yaml"
            free_port = _find_free_port()
            base = load_config(None)
            cfg = replace(
                base,
                app=replace(base.app, environment="test"),
                camera=CameraConfig(source=0, fps=60, reconnect_delay_sec=0.01, max_reconnect_delay_sec=0.02),
                detection=DetectionConfig(
                    device="cpu",
                    strategy="hybrid",
                    confirm_frames=2,
                    absence_timeout_sec=0.08,
                ),
                playback=PlaybackConfig(
                    memes_dir=str(memes_dir),
                    jackpot_dir=str(memes_dir / "jackpot"),
                    jackpot_chance=0.0,
                    mode="until_gone",
                    cooldown_sec=0.18,
                    preferred_backend="vlc",
                ),
                meme_engine=MemeEngineConfig(
                    metadata_file=str(memes_dir / "library.json"),
                    recent_history_size=2,
                ),
                gestures=GesturesConfig(enabled=False),
                dashboard=DashboardConfig(
                    enabled=True,
                    host="127.0.0.1",
                    port=free_port,
                    language="ar",
                    thumbnails_dir=str(tmp / "thumbs"),
                    auto_watch_memes_dir=False,
                ),
                focus=FocusConfig(
                    focus_minutes=15,
                    short_break_minutes=5,
                    long_break_minutes=10,
                    rounds_before_long_break=2,
                    phone_behavior_during_focus="gentle_reminder",
                    break_allow_memes=True,
                ),
                database=DatabaseConfig(path=str(tmp / "phoneguard.db"), wal_mode=True),
                logging=LoggingConfig(level="WARNING", log_dir=str(tmp / "logs")),
            )

            phone_present = threading.Event()
            vlc_mod = _FakeVLCModule()

            class _ToggleModel:
                def predict(self, _frame, **_kwargs):
                    if not phone_present.is_set():
                        return [SimpleNamespace(boxes=[])]
                    return [
                        SimpleNamespace(
                            boxes=[
                                {
                                    "class_id": PERSON_CLASS_ID,
                                    "confidence": 0.90,
                                    "xyxy": [20.0, 10.0, 220.0, 230.0],
                                },
                                {
                                    "class_id": CELL_PHONE_CLASS_ID,
                                    "confidence": 0.88,
                                    "xyxy": [90.0, 60.0, 140.0, 130.0],
                                },
                            ]
                        )
                    ]

            def make_pipeline(app_cfg, bus: EventBus, event_logs, session_id: int) -> DetectionPipeline:
                cam = CameraCapture(
                    app_cfg.camera,
                    event_bus=bus,
                    capture_factory=lambda _s, _w, _h, _f: _LoopingFakeCap(),
                )
                det = PhoneDetector(app_cfg.detection, model_factory=lambda _p: _ToggleModel())
                return DetectionPipeline(
                    config=app_cfg,
                    event_bus=bus,
                    camera=cam,
                    detector=det,
                    event_logs=event_logs,
                    session_id=session_id,
                )

            def make_controller(
                app_cfg,
                bus: EventBus,
                pipeline: DetectionPipeline,
                meme_history,
                session_id: int,
            ) -> PlaybackController:
                engine = MemeEngine(app_cfg.playback, app_cfg.meme_engine, event_bus=bus)
                backend = VLCPlayerBackend(app_cfg.playback, vlc_module=vlc_mod)
                player = MemePlayer(app_cfg.playback, event_bus=bus, backend=backend)
                return PlaybackController(
                    config=app_cfg,
                    event_bus=bus,
                    state_machine=pipeline.state_machine,
                    meme_engine=engine,
                    player=player,
                    meme_history=meme_history,
                    session_id=session_id,
                    focus_suppress_fn=app.focus_manager.should_suppress_playback,
                )

            app = PhoneGuardApp(
                cfg,
                enable_vision=True,
                enable_playback=True,
                enable_dashboard=True,
                config_path=cfg_path,
                pipeline_factory=make_pipeline,
                playback_controller_factory=make_controller,
            )

            with app:
                assert app.dashboard_context is not None
                assert app.pipeline is not None
                assert app.playback_controller is not None
                assert app.focus_manager is not None
                assert app.achievement_service is not None
                assert app.history_service is not None

                client = DashboardTestClient(app.dashboard_context)

                # 1. Phone picked up in normal mode -> state PLAYING, VLC starts, stats & play_count increment
                phone_present.set()
                self.assertTrue(_wait_until(lambda: vlc_mod.player.play_calls == 1))
                self.assertTrue(_wait_until(lambda: app.pipeline.state_machine.state == DetectorState.PLAYING))

                # Drop phone -> absence timeout -> cooldown -> IDLE
                phone_present.clear()
                self.assertTrue(_wait_until(lambda: app.pipeline.state_machine.state == DetectorState.IDLE))

                self.assertTrue(_wait_until(lambda: app.achievement_service.build_context().total_detections == 1))
                lib_items = app.library_service.list_items()
                self.assertEqual(len(lib_items), 1)
                self.assertEqual(lib_items[0]["play_count"], 1)

                # 2. Start Focus Mode -> phone detection logs interruption WITHOUT playback or double detection count
                focus_resp = client.post("/api/focus/start")
                self.assertEqual(focus_resp.status_code, 200)
                phone_present.set()
                self.assertTrue(_wait_until(lambda: app.focus_manager.get_status()["total_interruptions"] == 1))
                phone_present.clear()
                time.sleep(0.05)
                self.assertEqual(vlc_mod.player.play_calls, 1)  # Suppressed during active Focus
                # Exactly 1 new detection counted (not double-counted by focus interruption listener)
                self.assertEqual(app.achievement_service.build_context().total_detections, 2)

                self.assertTrue(_wait_until(lambda: app.pipeline.state_machine.state == DetectorState.IDLE))

                # 3. Skip to Short Break -> phone detection plays meme cleanly (single-video library repeats safely)
                skip_resp = client.post("/api/focus/skip")
                self.assertEqual(skip_resp.status_code, 200)
                phone_present.set()
                self.assertTrue(_wait_until(lambda: vlc_mod.player.play_calls == 2))
                phone_present.clear()
                self.assertTrue(_wait_until(lambda: app.pipeline.state_machine.state == DetectorState.IDLE))

                # 4. PUT /api/settings propagates live to pipeline, detector, state machine, player, meme_engine, head_pose
                upd_resp = client.put(
                    "/api/settings",
                    json_body={
                        "detection": {
                            "model_path": "yolov8s.pt",
                            "device": "cpu",
                            "strategy": "sustained",
                            "confidence_threshold": 0.55,
                            "confirm_frames": 3,
                        },
                        "playback": {
                            "mode": "play_once",
                            "fit_mode": "contain",
                            "preferred_backend": "vlc",
                            "monitor_index": 0,
                            "cooldown_sec": 1.0,
                            "volume": 65,
                            "muted": False,
                        },
                        "meme_engine": {
                            "reel_mode_enabled": True,
                            "rarity_probabilities": {
                                "common": 0.50,
                                "rare": 0.30,
                                "epic": 0.15,
                                "legendary": 0.05,
                            },
                        },
                        "head_pose": {
                            "explicit_opt_in": True,
                            "enabled": True,
                            "mapped_tag": "funny",
                            "rarity_boost_tier": "epic",
                        },
                        "dashboard": {
                            "language": "en",
                            "privacy_blur_camera": True,
                            "privacy_hide_paths": True,
                        },
                    },
                )
                self.assertEqual(upd_resp.status_code, 200)
                self.assertEqual(app.pipeline.state_machine._confirm_frames, 3)
                self.assertEqual(app.pipeline.detector._config.model_path, "yolov8s.pt")
                self.assertIsNotNone(app.pipeline.head_pose_estimator)
                self.assertEqual(app.pipeline.head_pose_estimator.tracker._config.mapped_tag, "funny")
                self.assertEqual(app.pipeline.head_pose_estimator.tracker._config.rarity_boost_tier, "epic")
                self.assertEqual(vlc_mod.player.volume, 65)
                self.assertTrue(app.playback_controller.meme_engine._engine_cfg.reel_mode_enabled)

                # 5. PUT /api/focus/config syncs app.config.focus cleanly
                fc_resp = client.put("/api/focus/config", json_body={"focus_minutes": 40})
                self.assertEqual(fc_resp.status_code, 200)
                self.assertEqual(app.config.focus.focus_minutes, 40)

                # 6. Range streaming (206 & 416) on uploaded meme
                vid = lib_items[0]["id"]
                range_resp = client.get(f"/media/meme/{vid}", range_header="bytes=0-5")
                self.assertEqual(range_resp.status_code, 206)
                self.assertEqual(range_resp.body, b"GIF89a")
                self.assertIn("Content-Range", range_resp.headers)
                self.assertEqual(range_resp.headers["Accept-Ranges"], "bytes")

                bad_range = client.get(f"/media/meme/{vid}", range_header="bytes=999999-")
                self.assertEqual(bad_range.status_code, 416)

                # History and statistics match real events
                hist = app.history_service.query(limit=50)
                types = {item["event_type"] for item in hist["items"]}
                self.assertIn("phone_detected", types)
                self.assertIn("meme_played", types)
                self.assertIn("focus", types)

            # Shut down idempotently and verify clean stop
            self.assertFalse(app.is_running)
            app.shutdown()  # second shutdown call is safe no-op

    def test_arabic_multipart_upload_and_missing_camera_or_empty_library_resilience(self) -> None:
        # 1. Verify _parse_multipart_form_data handles raw UTF-8 Arabic filename cleanly
        boundary = "----PhoneGuardBoundary77"
        arabic_name = "ميم_التركيز_العربي.gif"
        gif_payload = _make_gif_bytes(tag=b"arab")
        multipart_body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="rarity"\r\n\r\n'
            f"epic\r\n"
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="files"; filename="{arabic_name}"\r\n'
            f"Content-Type: image/gif\r\n\r\n"
        ).encode("utf-8") + gif_payload + f"\r\n--{boundary}--\r\n".encode("utf-8")

        parsed = _parse_multipart_form_data(
            f"multipart/form-data; boundary={boundary}",
            multipart_body,
        )
        self.assertEqual(len(parsed), 1)
        fname, fdata, meta = parsed[0]
        self.assertEqual(fname, arabic_name)
        self.assertEqual(fdata, gif_payload)
        self.assertEqual(meta["rarity"], "epic")

        # 2. Empty library + failing camera does not crash PhoneGuardApp or DetectionPipeline
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            base = load_config(None)
            cfg = replace(
                base,
                app=replace(base.app, environment="test"),
                camera=CameraConfig(source=99, fps=30, reconnect_delay_sec=0.02, max_reconnect_delay_sec=0.04),
                detection=DetectionConfig(device="cpu", confirm_frames=2, absence_timeout_sec=0.1),
                playback=PlaybackConfig(
                    memes_dir=str(tmp / "empty_memes"),
                    jackpot_dir=str(tmp / "empty_memes" / "jackpot"),
                    cooldown_sec=0.1,
                    preferred_backend="vlc",
                ),
                meme_engine=MemeEngineConfig(metadata_file=str(tmp / "empty_memes" / "library.json")),
                gestures=GesturesConfig(enabled=False),
                dashboard=DashboardConfig(
                    enabled=True,
                    host="127.0.0.1",
                    port=_find_free_port(),
                    thumbnails_dir=str(tmp / "thumbs"),
                    auto_watch_memes_dir=False,
                ),
                database=DatabaseConfig(path=str(tmp / "empty.db")),
                logging=LoggingConfig(level="WARNING", log_dir=str(tmp / "logs")),
            )

            vlc_mod = _FakeVLCModule()
            app = PhoneGuardApp(
                cfg,
                enable_vision=True,
                enable_playback=True,
                enable_dashboard=True,
                pipeline_factory=lambda c, bus, logs, sid: DetectionPipeline(
                    config=c,
                    event_bus=bus,
                    camera=CameraCapture(c.camera, event_bus=bus, capture_factory=lambda *_: _BrokenCap()),
                    detector=PhoneDetector(c.detection, model_factory=lambda _p: None),
                    event_logs=logs,
                    session_id=sid,
                ),
                playback_controller_factory=lambda c, bus, pl, mh, sid: PlaybackController(
                    config=c,
                    event_bus=bus,
                    state_machine=pl.state_machine,
                    meme_engine=MemeEngine(c.playback, c.meme_engine, event_bus=bus),
                    player=MemePlayer(c.playback, event_bus=bus, backend=VLCPlayerBackend(c.playback, vlc_module=vlc_mod)),
                    meme_history=mh,
                    session_id=sid,
                ),
            )
            with app:
                self.assertTrue(
                    _wait_until(lambda: app.pipeline.camera.stats.last_error is not None)
                )
                status = app.dashboard_context.get_system_status()
                self.assertFalse(status["camera"]["connected"])
                self.assertIsNotNone(status["camera"]["last_error"])
                # Triggering PLAYING with empty library logs playback.empty_library gracefully without crash
                empty_evt = threading.Event()
                app.event_bus.subscribe("playback.empty_library", lambda _e: empty_evt.set())
                app.event_bus.publish(
                    "state.changed",
                    payload={"previous_state": "DETECTING", "current_state": "PLAYING"},
                    source="test",
                )
                self.assertTrue(empty_evt.wait(timeout=1.0))
                self.assertEqual(vlc_mod.player.play_calls, 0)


if __name__ == "__main__":
    unittest.main()
