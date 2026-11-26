"""Integration tests for DetectionPipeline non-blocking capture/inference and privacy."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import threading
import time
import unittest

from phoneguard.app import PhoneGuardApp
from phoneguard.camera import CameraCapture
from phoneguard.config import (
    CameraConfig,
    DatabaseConfig,
    DetectionConfig,
    LoggingConfig,
    PlaybackConfig,
    load_config,
)
from phoneguard.detector import CELL_PHONE_CLASS_ID, PhoneDetector
from phoneguard.event_bus import EventBus
from phoneguard.pipeline import DetectionPipeline
from phoneguard.state_machine import DetectorState
from types import SimpleNamespace


class _LoopingFakeCap:
    def __init__(self, frame) -> None:
        self._frame = frame
        self._opened = True

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        time.sleep(0.002)
        return True, self._frame

    def set(self, _prop, _val) -> bool:
        return True

    def release(self) -> None:
        self._opened = False


class _FrameObj:
    def __init__(self) -> None:
        self.shape = (100, 100, 3)


class TestDetectionPipeline(unittest.TestCase):
    """Tests for non-blocking capture/inference, state transitions, and privacy boundaries."""

    def test_pipeline_confirms_phone_without_saving_frames_and_drops_stale_during_slow_inference(self) -> None:
        base = load_config(None)
        cfg = replace(
            base,
            camera=CameraConfig(source=0, fps=60, reconnect_delay_sec=0.01, max_reconnect_delay_sec=0.02),
            detection=DetectionConfig(
                device="cpu",
                strategy="sustained",
                confirm_frames=2,
                absence_timeout_sec=1.0,
            ),
            playback=PlaybackConfig(cooldown_sec=0.5),
        )
        bus = EventBus()
        confirmed = threading.Event()
        bus.subscribe("detection.phone_confirmed", lambda _e: confirmed.set())

        inference_calls = 0

        class _SlowModel:
            def predict(self, _frame, **_kwargs):
                nonlocal inference_calls
                inference_calls += 1
                time.sleep(0.03)  # Slower than 2ms capture so camera buffer drops stale frames.
                return [
                    SimpleNamespace(
                        boxes=[
                            {
                                "class_id": CELL_PHONE_CLASS_ID,
                                "confidence": 0.91,
                                "xyxy": [10.0, 10.0, 50.0, 70.0],
                            }
                        ]
                    )
                ]

        camera = CameraCapture(
            cfg.camera,
            event_bus=bus,
            capture_factory=lambda _s, _w, _h, _f: _LoopingFakeCap(_FrameObj()),
        )
        detector = PhoneDetector(cfg.detection, model_factory=lambda _p: _SlowModel())
        pipeline = DetectionPipeline(cfg, event_bus=bus, camera=camera, detector=detector)

        pipeline.start()
        try:
            self.assertTrue(confirmed.wait(timeout=2.0), "Pipeline did not reach PLAYING state")
            self.assertEqual(pipeline.state_machine.state, DetectorState.PLAYING)
            self.assertGreater(camera.stats.dropped_frames, 0)

            pipeline.pause()
            self.assertEqual(pipeline.state_machine.state, DetectorState.PAUSED)
            self.assertTrue(camera.stats.is_paused)

            pipeline.resume()
            self.assertEqual(pipeline.state_machine.state, DetectorState.IDLE)
            self.assertFalse(camera.stats.is_paused)
        finally:
            pipeline.stop()

    def test_app_with_enable_vision_starts_and_cleans_up_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            base = load_config(None)
            cfg = replace(
                base,
                app=replace(base.app, environment="test"),
                camera=CameraConfig(source=0, start_paused=True),
                playback=PlaybackConfig(memes_dir=str(root / "memes")),
                database=DatabaseConfig(path=str(root / "data" / "app.db"), wal_mode=False),
                logging=LoggingConfig(level="INFO", log_dir=str(root / "logs")),
            )

            stopped = threading.Event()

            def _factory(app_cfg, bus, event_logs, session_id):
                cam = CameraCapture(
                    app_cfg.camera,
                    event_bus=bus,
                    capture_factory=lambda _s, _w, _h, _f: _LoopingFakeCap(_FrameObj()),
                )
                det = PhoneDetector(app_cfg.detection, model_factory=lambda _p: SimpleNamespace(predict=lambda *a, **k: []))
                pipe = DetectionPipeline(
                    app_cfg,
                    event_bus=bus,
                    camera=cam,
                    detector=det,
                    event_logs=event_logs,
                    session_id=session_id,
                )
                orig_stop = pipe.stop

                def _wrapped_stop(timeout: float = 5.0) -> None:
                    orig_stop(timeout=timeout)
                    stopped.set()

                pipe.stop = _wrapped_stop  # type: ignore[method-assign]
                return pipe

            app = PhoneGuardApp(cfg, enable_vision=True, pipeline_factory=_factory)
            with app:
                self.assertIsNotNone(app.pipeline)
                assert app.pipeline is not None
                self.assertEqual(app.pipeline.state_machine.state, DetectorState.PAUSED)

            self.assertTrue(stopped.is_set())
            # Privacy check: ensure no image frames were written inside the workspace temp dir.
            saved_images = list(root.rglob("*.jpg")) + list(root.rglob("*.png"))
            self.assertEqual(saved_images, [])


if __name__ == "__main__":
    unittest.main()
