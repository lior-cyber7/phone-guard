"""Unit tests for CameraCapture, LatestFrameBuffer, failure handling, and reconnection."""

from __future__ import annotations

import threading
import time
import unittest

from phoneguard.camera import (
    CameraCapture,
    CameraSourceError,
    FrameSnapshot,
    LatestFrameBuffer,
    build_camera_error_message,
    is_network_source,
    is_video_file_source,
)
from phoneguard.config import CameraConfig
from phoneguard.event_bus import Event, EventBus


class _FakeVideoCapture:
    """Mock OpenCV VideoCapture for deterministic capture, failure, and reconnect testing."""

    def __init__(self, frames, fail_after: int | None = None) -> None:
        self._frames = list(frames)
        self._fail_after = fail_after
        self._index = 0
        self._opened = True
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        if self._fail_after is not None and self._index >= self._fail_after:
            return False, None
        if self._index >= len(self._frames):
            return False, None
        frame = self._frames[self._index]
        self._index += 1
        return True, frame

    def set(self, prop_id: int, value: float) -> bool:
        if prop_id == 1 and value == 0:
            self._index = 0
            return True
        return True

    def release(self) -> None:
        self._opened = False
        self.released = True


class TestCameraSubsystem(unittest.TestCase):
    """Tests for camera source classification, stale-frame dropping, pause/consent, and reconnection."""

    def test_source_classification_and_clear_error_messages(self) -> None:
        self.assertTrue(is_network_source("rtsp://192.168.1.10:554/stream"))
        self.assertTrue(is_network_source("http://192.168.1.50:8080/video"))
        self.assertFalse(is_network_source(0))
        self.assertTrue(is_video_file_source("samples/test_clip.mp4"))
        self.assertFalse(is_video_file_source("http://127.0.0.1:4747/video"))

        usb_msg = build_camera_error_message(1)
        net_msg = build_camera_error_message("http://192.168.1.20:8080/video")
        file_msg = build_camera_error_message("missing.mp4")

        self.assertIn("webcam index 1", usb_msg)
        self.assertIn("network camera stream", net_msg)
        self.assertIn("video file 'missing.mp4'", file_msg)

    def test_latest_frame_buffer_drops_stale_unread_frames(self) -> None:
        buf = LatestFrameBuffer()
        buf.put(FrameSnapshot(frame_id=1, timestamp=1.0, frame="f1", source=0))
        buf.put(FrameSnapshot(frame_id=2, timestamp=2.0, frame="f2", source=0))
        buf.put(FrameSnapshot(frame_id=3, timestamp=3.0, frame="f3", source=0))

        self.assertEqual(buf.dropped_frames, 2)
        latest = buf.get(last_frame_id=0, timeout=0.05)
        self.assertIsNotNone(latest)
        assert latest is not None
        self.assertEqual(latest.frame_id, 3)
        self.assertEqual(latest.frame, "f3")

        # Waiting with last_frame_id == 3 times out cleanly without returning stale frame.
        self.assertIsNone(buf.get(last_frame_id=3, timeout=0.02))

    def test_camera_failure_and_reconnection_backoff(self) -> None:
        bus = EventBus()
        events: list[Event] = []
        bus.subscribe("*", events.append)

        attempts = 0
        opened_caps: list[_FakeVideoCapture] = []
        recovered = threading.Event()

        def factory(_src, _w, _h, _fps):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise CameraSourceError(build_camera_error_message(0, "busy"))
            cap = _FakeVideoCapture(["frame_a", "frame_b"], fail_after=2)
            opened_caps.append(cap)
            if attempts >= 2:
                recovered.set()
            return cap

        cfg = CameraConfig(
            source=0,
            reconnect_delay_sec=0.01,
            max_reconnect_delay_sec=0.04,
            read_timeout_sec=0.2,
        )
        cam = CameraCapture(cfg, event_bus=bus, capture_factory=factory)
        cam.start()
        try:
            self.assertTrue(recovered.wait(timeout=2.0), "Camera did not reconnect in time")
            snap = cam.read_latest(last_frame_id=0, timeout=1.0)
            self.assertIsNotNone(snap)
            assert snap is not None
            self.assertIn(snap.frame, {"frame_a", "frame_b"})
        finally:
            cam.stop()

        event_names = [e.name for e in events]
        self.assertIn("camera.error", event_names)
        self.assertIn("camera.connected", event_names)
        self.assertGreaterEqual(cam.stats.reconnect_count, 1)
        self.assertTrue(all(c.released for c in opened_caps))

    def test_pause_and_consent_revocation_release_camera(self) -> None:
        created_caps: list[_FakeVideoCapture] = []
        first_frame_seen = threading.Event()

        def factory(_src, _w, _h, _fps):
            cap = _FakeVideoCapture(["f1"] * 50)
            created_caps.append(cap)
            return cap

        cfg = CameraConfig(source=0, reconnect_delay_sec=0.01, max_reconnect_delay_sec=0.02)
        cam = CameraCapture(cfg, capture_factory=factory)
        cam.start()
        try:
            snap = cam.read_latest(last_frame_id=0, timeout=1.0)
            self.assertIsNotNone(snap)
            first_frame_seen.set()

            cam.pause()
            self.assertTrue(cam.stats.is_paused)
            self.assertFalse(cam.stats.is_connected)
            self.assertTrue(created_caps[0].released)

            # Revoking consent also prevents resuming capture until consent is restored.
            cam.set_consent(False)
            self.assertFalse(cam.stats.consent_granted)
            cam.resume()
            time.sleep(0.05)
            self.assertFalse(cam.stats.is_connected)
        finally:
            cam.stop()

    def test_video_file_eof_without_loop_stops_cleanly(self) -> None:
        bus = EventBus()
        eof_event = threading.Event()
        bus.subscribe("camera.eof", lambda _e: eof_event.set())

        def factory(_src, _w, _h, _fps):
            return _FakeVideoCapture(["v1", "v2"])

        cfg = CameraConfig(source="demo.mp4", fps=120, loop_video_file=False)
        cam = CameraCapture(cfg, event_bus=bus, capture_factory=factory)
        cam.start()
        try:
            self.assertTrue(eof_event.wait(timeout=1.5))
            self.assertEqual(cam.stats.frames_captured, 2)
        finally:
            cam.stop()


if __name__ == "__main__":
    unittest.main()
