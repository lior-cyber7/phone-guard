"""Threaded camera capture, low-latency frame buffer, and shared vision helpers."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Optional

from phoneguard.config import CameraConfig
from phoneguard.event_bus import EventBus

_NETWORK_PREFIXES = ("http://", "https://", "rtsp://", "rtsps://", "udp://")


class CameraError(RuntimeError):
    """Base error for camera initialization and capture failures."""


class CameraSourceError(CameraError):
    """Raised when a configured camera or video source cannot be opened."""


@dataclass(frozen=True)
class FrameSnapshot:
    """In-memory frame snapshot passed from capture thread to inference worker."""

    frame_id: int
    timestamp: float
    frame: Any
    source: int | str


@dataclass(frozen=True)
class CameraStats:
    """Thread-safe snapshot of camera runtime statistics."""

    is_connected: bool
    is_paused: bool
    consent_granted: bool
    frames_captured: int
    dropped_frames: int
    reconnect_count: int
    last_error: Optional[str]


def bgr_to_rgb(frame: Any, cv2_module: Any = None) -> tuple[Any, Any]:
    """Convert a BGR frame to RGB using cv2 when available, returning ``(rgb_frame, cv2_module)``."""
    if cv2_module is None:
        try:
            import cv2 as cv2_module  # type: ignore
        except ModuleNotFoundError:
            return frame, None
    if hasattr(cv2_module, "cvtColor") and hasattr(cv2_module, "COLOR_BGR2RGB"):
        try:
            return cv2_module.cvtColor(frame, cv2_module.COLOR_BGR2RGB), cv2_module
        except Exception:
            return frame, cv2_module
    return frame, cv2_module


class HoldLatchTracker:
    """Shared stability-frame, hold-duration, latch, and cooldown state helper for vision trackers."""

    def __init__(self) -> None:
        self.candidate: Any = None
        self.stability_count: int = 0
        self.hold_started_at: Optional[float] = None
        self.latched: Any = None
        self.cooldown_until: dict[Any, float] = {}
        self.last_fresh_frame_id: int = 0

    def reset(self) -> None:
        self.candidate = None
        self.stability_count = 0
        self.hold_started_at = None
        self.latched = None

    def mark_fresh(self, frame_id: int, is_fresh: bool) -> bool:
        if not is_fresh or frame_id <= self.last_fresh_frame_id:
            return False
        self.last_fresh_frame_id = frame_id
        return True

    def step_candidate(self, candidate: Any, now: float) -> None:
        if candidate != self.candidate:
            self.candidate = candidate
            self.stability_count = 1
            self.hold_started_at = now
        else:
            self.stability_count += 1


class LatestFrameBuffer:
    """Single-slot thread-safe buffer that always keeps only the newest frame."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._latest: Optional[FrameSnapshot] = None
        self._dropped_frames = 0
        self._last_consumed_id = 0

    @property
    def dropped_frames(self) -> int:
        with self._cond:
            return self._dropped_frames

    @property
    def latest_frame_id(self) -> int:
        with self._cond:
            return self._latest.frame_id if self._latest is not None else 0

    def put(self, snapshot: FrameSnapshot) -> None:
        with self._cond:
            if self._latest is not None and self._latest.frame_id > self._last_consumed_id:
                self._dropped_frames += 1
            self._latest = snapshot
            self._cond.notify_all()

    def get(self, last_frame_id: int = 0, timeout: Optional[float] = None) -> Optional[FrameSnapshot]:
        with self._cond:
            if self._latest is None or self._latest.frame_id <= last_frame_id:
                self._cond.wait(timeout=timeout)
            if self._latest is None or self._latest.frame_id <= last_frame_id:
                return None
            self._last_consumed_id = self._latest.frame_id
            return self._latest

    def clear(self) -> None:
        with self._cond:
            self._latest = None
            self._cond.notify_all()


def is_network_source(source: int | str) -> bool:
    return isinstance(source, str) and source.strip().lower().startswith(_NETWORK_PREFIXES)


def is_video_file_source(source: int | str) -> bool:
    return isinstance(source, str) and not is_network_source(source)


def build_camera_error_message(source: int | str, detail: str = "") -> str:
    """Build a clear diagnostic message for camera open/read errors."""
    suffix = f" Details: {detail}" if detail else ""
    if isinstance(source, int):
        return (
            f"Unable to open webcam index {source}. Verify the camera is connected, not in use by "
            f"another application, and allowed in Windows Camera privacy settings.{suffix}"
        )
    if is_network_source(source):
        return (
            f"Unable to open network camera stream '{source}'. Verify the device is on the same network, "
            f"the IP Webcam / DroidCam / RTSP URL is reachable, and the stream endpoint (e.g. /video) is correct.{suffix}"
        )
    return f"Unable to open video file '{source}'. Verify the file path exists and its codec is supported by OpenCV.{suffix}"


def open_opencv_capture(
    source: int | str,
    width: int,
    height: int,
    fps: int,
    cv2_module: Any = None,
) -> Any:
    """Open an OpenCV ``VideoCapture`` configured for low-latency capture."""
    if cv2_module is None:
        try:
            import cv2 as cv2_module  # type: ignore
        except ModuleNotFoundError as exc:
            raise CameraError("OpenCV (opencv-python) is not installed. Run 'pip install -r requirements.txt'.") from exc

    if is_video_file_source(source) and not Path(str(source)).exists():
        raise CameraSourceError(build_camera_error_message(source, "File does not exist."))

    cap = None
    if isinstance(source, int) and sys.platform.startswith("win") and hasattr(cv2_module, "CAP_DSHOW"):
        cap = cv2_module.VideoCapture(source, cv2_module.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = None

    if cap is None:
        cap = cv2_module.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise CameraSourceError(build_camera_error_message(source))

    if hasattr(cv2_module, "CAP_PROP_BUFFERSIZE"):
        cap.set(cv2_module.CAP_PROP_BUFFERSIZE, 1)
    if isinstance(source, int):
        for prop, val in (("CAP_PROP_FRAME_WIDTH", width), ("CAP_PROP_FRAME_HEIGHT", height), ("CAP_PROP_FPS", fps)):
            if hasattr(cv2_module, prop):
                cap.set(getattr(cv2_module, prop), val)
    return cap


class CameraCapture:
    """Threaded video capture supporting webcams, network streams, and test video files."""

    def __init__(
        self,
        config: CameraConfig,
        event_bus: Optional[EventBus] = None,
        frame_buffer: Optional[LatestFrameBuffer] = None,
        capture_factory: Optional[Callable[[int | str, int, int, int], Any]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._event_bus = event_bus
        self._buffer = frame_buffer or LatestFrameBuffer()
        self._capture_factory = capture_factory or open_opencv_capture
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._logger = logging.getLogger("phoneguard.camera")

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._capture: Any = None

        self._paused = config.start_paused
        self._consent_granted = True
        self._is_connected = False
        self._frames_captured = 0
        self._reconnect_count = 0
        self._last_error: Optional[str] = None
        self._reconnect_requested = False

    @property
    def buffer(self) -> LatestFrameBuffer:
        return self._buffer

    @property
    def stats(self) -> CameraStats:
        with self._lock:
            return CameraStats(
                is_connected=self._is_connected,
                is_paused=self._paused,
                consent_granted=self._consent_granted,
                frames_captured=self._frames_captured,
                dropped_frames=self._buffer.dropped_frames,
                reconnect_count=self._reconnect_count,
                last_error=self._last_error,
            )

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_loop, name="CameraCapture", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        self._release_capture()
        self._buffer.clear()
        with self._lock:
            self._thread = None
            self._is_connected = False

    def pause(self) -> None:
        with self._lock:
            if not self._paused:
                self._paused = True
                self._logger.info("Camera capture paused.")
        self._release_capture()
        self._buffer.clear()
        self._publish("camera.paused", {"source": str(self._config.source)})

    def resume(self) -> None:
        with self._lock:
            if self._paused:
                self._paused = False
                self._logger.info("Camera capture resumed.")
        self._publish("camera.resumed", {"source": str(self._config.source)})

    def set_consent(self, granted: bool) -> None:
        with self._lock:
            self._consent_granted = bool(granted)
        if not granted:
            self._logger.info("Camera consent revoked; releasing capture device.")
            self._release_capture()
            self._buffer.clear()
            self._publish("camera.consent_revoked", {"source": str(self._config.source)})
        else:
            self._logger.info("Camera consent granted.")
            self._publish("camera.consent_granted", {"source": str(self._config.source)})

    def read_latest(self, last_frame_id: int = 0, timeout: Optional[float] = 0.2) -> Optional[FrameSnapshot]:
        return self._buffer.get(last_frame_id=last_frame_id, timeout=timeout)

    def apply_config(self, config: CameraConfig) -> None:
        with self._lock:
            prev = self._config
            stream_changed = (prev.source, prev.width, prev.height, prev.fps) != (config.source, config.width, config.height, config.fps)
            self._config = config
            if stream_changed:
                self._reconnect_requested = True
                self._last_error = None
        if stream_changed:
            self._buffer.clear()
            self._logger.info("Camera configuration updated (source=%s); reconnecting.", config.source)

    def _publish(self, event_name: str, payload: dict[str, Any]) -> None:
        if self._event_bus is not None:
            self._event_bus.publish(event_name, payload=payload, source="camera")

    def _release_capture(self) -> None:
        with self._lock:
            cap, self._capture = self._capture, None
            was_connected, self._is_connected = self._is_connected, False
        if cap is not None:
            try:
                cap.release()
            except Exception:
                self._logger.exception("Error while releasing camera handle.")
        if was_connected:
            self._publish("camera.disconnected", {"source": str(self._config.source)})

    def _wait_interruptible(self, seconds: float) -> bool:
        deadline = self._clock() + max(0.0, seconds)
        while not self._stop_event.is_set():
            remaining = deadline - self._clock()
            if remaining <= 0:
                return True
            self._sleep(min(remaining, 0.1))
        return False

    def _handle_open_failure(self, message: str, delay_sec: float) -> float:
        with self._lock:
            self._last_error = message
            self._reconnect_count += 1
        self._logger.error("%s Reconnecting in %.1fs...", message, delay_sec)
        self._publish("camera.error", {"source": str(self._config.source), "message": message, "retry_in_sec": delay_sec})
        self._wait_interruptible(delay_sec)
        return min(delay_sec * 2.0, self._config.max_reconnect_delay_sec)

    def _run_loop(self) -> None:
        reconnect_delay = self._config.reconnect_delay_sec
        frame_id = 0
        last_good_frame_at = self._clock()

        while not self._stop_event.is_set():
            with self._lock:
                cfg = self._config
                reconnect_req = self._reconnect_requested
                self._reconnect_requested = False
                cap_local = self._capture
                active = not self._paused and self._consent_granted

            if reconnect_req and cap_local is not None:
                self._release_capture()
                cap_local = None
                reconnect_delay = cfg.reconnect_delay_sec

            if not active:
                self._release_capture()
                self._wait_interruptible(0.1)
                continue

            if cap_local is None:
                try:
                    cap = self._capture_factory(cfg.source, cfg.width, cfg.height, cfg.fps)
                    if cap is None or not cap.isOpened():
                        if cap is not None:
                            cap.release()
                        raise CameraSourceError(build_camera_error_message(cfg.source))
                except Exception as exc:
                    msg = exc.args[0] if isinstance(exc, CameraError) and exc.args else build_camera_error_message(cfg.source, str(exc))
                    reconnect_delay = self._handle_open_failure(str(msg), reconnect_delay)
                    continue

                with self._lock:
                    self._capture = cap_local = cap
                    self._is_connected = True
                    self._last_error = None
                reconnect_delay = cfg.reconnect_delay_sec
                last_good_frame_at = self._clock()
                self._logger.info("Camera connected: source=%s", cfg.source)
                self._publish("camera.connected", {"source": str(cfg.source)})

            is_file = is_video_file_source(cfg.source)
            file_interval = 1.0 / max(1, cfg.fps)
            loop_start = self._clock()

            try:
                ok, frame = cap_local.read()
            except Exception as exc:
                ok, frame = False, None
                self._logger.warning("Camera read raised exception: %s", exc)

            if not ok or frame is None:
                if is_file:
                    if not cfg.loop_video_file:
                        self._logger.info("Reached end of video file '%s'.", cfg.source)
                        self._publish("camera.eof", {"source": str(cfg.source)})
                        self._release_capture()
                        break
                    try:
                        if bool(cap_local.set(1, 0)):
                            ok, frame = cap_local.read()
                    except Exception:
                        ok, frame = False, None
                    if not ok or frame is None:
                        self._release_capture()
                        continue
                else:
                    elapsed = self._clock() - last_good_frame_at
                    msg = (
                        f"Camera read timed out after {elapsed:.1f}s for source '{cfg.source}'."
                        if elapsed >= cfg.read_timeout_sec
                        else f"Failed to read frame from camera source '{cfg.source}'."
                    )
                    self._release_capture()
                    reconnect_delay = self._handle_open_failure(msg, reconnect_delay)
                    continue

            now = self._clock()
            last_good_frame_at = now
            frame_id += 1
            self._buffer.put(FrameSnapshot(frame_id=frame_id, timestamp=now, frame=frame, source=cfg.source))
            with self._lock:
                self._frames_captured += 1

            if is_file:
                remaining = file_interval - (self._clock() - loop_start)
                if remaining > 0:
                    self._wait_interruptible(remaining)
