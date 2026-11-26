import JSZip from 'jszip';
import type { AppSettings } from './types';

export interface ProjectFileEntry {
  path: string;
  language: 'python' | 'yaml' | 'json' | 'markdown' | 'text';
  content: string;
}

function formatYamlSource(raw: string): string {
  const trimmed = raw.trim();
  if (/^\d+$/.test(trimmed)) {
    return trimmed;
  }
  return JSON.stringify(trimmed);
}

export function buildConfigYaml(settings: AppSettings): string {
  const roiLine = settings.useRoi
    ? `[${settings.roi.map((v) => v.toFixed(2)).join(', ')}]`
    : 'null';

  return `camera:
  source: ${formatYamlSource(settings.cameraSource)}
  width: 1280
  height: 720
  reconnect_delay_sec: 2.0
  max_reconnect_delay_sec: 30.0
  read_timeout_sec: 5.0

detection:
  model_path: ${JSON.stringify(settings.modelPath)}
  device: ${JSON.stringify(settings.device)}
  confidence_threshold: ${settings.confidenceThreshold.toFixed(2)}
  high_confidence_threshold: ${settings.highConfidenceThreshold.toFixed(2)}
  sustained_frames: ${settings.sustainedFrames}
  strategy: ${JSON.stringify(settings.strategy)}
  process_every_n_frames: ${settings.processEveryNFrames}
  input_size: 640
  roi: ${roiLine}
  use_mediapipe_hands: true
  min_hand_landmarks: 2
  proximity_margin_px: 80
  desk_rejection: ${settings.deskRejection ? 'true' : 'false'}
  stationary_motion_px: 8.0
  stationary_frames: 6
  confirm_frames: ${settings.confirmFrames}
  absence_timeout_sec: ${settings.absenceTimeoutSec.toFixed(1)}

playback:
  memes_dir: "./memes"
  jackpot_dir: "./memes/jackpot"
  jackpot_chance: ${settings.jackpotChance.toFixed(2)}
  mode: ${JSON.stringify(settings.playbackMode)}
  cooldown_sec: ${settings.cooldownSec.toFixed(1)}
  monitor_index: ${settings.monitorIndex}
  volume: ${settings.volume}
  muted: false
  prefer_vlc: true
  supported_extensions:
    - ".mp4"
    - ".mkv"
    - ".webm"
    - ".gif"

ui:
  show_gui: true
  show_debug_overlay: true
  window_name: "PhoneGuard Memes - Debug"

logging:
  level: "INFO"
  log_dir: "./logs"
  max_bytes: 5242880
  backup_count: 3
`;
}

const REQUIREMENTS_TXT = `ultralytics==8.3.50
opencv-python==4.10.0.84
mediapipe==0.10.18
python-vlc==3.0.21203
PyYAML==6.0.2
screeninfo==0.8.1
numpy==1.26.4
Pillow==11.0.0
pytest==8.3.4
`;

const VSCODE_LAUNCH_JSON = `{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "PhoneGuard Memes (Default Config)",
      "type": "debugpy",
      "request": "launch",
      "module": "phoneguard.main",
      "cwd": "\${workspaceFolder}",
      "console": "integratedTerminal",
      "justMyCode": true,
      "args": [
        "--config",
        "config.yaml"
      ]
    },
    {
      "name": "PhoneGuard Memes (Headless / No GUI)",
      "type": "debugpy",
      "request": "launch",
      "module": "phoneguard.main",
      "cwd": "\${workspaceFolder}",
      "console": "integratedTerminal",
      "justMyCode": true,
      "args": [
        "--config",
        "config.yaml",
        "--no-gui"
      ]
    }
  ]
}
`;

const MEMES_README_TXT = `Place your meme video files (.mp4, .mkv, .webm, .gif) directly inside this folder.
Unicode and Arabic filenames are fully supported.

Optional: Place rare "jackpot" meme videos inside ./memes/jackpot/ to trigger
occasionally based on playback.jackpot_chance in config.yaml.
`;

const INIT_PY = `"""PhoneGuard Memes package."""

__all__ = ["__version__"]
__version__ = "1.1.0"
`;

const UTILS_PY = `"""Utility helpers for logging, device selection, source parsing, and FPS tracking."""

from __future__ import annotations

from collections import deque
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys
import time
from typing import Deque


def configure_logging(
    log_dir: Path,
    level: str = "INFO",
    max_bytes: int = 5_242_880,
    backup_count: int = 3,
) -> logging.Logger:
    """Configure UTF-8 structured logging to console and a rotating log file."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "phoneguard.log"

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger("phoneguard")
    root_logger.setLevel(numeric_level)
    root_logger.handlers.clear()
    root_logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(threadName)-14s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        filename=log_file,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(formatter)

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    return root_logger


def resolve_device(preference: str) -> str:
    """Resolve inference device ('auto', 'cpu', or 'cuda') safely."""
    pref = preference.strip().lower()
    if pref == "cpu":
        return "cpu"

    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        cuda_available = False

    if pref == "cuda":
        if not cuda_available:
            logging.getLogger("phoneguard.utils").warning(
                "CUDA requested in config, but no CUDA GPU is available. Falling back to CPU."
            )
            return "cpu"
        return "cuda:0"

    return "cuda:0" if cuda_available else "cpu"


def parse_source(raw: str | int) -> int | str:
    """Convert numeric string camera indices like '0' into int, keeping URLs/paths as str."""
    if isinstance(raw, int):
        return raw
    stripped = str(raw).strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


class FPSCounter:
    """Sliding-window FPS estimator."""

    def __init__(self, window_size: int = 30) -> None:
        self._timestamps: Deque[float] = deque(maxlen=max(2, window_size))

    def tick(self, now: float | None = None) -> float:
        """Record a frame timestamp and return current smoothed FPS."""
        ts = time.monotonic() if now is None else now
        self._timestamps.append(ts)
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed

    @property
    def fps(self) -> float:
        """Return latest computed FPS without recording a new tick."""
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed
`;

const CONFIG_PY = `"""Configuration dataclasses, YAML loader, and validation for PhoneGuard Memes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
import yaml

from phoneguard.utils import parse_source


class ConfigError(ValueError):
    """Raised when configuration values are invalid or unreadable."""


@dataclass(frozen=True)
class CameraConfig:
    source: int | str = 0
    width: int = 1280
    height: int = 720
    reconnect_delay_sec: float = 2.0
    max_reconnect_delay_sec: float = 30.0
    read_timeout_sec: float = 5.0


@dataclass(frozen=True)
class DetectionConfig:
    model_path: str = "yolov8n.pt"
    device: str = "auto"
    confidence_threshold: float = 0.45
    high_confidence_threshold: float = 0.72
    sustained_frames: int = 6
    strategy: str = "hybrid"
    process_every_n_frames: int = 1
    input_size: int = 640
    roi: Optional[tuple[float, float, float, float]] = None
    use_mediapipe_hands: bool = True
    min_hand_landmarks: int = 2
    proximity_margin_px: int = 80
    desk_rejection: bool = True
    stationary_motion_px: float = 8.0
    stationary_frames: int = 6
    confirm_frames: int = 8
    absence_timeout_sec: float = 3.0


@dataclass(frozen=True)
class PlaybackConfig:
    memes_dir: str = "./memes"
    jackpot_dir: str = "./memes/jackpot"
    jackpot_chance: float = 0.05
    mode: str = "until_gone"
    cooldown_sec: float = 10.0
    monitor_index: int = 0
    volume: int = 85
    muted: bool = False
    prefer_vlc: bool = True
    supported_extensions: tuple[str, ...] = (".mp4", ".mkv", ".webm", ".gif")


@dataclass(frozen=True)
class UIConfig:
    show_gui: bool = True
    show_debug_overlay: bool = True
    window_name: str = "PhoneGuard Memes - Debug"


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "INFO"
    log_dir: str = "./logs"
    max_bytes: int = 5_242_880
    backup_count: int = 3


@dataclass(frozen=True)
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    playback: PlaybackConfig = field(default_factory=PlaybackConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def _parse_roi(raw_roi: Any) -> Optional[tuple[float, float, float, float]]:
    if raw_roi is None:
        return None
    if not isinstance(raw_roi, (list, tuple)) or len(raw_roi) != 4:
        raise ConfigError("detection.roi must be null or a 4-item list [x1, y1, x2, y2].")
    coords = tuple(float(v) for v in raw_roi)
    x1, y1, x2, y2 = coords
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ConfigError(
            "detection.roi coordinates must be normalized in [0.0, 1.0] with x1 < x2 and y1 < y2."
        )
    return coords  # type: ignore[return-value]


def validate_config(cfg: AppConfig) -> AppConfig:
    """Validate all configuration fields and return the validated AppConfig."""
    if cfg.camera.width <= 0 or cfg.camera.height <= 0:
        raise ConfigError("camera.width and camera.height must be positive integers.")
    if cfg.camera.reconnect_delay_sec <= 0 or cfg.camera.max_reconnect_delay_sec < cfg.camera.reconnect_delay_sec:
        raise ConfigError("Invalid camera reconnect delay settings.")
    if cfg.camera.read_timeout_sec <= 0:
        raise ConfigError("camera.read_timeout_sec must be > 0.")

    if not (0.05 <= cfg.detection.confidence_threshold <= 0.99):
        raise ConfigError("detection.confidence_threshold must be between 0.05 and 0.99.")
    if not (0.05 <= cfg.detection.high_confidence_threshold <= 0.99):
        raise ConfigError("detection.high_confidence_threshold must be between 0.05 and 0.99.")
    if cfg.detection.device.lower() not in {"auto", "cpu", "cuda"}:
        raise ConfigError("detection.device must be 'auto', 'cpu', or 'cuda'.")
    if cfg.detection.strategy not in {"proximity", "sustained", "hybrid"}:
        raise ConfigError("detection.strategy must be 'proximity', 'sustained', or 'hybrid'.")
    if cfg.detection.process_every_n_frames < 1:
        raise ConfigError("detection.process_every_n_frames must be >= 1.")
    if cfg.detection.input_size < 160:
        raise ConfigError("detection.input_size must be >= 160.")
    if cfg.detection.sustained_frames < 1:
        raise ConfigError("detection.sustained_frames must be >= 1.")
    if cfg.detection.min_hand_landmarks < 1:
        raise ConfigError("detection.min_hand_landmarks must be >= 1.")
    if cfg.detection.stationary_motion_px < 0:
        raise ConfigError("detection.stationary_motion_px must be >= 0.")
    if cfg.detection.stationary_frames < 1:
        raise ConfigError("detection.stationary_frames must be >= 1.")
    if cfg.detection.confirm_frames < 1:
        raise ConfigError("detection.confirm_frames must be >= 1.")
    if cfg.detection.absence_timeout_sec < 0:
        raise ConfigError("detection.absence_timeout_sec must be >= 0.")
    if cfg.detection.proximity_margin_px < 0:
        raise ConfigError("detection.proximity_margin_px must be >= 0.")

    if not (0.0 <= cfg.playback.jackpot_chance <= 1.0):
        raise ConfigError("playback.jackpot_chance must be between 0.0 and 1.0.")
    if cfg.playback.mode not in {"until_gone", "play_once"}:
        raise ConfigError("playback.mode must be 'until_gone' or 'play_once'.")
    if cfg.playback.cooldown_sec < 0:
        raise ConfigError("playback.cooldown_sec must be >= 0.")
    if cfg.playback.monitor_index < 0:
        raise ConfigError("playback.monitor_index must be >= 0.")
    if not (0 <= cfg.playback.volume <= 100):
        raise ConfigError("playback.volume must be between 0 and 100.")
    if not cfg.playback.supported_extensions:
        raise ConfigError("playback.supported_extensions cannot be empty.")

    if cfg.logging.level.upper() not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ConfigError("logging.level must be one of DEBUG, INFO, WARNING, ERROR, CRITICAL.")

    return cfg


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load YAML config from disk (or defaults if omitted) and validate it."""
    raw_data: dict[str, Any] = {}
    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise ConfigError(f"Config file not found: {path}")
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ConfigError(f"Failed to parse YAML config '{path}': {exc}") from exc
        if loaded is not None:
            if not isinstance(loaded, dict):
                raise ConfigError("Top-level YAML structure must be a mapping.")
            raw_data = loaded

    cam_raw = raw_data.get("camera", {}) or {}
    det_raw = raw_data.get("detection", {}) or {}
    play_raw = raw_data.get("playback", {}) or {}
    ui_raw = raw_data.get("ui", {}) or {}
    log_raw = raw_data.get("logging", {}) or {}

    camera_cfg = CameraConfig(
        source=parse_source(cam_raw.get("source", CameraConfig.source)),
        width=int(cam_raw.get("width", CameraConfig.width)),
        height=int(cam_raw.get("height", CameraConfig.height)),
        reconnect_delay_sec=float(cam_raw.get("reconnect_delay_sec", CameraConfig.reconnect_delay_sec)),
        max_reconnect_delay_sec=float(
            cam_raw.get("max_reconnect_delay_sec", CameraConfig.max_reconnect_delay_sec)
        ),
        read_timeout_sec=float(cam_raw.get("read_timeout_sec", CameraConfig.read_timeout_sec)),
    )

    detection_cfg = DetectionConfig(
        model_path=str(det_raw.get("model_path", DetectionConfig.model_path)),
        device=str(det_raw.get("device", DetectionConfig.device)),
        confidence_threshold=float(det_raw.get("confidence_threshold", DetectionConfig.confidence_threshold)),
        high_confidence_threshold=float(
            det_raw.get("high_confidence_threshold", DetectionConfig.high_confidence_threshold)
        ),
        sustained_frames=int(det_raw.get("sustained_frames", DetectionConfig.sustained_frames)),
        strategy=str(det_raw.get("strategy", DetectionConfig.strategy)),
        process_every_n_frames=int(
            det_raw.get("process_every_n_frames", DetectionConfig.process_every_n_frames)
        ),
        input_size=int(det_raw.get("input_size", DetectionConfig.input_size)),
        roi=_parse_roi(det_raw.get("roi", None)),
        use_mediapipe_hands=bool(det_raw.get("use_mediapipe_hands", DetectionConfig.use_mediapipe_hands)),
        min_hand_landmarks=int(det_raw.get("min_hand_landmarks", DetectionConfig.min_hand_landmarks)),
        proximity_margin_px=int(det_raw.get("proximity_margin_px", DetectionConfig.proximity_margin_px)),
        desk_rejection=bool(det_raw.get("desk_rejection", DetectionConfig.desk_rejection)),
        stationary_motion_px=float(det_raw.get("stationary_motion_px", DetectionConfig.stationary_motion_px)),
        stationary_frames=int(det_raw.get("stationary_frames", DetectionConfig.stationary_frames)),
        confirm_frames=int(det_raw.get("confirm_frames", DetectionConfig.confirm_frames)),
        absence_timeout_sec=float(det_raw.get("absence_timeout_sec", DetectionConfig.absence_timeout_sec)),
    )

    ext_raw = play_raw.get("supported_extensions", PlaybackConfig.supported_extensions)
    extensions = tuple(
        ext.lower() if str(ext).startswith(".") else f".{str(ext).lower()}"
        for ext in ext_raw
    )

    playback_cfg = PlaybackConfig(
        memes_dir=str(play_raw.get("memes_dir", PlaybackConfig.memes_dir)),
        jackpot_dir=str(play_raw.get("jackpot_dir", PlaybackConfig.jackpot_dir)),
        jackpot_chance=float(play_raw.get("jackpot_chance", PlaybackConfig.jackpot_chance)),
        mode=str(play_raw.get("mode", PlaybackConfig.mode)),
        cooldown_sec=float(play_raw.get("cooldown_sec", PlaybackConfig.cooldown_sec)),
        monitor_index=int(play_raw.get("monitor_index", PlaybackConfig.monitor_index)),
        volume=int(play_raw.get("volume", PlaybackConfig.volume)),
        muted=bool(play_raw.get("muted", PlaybackConfig.muted)),
        prefer_vlc=bool(play_raw.get("prefer_vlc", PlaybackConfig.prefer_vlc)),
        supported_extensions=extensions,
    )

    ui_cfg = UIConfig(
        show_gui=bool(ui_raw.get("show_gui", UIConfig.show_gui)),
        show_debug_overlay=bool(ui_raw.get("show_debug_overlay", UIConfig.show_debug_overlay)),
        window_name=str(ui_raw.get("window_name", UIConfig.window_name)),
    )

    logging_cfg = LoggingConfig(
        level=str(log_raw.get("level", LoggingConfig.level)).upper(),
        log_dir=str(log_raw.get("log_dir", LoggingConfig.log_dir)),
        max_bytes=int(log_raw.get("max_bytes", LoggingConfig.max_bytes)),
        backup_count=int(log_raw.get("backup_count", LoggingConfig.backup_count)),
    )

    return validate_config(
        AppConfig(
            camera=camera_cfg,
            detection=detection_cfg,
            playback=playback_cfg,
            ui=ui_cfg,
            logging=logging_cfg,
        )
    )
`;

const CAMERA_PY = `"""Low-latency threaded camera reader with watchdog timeout and automatic reconnection."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np


class CameraError(RuntimeError):
    """Raised when the configured video source cannot be opened."""


@dataclass(frozen=True)
class FramePacket:
    """Latest grabbed frame paired with capture timestamp and sequence number."""

    frame: np.ndarray
    timestamp: float
    frame_id: int


def _configure_ffmpeg_timeouts(read_timeout_sec: float) -> None:
    """Configure FFmpeg RTSP/HTTP socket timeouts so blocking network reads unblock quickly."""
    timeout_us = max(1_000_000, int(read_timeout_sec * 1_000_000))
    os.environ.setdefault(
        "OPENCV_FFMPEG_CAPTURE_OPTIONS",
        f"rtsp_transport;tcp|stimeout;{timeout_us}|rw_timeout;{timeout_us}",
    )


class CameraStream:
    """Watchdog-supervised background frame grabber that drops stale frames and recovers from hung reads."""

    def __init__(
        self,
        source: int | str,
        width: int = 1280,
        height: int = 720,
        reconnect_delay_sec: float = 2.0,
        max_reconnect_delay_sec: float = 30.0,
        read_timeout_sec: float = 5.0,
        capture_factory: Optional[Callable[[int | str], Any]] = None,
    ) -> None:
        self._source = source
        self._width = width
        self._height = height
        self._reconnect_delay_sec = reconnect_delay_sec
        self._max_reconnect_delay_sec = max_reconnect_delay_sec
        self._read_timeout_sec = read_timeout_sec
        self._capture_factory = capture_factory
        self._logger = logging.getLogger("phoneguard.camera")

        self._cap: Optional[Any] = None
        self._is_file_source = isinstance(source, str) and Path(source).is_file()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._supervisor_thread: Optional[threading.Thread] = None
        self._reader_thread: Optional[threading.Thread] = None

        self._generation = 0
        self._latest: Optional[FramePacket] = None
        self._frame_counter = 0
        self._last_delivered_id = -1
        self._last_good_read = 0.0
        self._connected = False

    def _open_capture(self) -> Optional[Any]:
        if self._capture_factory is not None:
            cap = self._capture_factory(self._source)
            if cap is not None and cap.isOpened():
                return cap
            if cap is not None:
                cap.release()
            return None

        if isinstance(self._source, int):
            if sys.platform.startswith("win"):
                cap = cv2.VideoCapture(self._source, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(self._source, cv2.CAP_ANY)
            else:
                cap = cv2.VideoCapture(self._source)

            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap
            cap.release()
            return None

        _configure_ffmpeg_timeouts(self._read_timeout_sec)
        cap = cv2.VideoCapture(self._source)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            timeout_ms = int(self._read_timeout_sec * 1000)
            for prop_name in ("CAP_PROP_OPEN_TIMEOUT_MSEC", "CAP_PROP_READ_TIMEOUT_MSEC"):
                prop = getattr(cv2, prop_name, None)
                if prop is not None:
                    try:
                        cap.set(prop, timeout_ms)
                    except Exception:
                        pass
            return cap
        cap.release()
        return None

    def start(self) -> None:
        """Open the video source and start both reader worker and watchdog supervisor."""
        cap = self._open_capture()
        if cap is None:
            hint = (
                "Check camera index, USB connection, and Windows Camera privacy permissions."
                if isinstance(self._source, int)
                else "Verify the stream URL/file path, Wi-Fi network, and that the phone stream app is active."
            )
            raise CameraError(f"Unable to open video source '{self._source}'. {hint}")

        self._stop_event.clear()
        self._spawn_reader(cap)
        self._supervisor_thread = threading.Thread(
            target=self._supervisor_loop,
            name="CameraWatchdog",
            daemon=True,
        )
        self._supervisor_thread.start()
        self._logger.info("Opened video source: %s", self._source)

    def _spawn_reader(self, cap: Any) -> None:
        with self._lock:
            self._generation += 1
            gen = self._generation
            self._cap = cap
            self._connected = True
            self._last_good_read = time.monotonic()

        self._reader_thread = threading.Thread(
            target=self._reader_worker,
            args=(cap, gen),
            name=f"CameraReader-{gen}",
            daemon=True,
        )
        self._reader_thread.start()

    def _invalidate_current_capture(self) -> None:
        with self._lock:
            self._generation += 1
            cap = self._cap
            self._cap = None
            self._connected = False
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def _reader_worker(self, cap: Any, generation: int) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                if generation != self._generation or self._cap is not cap:
                    break

            try:
                ok, frame = cap.read()
            except Exception as exc:
                self._logger.warning("Capture read error on gen %d: %s", generation, exc)
                break

            now = time.monotonic()
            if ok and frame is not None:
                with self._lock:
                    if generation != self._generation:
                        break
                    self._last_good_read = now
                    self._connected = True
                    self._frame_counter += 1
                    self._latest = FramePacket(
                        frame=frame,
                        timestamp=now,
                        frame_id=self._frame_counter,
                    )
                if self._is_file_source:
                    time.sleep(1.0 / 30.0)
                continue

            if self._is_file_source:
                try:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                except Exception:
                    break
                time.sleep(0.01)
                continue

            time.sleep(0.01)

        with self._lock:
            if generation == self._generation:
                self._connected = False

    def _supervisor_loop(self) -> None:
        """Watchdog loop: detects hung cap.read() calls or disconnects and reconnects with backoff."""
        delay = self._reconnect_delay_sec
        poll_interval = min(0.25, max(0.05, self._read_timeout_sec / 4.0))

        while not self._stop_event.is_set():
            if self._stop_event.wait(poll_interval):
                break

            with self._lock:
                cap = self._cap
                last_good = self._last_good_read
                reader_alive = self._reader_thread is not None and self._reader_thread.is_alive()

            now = time.monotonic()
            timed_out = cap is not None and (now - last_good >= self._read_timeout_sec)

            if timed_out:
                self._logger.warning(
                    "Camera read hung/timed out after %.1fs; forcing capture reset.",
                    self._read_timeout_sec,
                )
                self._invalidate_current_capture()
                cap = None

            if cap is None or not reader_alive:
                if cap is not None:
                    self._invalidate_current_capture()

                self._logger.warning("Video source disconnected. Reconnecting in %.1fs...", delay)
                if self._stop_event.wait(delay):
                    break
                new_cap = self._open_capture()
                if new_cap is not None:
                    self._spawn_reader(new_cap)
                    delay = self._reconnect_delay_sec
                    self._logger.info("Reconnected to video source: %s", self._source)
                else:
                    delay = min(delay * 1.5, self._max_reconnect_delay_sec)

    def read_latest(self) -> Optional[FramePacket]:
        """Return the newest unseen frame, or None if no new frame arrived yet."""
        with self._lock:
            if self._latest is None or self._latest.frame_id == self._last_delivered_id:
                return None
            self._last_delivered_id = self._latest.frame_id
            return self._latest

    def is_connected(self) -> bool:
        """Return True if the capture device/stream is currently healthy."""
        with self._lock:
            return self._connected

    def stop(self) -> None:
        """Stop watchdog and reader threads and release OpenCV capture resources."""
        self._stop_event.set()
        self._invalidate_current_capture()
        if self._supervisor_thread is not None and self._supervisor_thread.is_alive():
            self._supervisor_thread.join(timeout=2.0)
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.0)
        self._logger.info("Camera stream released.")
`;

const DETECTOR_PY = `"""YOLOv8 phone/person detection with hand-landmark, face-zone, and desk-rejection heuristics."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import logging
import math
from typing import Any, Callable, Optional

import cv2
import numpy as np

from phoneguard.config import DetectionConfig
from phoneguard.utils import resolve_device

COCO_PERSON_CLASS_ID = 0
COCO_CELL_PHONE_CLASS_ID = 67


class ModelLoadError(RuntimeError):
    """Raised when the YOLO model cannot be loaded or downloaded."""


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned pixel bounding box."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def center(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    def expanded(self, margin: int, max_w: int, max_h: int) -> "BoundingBox":
        return BoundingBox(
            x1=max(0, self.x1 - margin),
            y1=max(0, self.y1 - margin),
            x2=min(max_w, self.x2 + margin),
            y2=min(max_h, self.y2 + margin),
        )

    def intersects(self, other: "BoundingBox") -> bool:
        return not (
            self.x2 < other.x1
            or self.x1 > other.x2
            or self.y2 < other.y1
            or self.y1 > other.y2
        )

    def contains_point(self, px: int, py: int) -> bool:
        return self.x1 <= px <= self.x2 and self.y1 <= py <= self.y2


@dataclass(frozen=True)
class PhoneCandidate:
    bbox: BoundingBox
    confidence: float
    near_hand_or_person: bool


@dataclass(frozen=True)
class DetectionResult:
    phone_detected: bool
    phone_picked_up: bool
    max_confidence: float
    reason: str
    is_fresh: bool = True
    phones: list[PhoneCandidate] = field(default_factory=list)
    persons: list[BoundingBox] = field(default_factory=list)
    hand_points: list[tuple[int, int]] = field(default_factory=list)
    roi_px: Optional[BoundingBox] = None


class PhoneDetector:
    """Detects held/picked-up mobile phones while rejecting stationary desk phones."""

    def __init__(
        self,
        config: DetectionConfig,
        yolo_loader: Optional[Callable[[str], Any]] = None,
        hands_loader: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._cfg = config
        self._logger = logging.getLogger("phoneguard.detector")
        self._device = resolve_device(config.device)
        self._sustained_counter = 0
        self._prev_phone_center: Optional[tuple[int, int]] = None
        self._stationary_counter = 0
        self._last_result = DetectionResult(
            phone_detected=False,
            phone_picked_up=False,
            max_confidence=0.0,
            reason="init",
            is_fresh=True,
        )

        self._model = yolo_loader(config.model_path) if yolo_loader else self._load_yolo(config.model_path)
        if not config.use_mediapipe_hands:
            self._hands = None
        elif hands_loader is not None:
            self._hands = hands_loader()
        else:
            self._hands = self._load_mediapipe_hands()

        self._logger.info(
            "Detector initialized (model=%s, device=%s, strategy=%s, mediapipe=%s, desk_rejection=%s)",
            config.model_path,
            self._device,
            config.strategy,
            self._hands is not None,
            config.desk_rejection,
        )

    def _load_yolo(self, model_path: str) -> Any:
        try:
            from ultralytics import YOLO

            return YOLO(model_path)
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load YOLOv8 model '{model_path}'. "
                "Ensure internet connectivity for first-time download or provide a valid local .pt file."
            ) from exc

    def _load_mediapipe_hands(self) -> Optional[Any]:
        try:
            import mediapipe as mp

            return mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=0,
                min_detection_confidence=0.45,
                min_tracking_confidence=0.45,
            )
        except Exception as exc:
            self._logger.warning(
                "MediaPipe Hands unavailable (%s). Using face-zone & motion heuristic fallback.",
                exc,
            )
            return None

    def _compute_roi_px(self, frame_w: int, frame_h: int) -> Optional[BoundingBox]:
        if self._cfg.roi is None:
            return None
        rx1, ry1, rx2, ry2 = self._cfg.roi
        return BoundingBox(
            x1=int(rx1 * frame_w),
            y1=int(ry1 * frame_h),
            x2=int(rx2 * frame_w),
            y2=int(ry2 * frame_h),
        )

    def _extract_hand_points(self, rgb_crop: np.ndarray, offset_x: int, offset_y: int) -> list[tuple[int, int]]:
        if self._hands is None:
            return []
        h, w = rgb_crop.shape[:2]
        if h == 0 or w == 0:
            return []
        results = self._hands.process(rgb_crop)
        points: list[tuple[int, int]] = []
        if results and results.multi_hand_landmarks:
            for hand_lms in results.multi_hand_landmarks:
                for lm in hand_lms.landmark:
                    px = offset_x + int(lm.x * w)
                    py = offset_y + int(lm.y * h)
                    points.append((px, py))
        return points

    @staticmethod
    def _person_face_chest_zone(person: BoundingBox) -> BoundingBox:
        """Top 45% of the person box (head, face, upper chest) — avoids lower waist/desk level."""
        height = person.y2 - person.y1
        return BoundingBox(
            x1=person.x1,
            y1=person.y1,
            x2=person.x2,
            y2=person.y1 + int(height * 0.45),
        )

    def analyze(self, frame: np.ndarray, frame_index: int) -> DetectionResult:
        """Run detection on fresh frames; skipped frames return is_fresh=False so FSM counts stay accurate."""
        if frame_index % self._cfg.process_every_n_frames != 0:
            return replace(self._last_result, is_fresh=False)

        frame_h, frame_w = frame.shape[:2]
        roi_px = self._compute_roi_px(frame_w, frame_h)

        if roi_px is not None:
            crop = frame[roi_px.y1 : roi_px.y2, roi_px.x1 : roi_px.x2]
            offset_x, offset_y = roi_px.x1, roi_px.y1
        else:
            crop = frame
            offset_x, offset_y = 0, 0

        if crop.size == 0:
            return replace(self._last_result, is_fresh=False)

        results = self._model.predict(
            source=crop,
            conf=self._cfg.confidence_threshold,
            imgsz=self._cfg.input_size,
            classes=[COCO_PERSON_CLASS_ID, COCO_CELL_PHONE_CLASS_ID],
            device=self._device,
            verbose=False,
        )

        persons: list[BoundingBox] = []
        raw_phones: list[tuple[BoundingBox, float]] = []

        if results:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                xyxy_list = boxes.xyxy.cpu().numpy()
                cls_list = boxes.cls.cpu().numpy()
                conf_list = boxes.conf.cpu().numpy()

                for xyxy, cls_id, conf in zip(xyxy_list, cls_list, conf_list):
                    box = BoundingBox(
                        x1=offset_x + int(xyxy[0]),
                        y1=offset_y + int(xyxy[1]),
                        x2=offset_x + int(xyxy[2]),
                        y2=offset_y + int(xyxy[3]),
                    )
                    cid = int(cls_id)
                    if cid == COCO_PERSON_CLASS_ID:
                        persons.append(box)
                    elif cid == COCO_CELL_PHONE_CLASS_ID:
                        raw_phones.append((box, float(conf)))

        hand_points: list[tuple[int, int]] = []
        if raw_phones and self._hands is not None:
            rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            hand_points = self._extract_hand_points(rgb_crop, offset_x, offset_y)

        candidates: list[PhoneCandidate] = []
        any_hand_or_face_proximity = False
        any_hand_grip = False
        max_conf = 0.0
        primary_center: Optional[tuple[int, int]] = None

        for phone_box, conf in raw_phones:
            max_conf = max(max_conf, conf)
            if primary_center is None:
                primary_center = phone_box.center
            expanded_phone = phone_box.expanded(self._cfg.proximity_margin_px, frame_w, frame_h)

            hand_hits = sum(1 for hx, hy in hand_points if expanded_phone.contains_point(hx, hy))
            near_hand = hand_hits >= self._cfg.min_hand_landmarks
            near_face_chest = any(
                expanded_phone.intersects(self._person_face_chest_zone(person))
                for person in persons
            )
            is_near = near_hand or near_face_chest
            any_hand_grip = any_hand_grip or near_hand
            any_hand_or_face_proximity = any_hand_or_face_proximity or is_near
            candidates.append(
                PhoneCandidate(
                    bbox=phone_box,
                    confidence=conf,
                    near_hand_or_person=is_near,
                )
            )

        phone_detected = len(candidates) > 0
        if primary_center is not None:
            if self._prev_phone_center is not None:
                dx = primary_center[0] - self._prev_phone_center[0]
                dy = primary_center[1] - self._prev_phone_center[1]
                moved = math.hypot(dx, dy)
            else:
                moved = 0.0
            self._prev_phone_center = primary_center

            in_lower_half = primary_center[1] >= int(frame_h * 0.55)
            if moved <= self._cfg.stationary_motion_px and in_lower_half and not any_hand_grip:
                self._stationary_counter += 1
            else:
                self._stationary_counter = 0
        else:
            self._prev_phone_center = None
            self._stationary_counter = 0

        stationary_on_desk = (
            self._cfg.desk_rejection
            and self._stationary_counter >= self._cfg.stationary_frames
            and not any_hand_or_face_proximity
        )

        if phone_detected and max_conf >= self._cfg.high_confidence_threshold and not stationary_on_desk:
            self._sustained_counter += 1
        else:
            self._sustained_counter = 0

        sustained_ok = self._sustained_counter >= self._cfg.sustained_frames

        if stationary_on_desk:
            picked_up = False
            reason = "stationary on desk (rejected)"
        elif self._cfg.strategy == "proximity":
            picked_up = any_hand_or_face_proximity
            reason = (
                "hand/face proximity"
                if picked_up
                else ("no hand/face proximity" if phone_detected else "no phone")
            )
        elif self._cfg.strategy == "sustained":
            picked_up = sustained_ok
            reason = "sustained high conf" if picked_up else ("warming up" if phone_detected else "no phone")
        else:
            picked_up = any_hand_or_face_proximity or sustained_ok
            if any_hand_or_face_proximity:
                reason = "hand/face proximity"
            elif sustained_ok:
                reason = "sustained high conf"
            elif phone_detected:
                reason = "phone on desk/unheld"
            else:
                reason = "no phone"

        self._last_result = DetectionResult(
            phone_detected=phone_detected,
            phone_picked_up=picked_up,
            max_confidence=max_conf,
            reason=reason,
            is_fresh=True,
            phones=candidates,
            persons=persons,
            hand_points=hand_points,
            roi_px=roi_px,
        )
        return self._last_result

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._hands is not None:
            try:
                self._hands.close()
            except Exception:
                pass
            self._hands = None
`;

const STATE_MACHINE_PY = `"""Finite state machine with fresh-frame confirmation gating and absence timeout."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import time
from typing import Callable, Optional


class GuardState(str, Enum):
    IDLE = "IDLE"
    DETECTING = "DETECTING"
    PLAYING = "PLAYING"
    COOLDOWN = "COOLDOWN"


class TransitionAction(str, Enum):
    NONE = "NONE"
    START_PLAYBACK = "START_PLAYBACK"
    STOP_PLAYBACK = "STOP_PLAYBACK"


@dataclass(frozen=True)
class StepResult:
    state: GuardState
    action: TransitionAction
    paused: bool
    confirm_progress: tuple[int, int]
    absence_remaining_sec: float
    cooldown_remaining_sec: float


class PhoneGuardStateMachine:
    """Manages IDLE -> DETECTING -> PLAYING -> COOLDOWN transitions cleanly."""

    def __init__(
        self,
        confirm_frames: int = 8,
        absence_timeout_sec: float = 3.0,
        cooldown_sec: float = 10.0,
        playback_mode: str = "until_gone",
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if confirm_frames < 1:
            raise ValueError("confirm_frames must be >= 1")
        if absence_timeout_sec < 0:
            raise ValueError("absence_timeout_sec must be >= 0")
        if cooldown_sec < 0:
            raise ValueError("cooldown_sec must be >= 0")
        if playback_mode not in {"until_gone", "play_once"}:
            raise ValueError("playback_mode must be 'until_gone' or 'play_once'")

        self._confirm_frames = confirm_frames
        self._absence_timeout_sec = absence_timeout_sec
        self._cooldown_sec = cooldown_sec
        self._playback_mode = playback_mode
        self._time_fn = time_fn

        self._state = GuardState.IDLE
        self._paused = False
        self._consecutive_hits = 0
        self._absence_started_at: Optional[float] = None
        self._cooldown_started_at: Optional[float] = None

    @property
    def state(self) -> GuardState:
        return self._state

    @property
    def paused(self) -> bool:
        return self._paused

    def toggle_pause(self) -> bool:
        """Pause or resume detection; pausing while playing stops playback cleanly."""
        self._paused = not self._paused
        self._consecutive_hits = 0
        self._absence_started_at = None
        return self._paused

    def reset(self) -> None:
        """Reset FSM back to IDLE."""
        self._state = GuardState.IDLE
        self._consecutive_hits = 0
        self._absence_started_at = None
        self._cooldown_started_at = None

    def force_cooldown(self) -> TransitionAction:
        """Immediately transition PLAYING -> COOLDOWN (e.g., on user pause)."""
        if self._state == GuardState.PLAYING:
            self._enter_cooldown(self._time_fn())
            return TransitionAction.STOP_PLAYBACK
        if self._state == GuardState.DETECTING:
            self._state = GuardState.IDLE
            self._consecutive_hits = 0
        return TransitionAction.NONE

    def _enter_cooldown(self, now: float) -> None:
        self._consecutive_hits = 0
        self._absence_started_at = None
        if self._cooldown_sec <= 0:
            self._state = GuardState.IDLE
            self._cooldown_started_at = None
        else:
            self._state = GuardState.COOLDOWN
            self._cooldown_started_at = now

    def update(
        self,
        phone_picked_up: bool,
        playback_finished: bool = False,
        is_fresh: bool = True,
    ) -> StepResult:
        """Advance FSM; confirmation/resets only count on fresh detector runs (is_fresh=True)."""
        now = self._time_fn()
        action = TransitionAction.NONE

        if self._paused:
            if self._state == GuardState.PLAYING:
                self._enter_cooldown(now)
                action = TransitionAction.STOP_PLAYBACK
            elif self._state == GuardState.DETECTING:
                self._state = GuardState.IDLE
                self._consecutive_hits = 0
            return self._build_result(now, action)

        if self._state == GuardState.IDLE:
            if is_fresh and phone_picked_up:
                self._consecutive_hits = 1
                if self._consecutive_hits >= self._confirm_frames:
                    self._state = GuardState.PLAYING
                    self._absence_started_at = None
                    action = TransitionAction.START_PLAYBACK
                else:
                    self._state = GuardState.DETECTING

        elif self._state == GuardState.DETECTING:
            if is_fresh:
                if phone_picked_up:
                    self._consecutive_hits += 1
                    if self._consecutive_hits >= self._confirm_frames:
                        self._state = GuardState.PLAYING
                        self._absence_started_at = None
                        action = TransitionAction.START_PLAYBACK
                else:
                    self._consecutive_hits = 0
                    self._state = GuardState.IDLE

        elif self._state == GuardState.PLAYING:
            if self._playback_mode == "play_once" and playback_finished:
                self._enter_cooldown(now)
                action = TransitionAction.STOP_PLAYBACK
            elif is_fresh and phone_picked_up:
                self._absence_started_at = None
            elif is_fresh and not phone_picked_up:
                if self._absence_started_at is None:
                    self._absence_started_at = now
                if now - self._absence_started_at >= self._absence_timeout_sec:
                    self._enter_cooldown(now)
                    action = TransitionAction.STOP_PLAYBACK
            elif self._absence_started_at is not None and now - self._absence_started_at >= self._absence_timeout_sec:
                self._enter_cooldown(now)
                action = TransitionAction.STOP_PLAYBACK

        elif self._state == GuardState.COOLDOWN:
            assert self._cooldown_started_at is not None
            if now - self._cooldown_started_at >= self._cooldown_sec:
                self._state = GuardState.IDLE
                self._cooldown_started_at = None
                self._consecutive_hits = 0

        return self._build_result(now, action)

    def _build_result(self, now: float, action: TransitionAction) -> StepResult:
        absence_remaining = 0.0
        if self._state == GuardState.PLAYING and self._absence_started_at is not None:
            absence_remaining = max(0.0, self._absence_timeout_sec - (now - self._absence_started_at))

        cooldown_remaining = 0.0
        if self._state == GuardState.COOLDOWN and self._cooldown_started_at is not None:
            cooldown_remaining = max(0.0, self._cooldown_sec - (now - self._cooldown_started_at))

        return StepResult(
            state=self._state,
            action=action,
            paused=self._paused,
            confirm_progress=(self._consecutive_hits, self._confirm_frames),
            absence_remaining_sec=absence_remaining,
            cooldown_remaining_sec=cooldown_remaining,
        )
`;

const PLAYER_PY = `"""Non-blocking fullscreen meme player with runtime VLC->OpenCV automatic fallback."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import queue
import random
import sys
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image, ImageSequence

from phoneguard.config import PlaybackConfig


def _configure_windows_vlc_paths() -> None:
    """Register standard Windows VLC installation folders before importing python-vlc."""
    if not sys.platform.startswith("win"):
        return

    candidates = [
        Path(os.environ.get("ProgramFiles", r"C:\\Program Files")) / "VideoLAN" / "VLC",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\\Program Files (x86)")) / "VideoLAN" / "VLC",
    ]
    for folder in candidates:
        if (folder / "libvlc.dll").exists():
            os.environ["PATH"] = f"{folder};{os.environ.get('PATH', '')}"
            plugins = folder / "plugins"
            if plugins.exists():
                os.environ.setdefault("VLC_PLUGIN_PATH", str(plugins))
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(str(folder))
                except OSError:
                    pass
            break


_configure_windows_vlc_paths()

try:
    import vlc  # type: ignore

    _VLC_AVAILABLE = True
except Exception:
    vlc = None  # type: ignore
    _VLC_AVAILABLE = False

try:
    import tkinter as tk

    _TK_AVAILABLE = True
except Exception:
    tk = None  # type: ignore
    _TK_AVAILABLE = False


@dataclass(frozen=True)
class MonitorGeometry:
    index: int
    x: int
    y: int
    width: int
    height: int


def get_monitor_geometry(monitor_index: int) -> MonitorGeometry:
    """Resolve target monitor coordinates safely using screeninfo."""
    try:
        from screeninfo import get_monitors

        monitors = get_monitors()
        if monitors:
            idx = max(0, min(monitor_index, len(monitors) - 1))
            mon = monitors[idx]
            return MonitorGeometry(
                index=idx,
                x=int(mon.x),
                y=int(mon.y),
                width=int(mon.width),
                height=int(mon.height),
            )
    except Exception:
        pass
    return MonitorGeometry(index=0, x=0, y=0, width=1920, height=1080)


class MemeSelector:
    """Shuffle-bag playlist selector that never repeats twice in a row and supports Unicode/Arabic names."""

    def __init__(
        self,
        memes_dir: Path,
        jackpot_dir: Path,
        jackpot_chance: float = 0.05,
        extensions: tuple[str, ...] = (".mp4", ".mkv", ".webm", ".gif"),
        rng: Optional[random.Random] = None,
    ) -> None:
        self._memes_dir = memes_dir
        self._jackpot_dir = jackpot_dir
        self._jackpot_chance = jackpot_chance
        self._extensions = {ext.lower() for ext in extensions}
        self._rng = rng or random.Random()

        self._regular_files: list[Path] = []
        self._jackpot_files: list[Path] = []
        self._bag: list[Path] = []
        self._last_played: Optional[Path] = None
        self.reload()

    def _scan_dir(self, directory: Path, exclude_dir: Optional[Path] = None) -> list[Path]:
        if not directory.exists() or not directory.is_dir():
            return []
        found: list[Path] = []
        resolved_exclude = exclude_dir.resolve() if exclude_dir else None
        for entry in sorted(directory.iterdir()):
            if entry.is_file() and entry.suffix.lower() in self._extensions:
                if resolved_exclude and entry.parent.resolve() == resolved_exclude:
                    continue
                found.append(entry)
        return found

    def reload(self) -> int:
        """Rescan meme and jackpot folders and reset the shuffle bag."""
        self._regular_files = self._scan_dir(self._memes_dir, exclude_dir=self._jackpot_dir)
        self._jackpot_files = self._scan_dir(self._jackpot_dir)
        self._bag = []
        return len(self._regular_files) + len(self._jackpot_files)

    @property
    def count(self) -> int:
        return len(self._regular_files) + len(self._jackpot_files)

    def _refill_bag(self) -> None:
        pool = list(self._regular_files) if self._regular_files else list(self._jackpot_files)
        self._rng.shuffle(pool)
        if len(pool) > 1 and self._last_played is not None and pool[-1] == self._last_played:
            swap_idx = self._rng.randrange(0, len(pool) - 1)
            pool[-1], pool[swap_idx] = pool[swap_idx], pool[-1]
        self._bag = pool

    def next_meme(self) -> tuple[Optional[Path], bool]:
        """Return (selected_path, is_jackpot) or (None, False) if no memes exist."""
        if not self._regular_files and not self._jackpot_files:
            self.reload()
        if not self._regular_files and not self._jackpot_files:
            return None, False

        if self._jackpot_files and self._rng.random() < self._jackpot_chance:
            candidates = [p for p in self._jackpot_files if p != self._last_played] or self._jackpot_files
            choice = self._rng.choice(candidates)
            self._last_played = choice
            return choice, True

        if not self._bag:
            self._refill_bag()
        if not self._bag:
            return None, False

        choice = self._bag.pop()
        self._last_played = choice
        return choice, False


class MemePlayer:
    """Threaded non-blocking fullscreen player with automatic runtime VLC->OpenCV fallback."""

    def __init__(self, config: PlaybackConfig) -> None:
        self._cfg = config
        self._logger = logging.getLogger("phoneguard.player")
        self._monitor = get_monitor_geometry(config.monitor_index)
        self._selector = MemeSelector(
            memes_dir=Path(config.memes_dir),
            jackpot_dir=Path(config.jackpot_dir),
            jackpot_chance=config.jackpot_chance,
            extensions=config.supported_extensions,
        )

        self._cmd_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._stop_event = threading.Event()
        self._playing_event = threading.Event()
        self._finished_event = threading.Event()
        self._muted = config.muted
        self._volume = config.volume
        self._use_vlc = bool(config.prefer_vlc and _VLC_AVAILABLE)
        self._active_backend = "vlc" if self._use_vlc else "opencv"
        self._thread: Optional[threading.Thread] = None

        if self._selector.count == 0:
            self._logger.warning(
                "No meme videos found in '%s'. Add .mp4/.mkv/.webm/.gif files to enable playback.",
                Path(config.memes_dir).resolve(),
            )
        else:
            self._logger.info("Loaded %d meme file(s) from '%s'.", self._selector.count, config.memes_dir)

        if config.prefer_vlc and not _VLC_AVAILABLE:
            self._logger.warning(
                "python-vlc / libvlc not available; falling back to OpenCV fullscreen playback (no audio)."
            )

    @property
    def active_backend(self) -> str:
        """Return currently active backend ('vlc' or 'opencv')."""
        return self._active_backend

    def start(self) -> None:
        """Start the background player worker thread."""
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._worker_loop, name="MemePlayer", daemon=True)
        self._thread.start()
        self._logger.info(
            "Player started (backend=%s, monitor=%d %dx%d+%d+%d).",
            self._active_backend.upper(),
            self._monitor.index,
            self._monitor.width,
            self._monitor.height,
            self._monitor.x,
            self._monitor.y,
        )

    def play_next(self, loop: bool = True) -> Optional[Path]:
        """Select the next non-repeating meme and trigger async playback."""
        path, is_jackpot = self._selector.next_meme()
        if path is None:
            self._logger.warning("Trigger fired, but no memes exist in '%s'.", self._cfg.memes_dir)
            return None

        self._finished_event.clear()
        self._playing_event.set()
        self._cmd_queue.put(("PLAY", (path, loop)))
        tag = " [JACKPOT!]" if is_jackpot else ""
        self._logger.info("Playing meme%s: %s", tag, path.name)
        return path

    def stop_playback(self) -> None:
        """Stop active playback and hide the fullscreen window."""
        self._playing_event.clear()
        self._cmd_queue.put(("STOP", None))

    def set_muted(self, muted: bool) -> None:
        self._muted = muted
        self._cmd_queue.put(("MUTE", muted))

    def toggle_mute(self) -> bool:
        self.set_muted(not self._muted)
        return self._muted

    def is_playing(self) -> bool:
        return self._playing_event.is_set()

    def consume_finished_flag(self) -> bool:
        """Return True once if a 'play_once' meme naturally reached end-of-stream."""
        if self._finished_event.is_set():
            self._finished_event.clear()
            return True
        return False

    def shutdown(self) -> None:
        """Terminate player thread and destroy player/window resources."""
        self._stop_event.set()
        self._playing_event.clear()
        self._cmd_queue.put(("QUIT", None))
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._logger.info("Meme player shut down.")

    def _worker_loop(self) -> None:
        if self._use_vlc:
            fallback_payload = self._run_vlc_loop()
            if self._stop_event.is_set():
                return
            self._active_backend = "opencv"
            self._use_vlc = False
            self._logger.warning(
                "VLC runtime failed (missing libvlc.dll/plugins or bitness mismatch). "
                "Automatically switched to OpenCV fallback."
            )
            if fallback_payload is not None:
                self._cmd_queue.put(("PLAY", fallback_payload))

        self._active_backend = "opencv"
        self._run_opencv_loop()

    def _init_vlc_backend(self) -> tuple[Any, Any]:
        if vlc is None:
            raise RuntimeError("python-vlc module is not loaded.")
        instance = vlc.Instance("--no-video-title-show", "--quiet")
        if instance is None:
            raise RuntimeError("vlc.Instance() returned None (libvlc plugins may be missing).")
        media_player = instance.media_player_new()
        if media_player is None:
            try:
                instance.release()
            except Exception:
                pass
            raise RuntimeError("vlc.Instance.media_player_new() returned None.")
        return instance, media_player

    def _run_vlc_loop(self) -> Optional[tuple[Path, bool]]:
        """Run VLC loop; returns pending (path, loop) payload if runtime fallback to OpenCV is needed."""
        try:
            instance, media_player = self._init_vlc_backend()
        except Exception as exc:
            self._logger.warning("VLC initialization failed (%s).", exc)
            return None

        tk_root = None
        if _TK_AVAILABLE:
            try:
                tk_root = tk.Tk()
                tk_root.title("PhoneGuard Meme")
                tk_root.configure(bg="black")
                tk_root.overrideredirect(True)
                tk_root.geometry(
                    f"{self._monitor.width}x{self._monitor.height}+{self._monitor.x}+{self._monitor.y}"
                )
                tk_root.attributes("-topmost", True)
                tk_root.withdraw()
                tk_root.update()
                if sys.platform.startswith("win"):
                    media_player.set_hwnd(tk_root.winfo_id())
                elif sys.platform.startswith("linux"):
                    media_player.set_xwindow(tk_root.winfo_id())
                elif sys.platform == "darwin":
                    media_player.set_nsobject(tk_root.winfo_id())
            except Exception as exc:
                self._logger.warning("Tkinter host window failed (%s); using standalone VLC window.", exc)
                tk_root = None
                media_player.set_fullscreen(True)
        else:
            media_player.set_fullscreen(True)

        current_loop = True
        current_path: Optional[Path] = None
        pending_fallback: Optional[tuple[Path, bool]] = None

        try:
            while not self._stop_event.is_set():
                try:
                    while True:
                        cmd, payload = self._cmd_queue.get_nowait()
                        if cmd == "QUIT":
                            self._stop_event.set()
                            break
                        elif cmd == "PLAY":
                            path, loop = payload
                            current_path = path
                            current_loop = loop
                            media = instance.media_new(path.resolve().as_uri())
                            if media is None:
                                raise RuntimeError("vlc.Instance.media_new() returned None.")
                            if loop:
                                media.add_option("input-repeat=65535")
                            media_player.set_media(media)
                            media_player.audio_set_volume(0 if self._muted else self._volume)
                            media_player.audio_set_mute(self._muted)
                            if tk_root is not None:
                                tk_root.geometry(
                                    f"{self._monitor.width}x{self._monitor.height}+{self._monitor.x}+{self._monitor.y}"
                                )
                                tk_root.deiconify()
                                tk_root.lift()
                                tk_root.update()
                            rc = media_player.play()
                            if rc == -1:
                                raise RuntimeError("media_player.play() returned -1.")
                        elif cmd == "STOP":
                            media_player.stop()
                            current_path = None
                            if tk_root is not None:
                                tk_root.withdraw()
                                tk_root.update()
                        elif cmd == "MUTE":
                            muted = bool(payload)
                            media_player.audio_set_mute(muted)
                            media_player.audio_set_volume(0 if muted else self._volume)
                except queue.Empty:
                    pass

                if self._stop_event.is_set():
                    break

                if self._playing_event.is_set() and current_path is not None:
                    vlc_state = media_player.get_state()
                    if vlc_state == vlc.State.Error:
                        raise RuntimeError(f"VLC entered State.Error for '{current_path.name}'.")
                    if vlc_state == vlc.State.Ended:
                        if current_loop:
                            media_player.stop()
                            media_player.play()
                        else:
                            self._playing_event.clear()
                            self._finished_event.set()
                            media_player.stop()
                            current_path = None
                            if tk_root is not None:
                                tk_root.withdraw()

                if tk_root is not None:
                    try:
                        tk_root.update()
                    except Exception:
                        pass

                time.sleep(0.02)
        except Exception as exc:
            self._logger.warning("VLC runtime error (%s); handing over to OpenCV fallback.", exc)
            if current_path is not None and self._playing_event.is_set():
                pending_fallback = (current_path, current_loop)
        finally:
            try:
                media_player.stop()
                media_player.release()
                instance.release()
            except Exception:
                pass
            if tk_root is not None:
                try:
                    tk_root.destroy()
                except Exception:
                    pass

        return pending_fallback

    def _run_opencv_loop(self) -> None:
        win_name = "PhoneGuard Meme Player"
        window_open = False
        cap: Optional[cv2.VideoCapture] = None
        gif_frames: list[tuple[np.ndarray, float]] = []
        gif_idx = 0
        next_frame_at = 0.0
        current_loop = True
        frame_delay = 1.0 / 30.0

        def close_media() -> None:
            nonlocal cap, gif_frames, gif_idx, window_open
            if cap is not None:
                cap.release()
                cap = None
            gif_frames = []
            gif_idx = 0
            if window_open:
                try:
                    cv2.destroyWindow(win_name)
                except Exception:
                    pass
                window_open = False

        def open_window() -> None:
            nonlocal window_open
            if not window_open:
                cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
                cv2.moveWindow(win_name, self._monitor.x, self._monitor.y)
                cv2.resizeWindow(win_name, self._monitor.width, self._monitor.height)
                cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                window_open = True

        while not self._stop_event.is_set():
            try:
                while True:
                    cmd, payload = self._cmd_queue.get_nowait()
                    if cmd == "QUIT":
                        self._stop_event.set()
                        break
                    elif cmd == "STOP":
                        close_media()
                    elif cmd == "PLAY":
                        close_media()
                        path, loop = payload
                        current_loop = loop
                        if path.suffix.lower() == ".gif":
                            with Image.open(path) as im:
                                for pil_frame in ImageSequence.Iterator(im):
                                    rgb = np.array(pil_frame.convert("RGB"))
                                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                                    dur_ms = float(pil_frame.info.get("duration", 80))
                                    gif_frames.append((bgr, max(0.02, dur_ms / 1000.0)))
                            open_window()
                            next_frame_at = time.monotonic()
                        else:
                            cap = cv2.VideoCapture(str(path))
                            if cap.isOpened():
                                fps = cap.get(cv2.CAP_PROP_FPS)
                                frame_delay = 1.0 / fps if fps and 1.0 <= fps <= 120.0 else (1.0 / 30.0)
                                open_window()
                                next_frame_at = time.monotonic()
                            else:
                                self._logger.error("OpenCV fallback failed to open: %s", path)
                                self._playing_event.clear()
                                self._finished_event.set()
            except queue.Empty:
                pass

            if self._stop_event.is_set():
                break

            now = time.monotonic()
            if self._playing_event.is_set() and now >= next_frame_at:
                if gif_frames:
                    frame, dur = gif_frames[gif_idx]
                    cv2.imshow(win_name, frame)
                    cv2.waitKey(1)
                    gif_idx += 1
                    next_frame_at = now + dur
                    if gif_idx >= len(gif_frames):
                        if current_loop:
                            gif_idx = 0
                        else:
                            self._playing_event.clear()
                            self._finished_event.set()
                            close_media()
                elif cap is not None:
                    ok, frame = cap.read()
                    if not ok:
                        if current_loop:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ok, frame = cap.read()
                        else:
                            self._playing_event.clear()
                            self._finished_event.set()
                            close_media()
                            ok = False
                    if ok and frame is not None:
                        cv2.imshow(win_name, frame)
                        cv2.waitKey(1)
                        next_frame_at = now + frame_delay
            else:
                if window_open:
                    cv2.waitKey(1)
                time.sleep(0.01)

        close_media()
`;

const MAIN_PY = `"""CLI entrypoint and real-time orchestration loop for PhoneGuard Memes."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import signal
import sys
import time
from typing import Optional

import cv2
import numpy as np

from phoneguard.camera import CameraError, CameraStream
from phoneguard.config import AppConfig, ConfigError, load_config, validate_config
from phoneguard.detector import DetectionResult, ModelLoadError, PhoneDetector
from phoneguard.player import MemePlayer
from phoneguard.state_machine import GuardState, PhoneGuardStateMachine, StepResult, TransitionAction
from phoneguard.utils import FPSCounter, configure_logging, parse_source


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="phoneguard",
        description="PhoneGuard Memes - Detect phone pickups and blast fullscreen memes.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML configuration file (default: config.yaml).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Override video source (e.g., 0, 1, http://192.168.1.5:8080/video, rtsp://..., video.mp4).",
    )
    parser.add_argument(
        "--monitor",
        type=int,
        default=None,
        help="Override target playback monitor index (0 = primary, 1 = secondary).",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Run headlessly without the OpenCV debug preview window.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Override logging verbosity.",
    )
    return parser.parse_args(argv)


def _apply_cli_overrides(cfg: AppConfig, args: argparse.Namespace) -> AppConfig:
    camera = cfg.camera
    playback = cfg.playback
    ui = cfg.ui
    log_cfg = cfg.logging

    if args.source is not None:
        camera = replace(camera, source=parse_source(args.source))
    if args.monitor is not None:
        playback = replace(playback, monitor_index=args.monitor)
    if args.no_gui:
        ui = replace(ui, show_gui=False)
    if args.log_level is not None:
        log_cfg = replace(log_cfg, level=args.log_level)

    return validate_config(
        replace(cfg, camera=camera, playback=playback, ui=ui, logging=log_cfg)
    )


def draw_debug_overlay(
    frame: np.ndarray,
    det: DetectionResult,
    step: StepResult,
    fps: float,
    muted: bool,
    show_overlay: bool,
    active_meme_name: Optional[str],
) -> np.ndarray:
    """Render bounding boxes, state banner, FPS, and hotkey hints onto a copy of the frame."""
    canvas = frame.copy()
    if not show_overlay:
        return canvas

    if det.roi_px is not None:
        cv2.rectangle(
            canvas,
            (det.roi_px.x1, det.roi_px.y1),
            (det.roi_px.x2, det.roi_px.y2),
            (255, 200, 0),
            2,
        )
        cv2.putText(
            canvas,
            "ROI",
            (det.roi_px.x1 + 6, max(20, det.roi_px.y1 + 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 200, 0),
            2,
        )

    for person in det.persons:
        cv2.rectangle(canvas, (person.x1, person.y1), (person.x2, person.y2), (200, 140, 40), 2)

    for hx, hy in det.hand_points:
        cv2.circle(canvas, (hx, hy), 3, (255, 255, 0), -1)

    for phone in det.phones:
        color = (0, 220, 0) if phone.near_hand_or_person else (0, 165, 255)
        cv2.rectangle(canvas, (phone.bbox.x1, phone.bbox.y1), (phone.bbox.x2, phone.bbox.y2), color, 2)
        tag = f"PHONE {phone.confidence:.2f}" + (" [HELD]" if phone.near_hand_or_person else "")
        cv2.putText(
            canvas,
            tag,
            (phone.bbox.x1, max(22, phone.bbox.y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

    state_colors = {
        GuardState.IDLE: (180, 180, 180),
        GuardState.DETECTING: (0, 200, 255),
        GuardState.PLAYING: (0, 0, 255),
        GuardState.COOLDOWN: (255, 160, 0),
    }
    banner_color = (120, 120, 120) if step.paused else state_colors[step.state]
    state_label = "PAUSED" if step.paused else step.state.value

    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 68), (20, 20, 20), -1)
    hits, total = step.confirm_progress
    status_text = f"STATE: {state_label} | FPS: {fps:.1f} | Reason: {det.reason}"
    if step.state == GuardState.DETECTING:
        status_text += f" | Confirm: {hits}/{total}"
    elif step.state == GuardState.PLAYING and step.absence_remaining_sec > 0:
        status_text += f" | Stopping in: {step.absence_remaining_sec:.1f}s"
    elif step.state == GuardState.COOLDOWN:
        status_text += f" | Cooldown: {step.cooldown_remaining_sec:.1f}s"

    cv2.putText(canvas, status_text, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, banner_color, 2)

    controls_text = (
        f"[Q] Quit  [P] Pause  [M] Mute ({'ON' if muted else 'OFF'})  [N] Next Meme  [D] Overlay"
    )
    if active_meme_name and step.state == GuardState.PLAYING:
        safe_name = active_meme_name.encode("ascii", errors="replace").decode("ascii")
        controls_text = f"Meme: {safe_name[:32]} | " + controls_text

    cv2.putText(canvas, controls_text, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    return canvas


def run(argv: Optional[list[str]] = None) -> int:
    """Bootstrap components and execute the main detection/playback loop."""
    args = parse_args(argv)
    config_file = Path(args.config) if args.config else None

    try:
        base_cfg = load_config(config_file if (config_file and config_file.exists()) else None)
        if config_file and not config_file.exists() and args.config != "config.yaml":
            raise ConfigError(f"Config file not found: {config_file}")
        cfg = _apply_cli_overrides(base_cfg, args)
    except ConfigError as exc:
        print(f"[ERROR] Configuration error: {exc}", file=sys.stderr)
        return 2

    logger = configure_logging(
        log_dir=Path(cfg.logging.log_dir),
        level=cfg.logging.level,
        max_bytes=cfg.logging.max_bytes,
        backup_count=cfg.logging.backup_count,
    )
    logger.info("Starting PhoneGuard Memes (source=%s, gui=%s)", cfg.camera.source, cfg.ui.show_gui)

    stop_requested = False

    def _handle_signal(signum: int, _frame: object) -> None:
        nonlocal stop_requested
        logger.info("Shutdown signal received (%s).", signum)
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    camera = CameraStream(
        source=cfg.camera.source,
        width=cfg.camera.width,
        height=cfg.camera.height,
        reconnect_delay_sec=cfg.camera.reconnect_delay_sec,
        max_reconnect_delay_sec=cfg.camera.max_reconnect_delay_sec,
        read_timeout_sec=cfg.camera.read_timeout_sec,
    )

    detector: Optional[PhoneDetector] = None
    player: Optional[MemePlayer] = None

    try:
        detector = PhoneDetector(cfg.detection)
        player = MemePlayer(cfg.playback)
        camera.start()
        player.start()
    except (CameraError, ModelLoadError) as exc:
        logger.error("%s", exc)
        camera.stop()
        if detector is not None:
            detector.close()
        if player is not None:
            player.shutdown()
        return 1

    fsm = PhoneGuardStateMachine(
        confirm_frames=cfg.detection.confirm_frames,
        absence_timeout_sec=cfg.detection.absence_timeout_sec,
        cooldown_sec=cfg.playback.cooldown_sec,
        playback_mode=cfg.playback.mode,
    )

    fps_counter = FPSCounter()
    frame_index = 0
    show_overlay = cfg.ui.show_debug_overlay
    muted = cfg.playback.muted
    active_meme_name: Optional[str] = None
    last_state = fsm.state

    if cfg.ui.show_gui:
        cv2.namedWindow(cfg.ui.window_name, cv2.WINDOW_NORMAL)

    try:
        while not stop_requested:
            packet = camera.read_latest()
            if packet is None:
                if cfg.ui.show_gui:
                    key = cv2.waitKey(10) & 0xFF
                    if key in (ord("q"), ord("Q")):
                        break
                    if cv2.getWindowProperty(cfg.ui.window_name, cv2.WND_PROP_VISIBLE) < 1:
                        break
                else:
                    time.sleep(0.01)
                continue

            frame_index += 1
            fps = fps_counter.tick(packet.timestamp)

            if fsm.paused:
                det_result = DetectionResult(
                    phone_detected=False,
                    phone_picked_up=False,
                    max_confidence=0.0,
                    reason="paused",
                    is_fresh=True,
                )
            else:
                det_result = detector.analyze(packet.frame, frame_index)

            playback_finished = player.consume_finished_flag()
            step = fsm.update(
                phone_picked_up=det_result.phone_picked_up,
                playback_finished=playback_finished,
                is_fresh=det_result.is_fresh,
            )

            if step.state != last_state:
                logger.info("State transition: %s -> %s (%s)", last_state.value, step.state.value, det_result.reason)
                last_state = step.state

            if step.action == TransitionAction.START_PLAYBACK:
                played = player.play_next(loop=(cfg.playback.mode == "until_gone"))
                active_meme_name = played.name if played else None
            elif step.action == TransitionAction.STOP_PLAYBACK:
                player.stop_playback()
                active_meme_name = None

            if cfg.ui.show_gui:
                rendered = draw_debug_overlay(
                    frame=packet.frame,
                    det=det_result,
                    step=step,
                    fps=fps,
                    muted=muted,
                    show_overlay=show_overlay,
                    active_meme_name=active_meme_name,
                )
                cv2.imshow(cfg.ui.window_name, rendered)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    logger.info("Quit requested via hotkey.")
                    break
                elif key in (ord("p"), ord("P")):
                    paused_now = fsm.toggle_pause()
                    if paused_now:
                        player.stop_playback()
                        active_meme_name = None
                    logger.info("Detection %s.", "PAUSED" if paused_now else "RESUMED")
                elif key in (ord("m"), ord("M")):
                    muted = player.toggle_mute()
                    logger.info("Audio %s.", "MUTED" if muted else "UNMUTED")
                elif key in (ord("n"), ord("N")):
                    if fsm.state == GuardState.PLAYING:
                        played = player.play_next(loop=(cfg.playback.mode == "until_gone"))
                        active_meme_name = played.name if played else None
                        logger.info("Skipped to next meme via hotkey.")
                elif key in (ord("d"), ord("D")):
                    show_overlay = not show_overlay
                    logger.info("Debug overlay %s.", "ON" if show_overlay else "OFF")

                if cv2.getWindowProperty(cfg.ui.window_name, cv2.WND_PROP_VISIBLE) < 1:
                    logger.info("Debug window closed by user.")
                    break
    finally:
        logger.info("Cleaning up resources...")
        camera.stop()
        player.shutdown()
        detector.close()
        if cfg.ui.show_gui:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        logger.info("PhoneGuard Memes exited cleanly.")

    return 0


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()
`;

const TEST_STATE_MACHINE_PY = `"""Unit tests for PhoneGuardStateMachine transitions, fresh-frame gating, pause, and cooldown."""

from phoneguard.state_machine import GuardState, PhoneGuardStateMachine, TransitionAction


class FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_full_lifecycle_until_gone() -> None:
    clock = FakeClock()
    fsm = PhoneGuardStateMachine(
        confirm_frames=3,
        absence_timeout_sec: 2.0,
        cooldown_sec: 5.0,
        playback_mode="until_gone",
        time_fn=clock,
    )

    assert fsm.state == GuardState.IDLE
    assert fsm.update(True).state == GuardState.DETECTING
    assert fsm.update(True).state == GuardState.DETECTING

    r3 = fsm.update(True)
    assert r3.state == GuardState.PLAYING
    assert r3.action == TransitionAction.START_PLAYBACK

    fsm.update(False)
    clock.advance(1.5)
    assert fsm.update(False).state == GuardState.PLAYING

    clock.advance(0.6)
    r6 = fsm.update(False)
    assert r6.state == GuardState.COOLDOWN
    assert r6.action == TransitionAction.STOP_PLAYBACK

    clock.advance(3.0)
    assert fsm.update(True).state == GuardState.COOLDOWN

    clock.advance(2.1)
    assert fsm.update(False).state == GuardState.IDLE


def test_play_once_mode_stops_on_playback_finished() -> None:
    clock = FakeClock()
    fsm = PhoneGuardStateMachine(
        confirm_frames=2,
        absence_timeout_sec: 3.0,
        cooldown_sec: 4.0,
        playback_mode="play_once",
        time_fn=clock,
    )

    fsm.update(True)
    res = fsm.update(True)
    assert res.state == GuardState.PLAYING
    assert res.action == TransitionAction.START_PLAYBACK

    res_end = fsm.update(phone_picked_up=True, playback_finished=True)
    assert res_end.state == GuardState.COOLDOWN
    assert res_end.action == TransitionAction.STOP_PLAYBACK


def test_skipped_frames_do_not_inflate_confirm_frames() -> None:
    clock = FakeClock()
    fsm = PhoneGuardStateMachine(confirm_frames=3, time_fn=clock)

    assert fsm.update(True, is_fresh=True).confirm_progress == (1, 3)
    assert fsm.update(True, is_fresh=False).confirm_progress == (1, 3)
    assert fsm.update(True, is_fresh=False).confirm_progress == (1, 3)
    assert fsm.state == GuardState.DETECTING

    assert fsm.update(True, is_fresh=True).confirm_progress == (2, 3)
    assert fsm.update(False, is_fresh=False).state == GuardState.DETECTING

    final = fsm.update(True, is_fresh=True)
    assert final.state == GuardState.PLAYING
    assert final.action == TransitionAction.START_PLAYBACK
`;

const TEST_ANTI_FLICKER_PY = `"""Unit tests for anti-flicker confirmation, absence timer resets, and playlist non-repeat."""

from pathlib import Path
import random

from phoneguard.player import MemeSelector
from phoneguard.state_machine import GuardState, PhoneGuardStateMachine, TransitionAction


class FakeClock:
    def __init__(self, initial: float = 0.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_flickering_detection_does_not_trigger_playback() -> None:
    clock = FakeClock()
    fsm = PhoneGuardStateMachine(confirm_frames=8, absence_timeout_sec=3.0, time_fn=clock)

    for _ in range(7):
        res = fsm.update(True)
        assert res.state == GuardState.DETECTING
        assert res.action == TransitionAction.NONE

    miss = fsm.update(False)
    assert miss.state == GuardState.IDLE
    assert miss.confirm_progress == (0, 8)

    for i in range(1, 8):
        res = fsm.update(True)
        assert res.state == GuardState.DETECTING
        assert res.confirm_progress == (i, 8)

    trigger = fsm.update(True)
    assert trigger.state == GuardState.PLAYING
    assert trigger.action == TransitionAction.START_PLAYBACK


def test_brief_phone_reappearance_resets_absence_timer() -> None:
    clock = FakeClock()
    fsm = PhoneGuardStateMachine(confirm_frames=1, absence_timeout_sec=3.0, time_fn=clock)

    fsm.update(True)
    assert fsm.state == GuardState.PLAYING

    fsm.update(False)
    clock.advance(2.5)
    assert fsm.update(False).state == GuardState.PLAYING

    re_seen = fsm.update(True)
    assert re_seen.absence_remaining_sec == 0.0

    fsm.update(False)
    clock.advance(2.5)
    assert fsm.update(False).state == GuardState.PLAYING


def test_meme_selector_cycles_all_and_handles_arabic_filenames(tmp_path: Path) -> None:
    memes_dir = tmp_path / "memes"
    jackpot_dir = memes_dir / "jackpot"
    jackpot_dir.mkdir(parents=True)

    names = ["ميم_عربي.mp4", "laugh.mkv", "bonk.webm", "cat.gif"]
    for name in names:
        (memes_dir / name).write_bytes(b"fake")

    selector = MemeSelector(
        memes_dir=memes_dir,
        jackpot_dir=jackpot_dir,
        jackpot_chance=0.0,
        rng=random.Random(42),
    )

    seen_cycle_1 = []
    for _ in range(len(names)):
        path, is_jackpot = selector.next_meme()
        assert path is not None
        assert not is_jackpot
        seen_cycle_1.append(path.name)

    assert set(seen_cycle_1) == set(names)
    next_path, _ = selector.next_meme()
    assert next_path is not None
    assert next_path.name != seen_cycle_1[-1]


def test_meme_selector_empty_folder_and_jackpot(tmp_path: Path) -> None:
    empty_memes = tmp_path / "empty_memes"
    empty_jackpot = empty_memes / "jackpot"
    empty_memes.mkdir()
    empty_jackpot.mkdir()

    selector = MemeSelector(empty_memes, empty_jackpot, jackpot_chance=1.0)
    assert selector.next_meme() == (None, False)

    (empty_jackpot / "jackpot.mp4").write_bytes(b"fake")
    selector.reload()
    picked, is_jp = selector.next_meme()
    assert picked is not None and picked.name == "jackpot.mp4"
    assert is_jp is True
`;

const TEST_CAMERA_PY = `"""Unit tests for CameraStream watchdog timeout, hung read recovery, and reconnection."""

import threading
import time
import numpy as np
import pytest

from phoneguard.camera import CameraError, CameraStream


class FakeCapture:
    def __init__(self, hang_after: int | None = None) -> None:
        self.opened = True
        self.released = False
        self.hang_after = hang_after
        self.calls = 0
        self._unblock = threading.Event()

    def isOpened(self) -> bool:
        return self.opened and not self.released

    def set(self, _prop: int, _val: float) -> bool:
        return True

    def read(self):
        self.calls += 1
        if self.hang_after is not None and self.calls > self.hang_after:
            # Simulate hung FFmpeg/RTSP socket until release() unblocks it.
            self._unblock.wait(timeout=2.0)
            return False, None
        frame = np.full((32, 32, 3), self.calls % 255, dtype=np.uint8)
        time.sleep(0.01)
        return True, frame

    def release(self) -> None:
        self.released = True
        self._unblock.set()


def test_camera_raises_clear_error_when_source_unavailable() -> None:
    cam = CameraStream(source=99, capture_factory=lambda _src: None)
    with pytest.raises(CameraError):
        cam.start()


def test_camera_watchdog_recovers_from_blocking_read_and_reconnects() -> None:
    created: list[FakeCapture] = []

    def factory(_src):
        if len(created) == 0:
            cap = FakeCapture(hang_after=2)
        else:
            cap = FakeCapture(hang_after=None)
        created.append(cap)
        return cap

    cam = CameraStream(
        source="rtsp://fake-stream",
        reconnect_delay_sec=0.05,
        max_reconnect_delay_sec=0.2,
        read_timeout_sec=0.15,
        capture_factory=factory,
    )
    cam.start()
    try:
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline and len(created) < 2:
            time.sleep(0.03)
        assert len(created) >= 2
        assert created[0].released is True

        # Confirm fresh frames arrive after recovery.
        packet = None
        deadline2 = time.monotonic() + 1.0
        while time.monotonic() < deadline2:
            packet = cam.read_latest()
            if packet is not None and len(created) >= 2:
                break
            time.sleep(0.02)
        assert packet is not None
    finally:
        cam.stop()
`;

const TEST_DETECTOR_PY = `"""Unit tests for PhoneDetector: desk rejection, MediaPipe hand grip, ROI, and fresh gating."""

from types import SimpleNamespace
import numpy as np

from phoneguard.config import DetectionConfig
from phoneguard.detector import PhoneDetector


class FakeBoxes:
    def __init__(self, items: list[tuple[list[float], int, float]]) -> None:
        self._items = items
        self.xyxy = _FakeTensor(np.array([i[0] for i in items], dtype=np.float32))
        self.cls = _FakeTensor(np.array([i[1] for i in items], dtype=np.float32))
        self.conf = _FakeTensor(np.array([i[2] for i in items], dtype=np.float32))

    def __len__(self) -> int:
        return len(self._items)


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def cpu(self) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class FakeYolo:
    def __init__(self, items: list[tuple[list[float], int, float]]) -> None:
        self.items = items
        self.last_source_shape: tuple[int, ...] | None = None

    def predict(self, source, **_kwargs):
        self.last_source_shape = source.shape
        return [SimpleNamespace(boxes=FakeBoxes(self.items))]


class FakeHands:
    def __init__(self, points_norm: list[tuple[float, float]]) -> None:
        self.points_norm = points_norm

    def process(self, _rgb):
        if not self.points_norm:
            return SimpleNamespace(multi_hand_landmarks=None)
        lms = [SimpleNamespace(x=x, y=y) for x, y in self.points_norm]
        return SimpleNamespace(multi_hand_landmarks=[SimpleNamespace(landmark=lms)])

    def close(self) -> None:
        pass


def test_desk_phone_near_lower_torso_is_rejected_without_hands() -> None:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    # Person box (200..400, 60..340): top 45% face/chest zone ends at y=186.
    # Stationary phone sitting at y=250..310 near waist/desk must NOT trigger.
    yolo = FakeYolo([
        ([200, 60, 400, 340], 0, 0.92),
        ([280, 250, 320, 310], 67, 0.85),
    ])
    cfg = DetectionConfig(
        strategy="hybrid",
        use_mediapipe_hands=False,
        desk_rejection=True,
        stationary_frames=2,
        sustained_frames=1,
    )
    det = PhoneDetector(cfg, yolo_loader=lambda _: yolo)
    r1 = det.analyze(frame, 1)
    r2 = det.analyze(frame, 2)
    assert r2.phone_detected is True
    assert r2.phone_picked_up is False
    assert "desk" in r2.reason


def test_mediapipe_hand_landmarks_confirm_pickup() -> None:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    yolo = FakeYolo([
        ([200, 60, 400, 340], 0, 0.92),
        ([280, 240, 320, 300], 67, 0.78),
    ])
    # 3 normalized hand landmarks directly over the phone center (300/640=0.47, 270/360=0.75)
    hands = FakeHands([(0.47, 0.75), (0.48, 0.76), (0.46, 0.74)])
    cfg = DetectionConfig(strategy="proximity", use_mediapipe_hands=True, min_hand_landmarks=2)
    det = PhoneDetector(cfg, yolo_loader=lambda _: yolo, hands_loader=lambda: hands)
    res = det.analyze(frame, 1)
    assert res.phone_picked_up is True
    assert res.reason == "hand/face proximity"


def test_roi_and_process_every_n_frames_fresh_flag() -> None:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    yolo = FakeYolo([([10, 10, 40, 60], 67, 0.9)])
    cfg = DetectionConfig(
        roi=(0.25, 0.25, 0.75, 0.75),
        process_every_n_frames=3,
        use_mediapipe_hands=False,
    )
    det = PhoneDetector(cfg, yolo_loader=lambda _: yolo)

    skipped = det.analyze(frame, 1)
    assert skipped.is_fresh is False

    fresh = det.analyze(frame, 3)
    assert fresh.is_fresh is True
    assert yolo.last_source_shape == (180, 320, 3)
    assert fresh.phones[0].bbox.x1 == 170  # 160 ROI offset + 10
`;

const TEST_PLAYER_AND_CONFIG_PY = `"""Unit tests for config validation, multi-monitor geometry, and VLC->OpenCV fallback."""

from pathlib import Path
import time
import pytest

from phoneguard.config import (
    AppConfig,
    ConfigError,
    DetectionConfig,
    PlaybackConfig,
    load_config,
    validate_config,
)
import phoneguard.player as player_mod
from phoneguard.player import MemePlayer, get_monitor_geometry


def test_config_validation_rejects_invalid_values() -> None:
    with pytest.raises(ConfigError):
        validate_config(AppConfig(detection=DetectionConfig(confidence_threshold=1.5)))
    with pytest.raises(ConfigError):
        validate_config(AppConfig(detection=DetectionConfig(strategy="magic")))
    with pytest.raises(ConfigError):
        validate_config(AppConfig(playback=PlaybackConfig(mode="forever")))
    with pytest.raises(ConfigError):
        validate_config(AppConfig(playback=PlaybackConfig(volume=150)))


def test_load_config_parses_roi_and_rejects_bad_roi(tmp_path: Path) -> None:
    good = tmp_path / "good.yaml"
    good.write_text("detection:\\n  roi: [0.1, 0.2, 0.9, 0.8]\\n", encoding="utf-8")
    cfg = load_config(good)
    assert cfg.detection.roi == (0.1, 0.2, 0.9, 0.8)

    bad = tmp_path / "bad.yaml"
    bad.write_text("detection:\\n  roi: [0.8, 0.2, 0.4, 0.9]\\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)


def test_monitor_geometry_clamps_index(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeMon:
        def __init__(self, x: int, y: int, width: int, height: int) -> None:
            self.x, self.y, self.width, self.height = x, y, width, height

    import screeninfo

    monkeypatch.setattr(
        screeninfo,
        "get_monitors",
        lambda: [FakeMon(0, 0, 1920, 1080), FakeMon(1920, 0, 2560, 1440)],
    )
    mon1 = get_monitor_geometry(1)
    assert (mon1.x, mon1.width, mon1.height) == (1920, 2560, 1440)
    clamped = get_monitor_geometry(99)
    assert clamped.index == 1


def test_player_falls_back_to_opencv_when_vlc_instance_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    memes_dir = tmp_path / "memes"
    memes_dir.mkdir()
    (memes_dir / "clip.mp4").write_bytes(b"not-a-real-video")

    class BrokenVlc:
        class State:
            Error = 6
            Ended = 5

        @staticmethod
        def Instance(*_args, **_kwargs):
            return None

    monkeypatch.setattr(player_mod, "_VLC_AVAILABLE", True)
    monkeypatch.setattr(player_mod, "vlc", BrokenVlc)

    player = MemePlayer(
        PlaybackConfig(
            memes_dir=str(memes_dir),
            jackpot_dir=str(memes_dir / "jackpot"),
            prefer_vlc=True,
        )
    )
    player.start()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and player.active_backend != "opencv":
            time.sleep(0.02)
        assert player.active_backend == "opencv"
    finally:
        player.shutdown()
`;

const README_MD = `# PhoneGuard Memes

Real-time Windows desktop computer-vision app that detects when a person picks up a mobile phone and plays a random fullscreen meme video on your chosen monitor.

## Key Engineering Features
- **True Pickup vs. Desk-Phone Rejection**: Combines MediaPipe hand-landmark grip checks, a tight top-45% face/chest zone, and motion tracking to reject stationary phones sitting on a desk.
- **Watchdog Camera Stream**: Supervises OpenCV reads in a dedicated thread so hung RTSP/HTTP \`cap.read()\` sockets are reset and reconnected automatically.
- **Accurate Anti-Flicker**: Gated strictly on fresh YOLO inferences (\`is_fresh\`), so \`process_every_n_frames\` boosts FPS without artificially inflating confirmation frames.
- **Automatic VLC -> OpenCV Fallback**: Detects runtime \`libvlc\` failures (missing DLLs/plugins or 32/64-bit mismatch) and seamlessly switches to OpenCV fullscreen playback.

## Quick Setup (Windows 10/11)

1. Install 64-bit Python 3.10+ (check **Add python.exe to PATH**) and 64-bit VLC Media Player.
2. Create a virtual environment and install dependencies:
   \`\`\`powershell
   python -m venv .venv
   .\\.venv\\Scripts\\Activate.ps1
   pip install -r requirements.txt
   \`\`\`
3. Place \`.mp4\`, \`.mkv\`, \`.webm\`, or \`.gif\` videos in \`memes/\` (Arabic filenames supported).
4. Run the full test suite and start the app:
   \`\`\`powershell
   pytest -v
   python -m phoneguard.main
   \`\`\`

## Phone Camera URLs
- **IP Webcam (Android)**: \`python -m phoneguard.main --source http://192.168.1.5:8080/video\`
- **DroidCam**: \`python -m phoneguard.main --source http://192.168.1.5:4747/video\`
`;

export function buildPythonProjectFiles(settings: AppSettings): ProjectFileEntry[] {
  return [
    { path: 'config.yaml', language: 'yaml', content: buildConfigYaml(settings) },
    { path: 'requirements.txt', language: 'text', content: REQUIREMENTS_TXT },
    { path: 'README.md', language: 'markdown', content: README_MD },
    { path: '.vscode/launch.json', language: 'json', content: VSCODE_LAUNCH_JSON },
    { path: 'memes/README.txt', language: 'text', content: MEMES_README_TXT },
    { path: 'phoneguard/__init__.py', language: 'python', content: INIT_PY },
    { path: 'phoneguard/main.py', language: 'python', content: MAIN_PY },
    { path: 'phoneguard/config.py', language: 'python', content: CONFIG_PY },
    { path: 'phoneguard/camera.py', language: 'python', content: CAMERA_PY },
    { path: 'phoneguard/detector.py', language: 'python', content: DETECTOR_PY },
    { path: 'phoneguard/state_machine.py', language: 'python', content: STATE_MACHINE_PY },
    { path: 'phoneguard/player.py', language: 'python', content: PLAYER_PY },
    { path: 'phoneguard/utils.py', language: 'python', content: UTILS_PY },
    { path: 'tests/__init__.py', language: 'python', content: '' },
    { path: 'tests/test_state_machine.py', language: 'python', content: TEST_STATE_MACHINE_PY },
    { path: 'tests/test_anti_flicker.py', language: 'python', content: TEST_ANTI_FLICKER_PY },
    { path: 'tests/test_camera.py', language: 'python', content: TEST_CAMERA_PY },
    { path: 'tests/test_detector.py', language: 'python', content: TEST_DETECTOR_PY },
    { path: 'tests/test_player_and_config.py', language: 'python', content: TEST_PLAYER_AND_CONFIG_PY },
  ];
}

export async function downloadPythonProjectZip(settings: AppSettings): Promise<void> {
  const zip = new JSZip();
  const root = zip.folder('phoneguard');
  if (!root) {
    throw new Error('Failed to create zip archive');
  }

  const files = buildPythonProjectFiles(settings);
  for (const file of files) {
    root.file(file.path, file.content);
  }
  root.file('memes/.gitkeep', '');
  root.file('memes/jackpot/.gitkeep', '');

  const blob = await zip.generateAsync({ type: 'blob' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = 'phoneguard-memes-windows.zip';
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 5000);
}
