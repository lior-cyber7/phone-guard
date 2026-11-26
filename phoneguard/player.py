"""Fullscreen meme video playback (VLC + OpenCV fallback, 9:16 fit) and PlaybackController."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Optional

from phoneguard.config import AppConfig, PlaybackConfig
from phoneguard.database import MemeHistoryRepository
from phoneguard.event_bus import Event, EventBus
from phoneguard.gestures import GestureType
from phoneguard.meme_engine import EmptyMemeLibraryError, MemeEngine, MemeItem, MemeSelection, RarityTier
from phoneguard.state_machine import DetectionStateMachine, DetectorState


class PlaybackStatus(str, Enum):
    IDLE = "IDLE"
    LOADING = "LOADING"
    PLAYING = "PLAYING"
    PAUSED = "PAUSED"
    STOPPED = "STOPPED"
    ERROR = "ERROR"


class VideoFitMode(str, Enum):
    BLUR_PAD = "blur_pad"
    CONTAIN = "contain"
    COVER = "cover"


@dataclass(frozen=True)
class MonitorInfo:
    index: int
    x: int
    y: int
    width: int
    height: int
    is_primary: bool = True


@dataclass(frozen=True)
class FitGeometry:
    scale_w: int
    scale_h: int
    offset_x: int
    offset_y: int
    crop_x: int
    crop_y: int
    crop_w: int
    crop_h: int
    is_vertical: bool


@dataclass(frozen=True)
class PlayerCapabilities:
    backend_name: str
    audio: bool
    fullscreen: bool
    monitor_selection: bool
    volume_control: bool
    pause_resume: bool
    limitations: tuple[str, ...] = ()


def enumerate_monitors() -> list[MonitorInfo]:
    """Return available display monitors (Windows EnumDisplayMonitors with safe fallback)."""
    if sys.platform.startswith("win"):
        try:
            import ctypes
            from ctypes import wintypes

            monitors: list[MonitorInfo] = []

            class RECT(ctypes.Structure):
                _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

            MonitorEnumProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(RECT), wintypes.LPARAM)

            def _cb(_hmon, _hdc, rect_ptr, _lp):
                r = rect_ptr.contents
                monitors.append(MonitorInfo(len(monitors), int(r.left), int(r.top), max(1, int(r.right - r.left)), max(1, int(r.bottom - r.top)), r.left == 0 and r.top == 0))
                return True

            ctypes.windll.user32.EnumDisplayMonitors(0, 0, MonitorEnumProc(_cb), 0)
            if monitors:
                return monitors
        except Exception:
            pass
    return [MonitorInfo(index=0, x=0, y=0, width=1920, height=1080, is_primary=True)]


def resolve_monitor(monitor_index: int, monitors: Optional[list[MonitorInfo]] = None) -> MonitorInfo:
    available = monitors if monitors is not None else enumerate_monitors()
    if not available:
        return MonitorInfo(index=0, x=0, y=0, width=1920, height=1080, is_primary=True)
    return available[monitor_index] if 0 <= monitor_index < len(available) else available[0]


def is_vertical_video(width: int, height: int) -> bool:
    return height > width


def compute_fit_geometry(src_w: int, src_h: int, dst_w: int, dst_h: int, fit_mode: str = "blur_pad") -> FitGeometry:
    """Compute non-stretched rendering coordinates for ``src_w x src_h`` into ``dst_w x dst_h``."""
    sw, sh = max(1, int(src_w)), max(1, int(src_h))
    dw, dh = max(1, int(dst_w)), max(1, int(dst_h))
    vertical = is_vertical_video(sw, sh)

    if fit_mode == VideoFitMode.COVER.value:
        scale = max(dw / sw, dh / sh)
        scaled_w, scaled_h = max(dw, int(round(sw * scale))), max(dh, int(round(sh * scale)))
        return FitGeometry(scaled_w, scaled_h, 0, 0, max(0, (scaled_w - dw) // 2), max(0, (scaled_h - dh) // 2), dw, dh, vertical)

    scale = min(dw / sw, dh / sh)
    scaled_w, scaled_h = max(1, min(dw, int(round(sw * scale)))), max(1, min(dh, int(round(sh * scale))))
    return FitGeometry(scaled_w, scaled_h, max(0, (dw - scaled_w) // 2), max(0, (dh - scaled_h) // 2), 0, 0, scaled_w, scaled_h, vertical)


def render_fitted_frame(
    frame: Any,
    dst_w: int,
    dst_h: int,
    fit_mode: str,
    cv2_module: Any,
    numpy_module: Any = None,
    banner_text: Optional[str] = None,
    is_legendary: bool = False,
) -> Any:
    """Render ``frame`` at ``dst_w x dst_h`` without stretching, with optional blurred background."""
    if numpy_module is None:
        import numpy as numpy_module  # type: ignore

    src_h, src_w = frame.shape[:2]
    geom = compute_fit_geometry(src_w, src_h, dst_w, dst_h, fit_mode=fit_mode)

    if fit_mode == VideoFitMode.COVER.value:
        resized = cv2_module.resize(frame, (geom.scale_w, geom.scale_h), interpolation=cv2_module.INTER_LINEAR)
        canvas = resized[geom.crop_y : geom.crop_y + geom.crop_h, geom.crop_x : geom.crop_x + geom.crop_w].copy()
    else:
        if fit_mode == VideoFitMode.BLUR_PAD.value and (geom.offset_x > 0 or geom.offset_y > 0):
            bg_g = compute_fit_geometry(src_w, src_h, dst_w, dst_h, fit_mode=VideoFitMode.COVER.value)
            bg = cv2_module.resize(frame, (bg_g.scale_w, bg_g.scale_h), interpolation=cv2_module.INTER_LINEAR)
            canvas = cv2_module.GaussianBlur(bg[bg_g.crop_y : bg_g.crop_y + dst_h, bg_g.crop_x : bg_g.crop_x + dst_w].copy(), (51, 51), 0)
            canvas = (canvas * 0.45).astype(numpy_module.uint8)
        else:
            canvas = numpy_module.zeros((dst_h, dst_w, 3), dtype=numpy_module.uint8)
        fg = cv2_module.resize(frame, (geom.scale_w, geom.scale_h), interpolation=cv2_module.INTER_LINEAR)
        canvas[geom.offset_y : geom.offset_y + geom.scale_h, geom.offset_x : geom.offset_x + geom.scale_w] = fg

    if banner_text:
        bar_color, text_color = ((0, 185, 255), (0, 0, 0)) if is_legendary else ((40, 40, 40), (255, 255, 255))
        cv2_module.rectangle(canvas, (0, 0), (dst_w, 64), bar_color, -1)
        cv2_module.putText(canvas, banner_text, (32, 44), cv2_module.FONT_HERSHEY_SIMPLEX, 1.1, text_color, 3, cv2_module.LINE_AA)
    return canvas


class BasePlayerBackend:
    """Common interface implemented by playback backends."""

    capabilities: PlayerCapabilities

    def play(
        self,
        items: tuple[MemeItem, ...],
        loop: bool,
        monitor: MonitorInfo,
        volume: int,
        muted: bool,
        banner_text: Optional[str] = None,
        is_legendary: bool = False,
        on_finished: Optional[Callable[[], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def pause(self) -> None:
        raise NotImplementedError

    def resume(self) -> None:
        raise NotImplementedError

    def skip(self) -> None:
        raise NotImplementedError

    def set_volume(self, volume: int) -> None:
        raise NotImplementedError

    def set_muted(self, muted: bool) -> None:
        raise NotImplementedError

    def status(self) -> PlaybackStatus:
        raise NotImplementedError

    def shutdown(self) -> None:
        self.stop()


class _ThreadedPlayerBackend(BasePlayerBackend):
    """Shared worker-thread, pause/resume, skip, stop, and status machinery for player backends."""

    def __init__(self, config: PlaybackConfig, logger_name: str, thread_name: str) -> None:
        self._config = config
        self._logger = logging.getLogger(logger_name)
        self._thread_name = thread_name
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._skip_event = threading.Event()
        self._paused = False
        self._status = PlaybackStatus.IDLE
        self._worker: Optional[threading.Thread] = None

    def _start_worker(self, target: Callable[..., None], args: tuple[Any, ...]) -> None:
        self.stop()
        with self._lock:
            self._stop_event.clear()
            self._skip_event.clear()
            self._paused = False
            self._status = PlaybackStatus.LOADING
            self._worker = threading.Thread(target=target, args=args, name=self._thread_name, daemon=True)
            self._worker.start()

    def _before_stop(self) -> None:
        pass

    def _after_stop(self) -> None:
        pass

    def stop(self) -> None:
        self._stop_event.set()
        self._skip_event.set()
        worker = self._worker
        self._before_stop()
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=3.0)
        self._after_stop()
        with self._lock:
            self._worker = None
            self._paused = False
            if self._status != PlaybackStatus.ERROR:
                self._status = PlaybackStatus.STOPPED

    def _toggle_pause_hook(self, paused: bool) -> None:
        pass

    def pause(self) -> None:
        with self._lock:
            if self._status == PlaybackStatus.PLAYING:
                self._paused = True
                self._toggle_pause_hook(True)
                self._status = PlaybackStatus.PAUSED

    def resume(self) -> None:
        with self._lock:
            if self._status == PlaybackStatus.PAUSED:
                self._paused = False
                self._toggle_pause_hook(False)
                self._status = PlaybackStatus.PLAYING

    def skip(self) -> None:
        self._skip_event.set()

    def status(self) -> PlaybackStatus:
        with self._lock:
            return self._status


class VLCPlayerBackend(_ThreadedPlayerBackend):
    """Primary fullscreen media player powered by ``python-vlc``."""

    capabilities = PlayerCapabilities("vlc", True, True, True, True, True, ())

    def __init__(
        self,
        config: PlaybackConfig,
        vlc_module: Any = None,
        window_factory: Optional[Callable[[MonitorInfo], tuple[Any, Optional[int]]]] = None,
    ) -> None:
        super().__init__(config, "phoneguard.player.vlc", "VLCPlayback")
        if vlc_module is None:
            import vlc as vlc_module  # type: ignore
        self._vlc = vlc_module
        self._window_factory = window_factory
        self._instance = self._vlc.Instance("--no-video-title-show", "--quiet")
        self._player = self._instance.media_player_new()
        self._host_window: Any = None

    def _create_monitor_window(self, monitor: MonitorInfo) -> tuple[Any, Optional[int]]:
        if self._window_factory is not None:
            return self._window_factory(monitor)
        if not sys.platform.startswith("win"):
            return None, None
        try:
            import tkinter as tk

            root = tk.Tk()
            root.overrideredirect(True)
            root.configure(bg="black")
            root.attributes("-topmost", True)
            root.geometry(f"{monitor.width}x{monitor.height}+{monitor.x}+{monitor.y}")
            root.update_idletasks()
            return root, int(root.winfo_id())
        except Exception:
            return None, None

    def _destroy_host_window(self) -> None:
        win, self._host_window = self._host_window, None
        if win is not None:
            try:
                win.destroy()
            except Exception:
                pass

    def _before_stop(self) -> None:
        try:
            self._player.stop()
        except Exception:
            pass

    def _after_stop(self) -> None:
        self._destroy_host_window()

    def _toggle_pause_hook(self, paused: bool) -> None:
        if hasattr(self._player, "set_pause"):
            self._player.set_pause(1 if paused else 0)
        else:
            self._player.pause()

    def play(
        self,
        items: tuple[MemeItem, ...],
        loop: bool,
        monitor: MonitorInfo,
        volume: int,
        muted: bool,
        banner_text: Optional[str] = None,
        is_legendary: bool = False,
        on_finished: Optional[Callable[[], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._start_worker(self._run_playlist, (items, loop, monitor, volume, muted, on_finished, on_error))

    def _run_playlist(
        self,
        items: tuple[MemeItem, ...],
        loop: bool,
        monitor: MonitorInfo,
        volume: int,
        muted: bool,
        on_finished: Optional[Callable[[], None]],
        on_error: Optional[Callable[[str], None]],
    ) -> None:
        try:
            win, hwnd = self._create_monitor_window(monitor)
            self._host_window = win
            if hwnd is not None and sys.platform.startswith("win") and hasattr(self._player, "set_hwnd"):
                self._player.set_hwnd(hwnd)
            elif hasattr(self._player, "set_fullscreen"):
                self._player.set_fullscreen(True)
            self.set_volume(volume)
            self.set_muted(muted)

            ended_naturally = True
            while not self._stop_event.is_set():
                for item in items:
                    if self._stop_event.is_set():
                        ended_naturally = False
                        break
                    if not Path(item.path).exists():
                        msg = f"Meme video file not found: {item.path}"
                        self._logger.error(msg)
                        if on_error is not None:
                            on_error(msg)
                        continue

                    self._skip_event.clear()
                    self._player.set_media(self._instance.media_new(str(Path(item.path).resolve())))
                    if self._player.play() == -1:
                        with self._lock:
                            self._status = PlaybackStatus.ERROR
                        if on_error is not None:
                            on_error(f"VLC failed to start playback for '{item.path}'.")
                        continue

                    with self._lock:
                        self._status = PlaybackStatus.PLAYING

                    deadline = time.monotonic() + 2.0
                    while not self._stop_event.is_set() and not self._skip_event.is_set() and time.monotonic() < deadline:
                        if hasattr(self._player, "is_playing") and self._player.is_playing():
                            break
                        time.sleep(0.02)

                    while not self._stop_event.is_set() and not self._skip_event.is_set():
                        if self._paused:
                            time.sleep(0.05)
                            continue
                        state_obj = self._player.get_state() if hasattr(self._player, "get_state") else None
                        state_str = str(state_obj)
                        if any(tok in state_str for tok in ("Ended", "Error", "Stopped")):
                            if "Error" in state_str and on_error is not None:
                                on_error(f"VLC encountered a playback error on '{item.name}'.")
                            break
                        if hasattr(self._player, "is_playing") and not self._player.is_playing() and state_obj is None:
                            break
                        time.sleep(0.05)

                if not loop or self._stop_event.is_set():
                    break

            self._before_stop()
            self._destroy_host_window()
            with self._lock:
                self._status = PlaybackStatus.STOPPED
            if ended_naturally and not self._stop_event.is_set() and on_finished is not None:
                on_finished()
        except Exception as exc:
            self._logger.exception("VLC playback error: %s", exc)
            with self._lock:
                self._status = PlaybackStatus.ERROR
            self._destroy_host_window()
            if on_error is not None:
                on_error(str(exc))

    def set_volume(self, volume: int) -> None:
        if hasattr(self._player, "audio_set_volume"):
            self._player.audio_set_volume(max(0, min(100, int(volume))))

    def set_muted(self, muted: bool) -> None:
        if hasattr(self._player, "audio_set_mute"):
            self._player.audio_set_mute(bool(muted))

    def shutdown(self) -> None:
        self.stop()
        for obj in (self._player, self._instance):
            if hasattr(obj, "release"):
                try:
                    obj.release()
                except Exception:
                    pass


class OpenCVFallbackBackend(_ThreadedPlayerBackend):
    """Silent visual fallback player using OpenCV when VLC is unavailable."""

    capabilities = PlayerCapabilities(
        backend_name="opencv",
        audio=False,
        fullscreen=True,
        monitor_selection=True,
        volume_control=False,
        pause_resume=True,
        limitations=(
            "OpenCV fallback does not support audio playback or volume/mute control.",
            "Install 64-bit VLC Media Player and python-vlc for audio and broader codec support.",
        ),
    )

    def __init__(self, config: PlaybackConfig, cv2_module: Any = None, numpy_module: Any = None) -> None:
        super().__init__(config, "phoneguard.player.opencv", "OpenCVPlayback")
        self._cv2 = cv2_module
        self._numpy = numpy_module
        self._window_name = "PhoneGuard Memes"

    def play(
        self,
        items: tuple[MemeItem, ...],
        loop: bool,
        monitor: MonitorInfo,
        volume: int,
        muted: bool,
        banner_text: Optional[str] = None,
        is_legendary: bool = False,
        on_finished: Optional[Callable[[], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        if not muted and volume > 0:
            self._logger.warning("Playing via OpenCV fallback: audio and volume (%d%%) are not supported without VLC.", volume)
        self._start_worker(self._run_playlist, (items, loop, monitor, banner_text, is_legendary, on_finished, on_error))

    def _run_playlist(
        self,
        items: tuple[MemeItem, ...],
        loop: bool,
        monitor: MonitorInfo,
        banner_text: Optional[str],
        is_legendary: bool,
        on_finished: Optional[Callable[[], None]],
        on_error: Optional[Callable[[str], None]],
    ) -> None:
        if self._cv2 is None:
            import cv2  # type: ignore
            self._cv2 = cv2
        cv2 = self._cv2
        window_created = False
        try:
            cv2.namedWindow(self._window_name, cv2.WINDOW_NORMAL)
            cv2.moveWindow(self._window_name, monitor.x, monitor.y)
            cv2.setWindowProperty(self._window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            window_created = True
        except Exception as exc:
            self._logger.warning("Could not open fullscreen OpenCV window: %s", exc)

        had_playable = False
        try:
            while not self._stop_event.is_set():
                for item in items:
                    if self._stop_event.is_set():
                        break
                    self._skip_event.clear()
                    if not Path(item.path).exists():
                        msg = f"Meme file does not exist: {item.path}"
                        self._logger.error(msg)
                        if on_error is not None:
                            on_error(msg)
                        continue
                    cap = cv2.VideoCapture(item.path)
                    if not cap.isOpened():
                        cap.release()
                        msg = f"OpenCV cannot open or decode '{item.name}' (missing codec or unsupported format)."
                        self._logger.error(msg)
                        if on_error is not None:
                            on_error(msg)
                        continue

                    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                    frame_delay = 1.0 / (fps if 1.0 < fps <= 120.0 else 30.0)
                    with self._lock:
                        self._status = PlaybackStatus.PLAYING
                    banner_deadline = time.monotonic() + (self._config.legendary_banner_sec if is_legendary else 1.5)

                    try:
                        while not self._stop_event.is_set() and not self._skip_event.is_set():
                            if self._paused:
                                cv2.waitKey(30)
                                continue
                            t0 = time.monotonic()
                            ok, frame = cap.read()
                            if not ok or frame is None:
                                break
                            had_playable = True
                            active_banner = banner_text if (banner_text and time.monotonic() <= banner_deadline) else None
                            rendered = render_fitted_frame(
                                frame, monitor.width, monitor.height, self._config.fit_mode, cv2, self._numpy, active_banner, is_legendary
                            )
                            if window_created:
                                cv2.imshow(self._window_name, rendered)
                                if (cv2.waitKey(1) & 0xFF) == 27:
                                    self._stop_event.set()
                                    break
                            elapsed = time.monotonic() - t0
                            if elapsed < frame_delay:
                                time.sleep(frame_delay - elapsed)
                    finally:
                        cap.release()

                if not loop or self._stop_event.is_set() or not had_playable:
                    break
        except Exception as exc:
            self._logger.exception("OpenCV playback error: %s", exc)
            with self._lock:
                self._status = PlaybackStatus.ERROR
            if on_error is not None:
                on_error(str(exc))
        finally:
            if window_created:
                try:
                    cv2.destroyWindow(self._window_name)
                except Exception:
                    pass
            with self._lock:
                if self._status != PlaybackStatus.ERROR:
                    self._status = PlaybackStatus.STOPPED
            if not self._stop_event.is_set() and on_finished is not None:
                on_finished()

    def set_volume(self, volume: int) -> None:
        self._logger.warning("Ignoring set_volume(%d): OpenCV fallback has no audio support.", volume)

    def set_muted(self, muted: bool) -> None:
        self._logger.warning("Ignoring set_muted(%s): OpenCV fallback has no audio support.", muted)


class MemePlayer:
    """Thread-safe playback facade selecting VLC with automatic OpenCV fallback."""

    def __init__(
        self,
        config: PlaybackConfig,
        event_bus: Optional[EventBus] = None,
        backend: Optional[BasePlayerBackend] = None,
        vlc_module: Any = None,
        cv2_module: Any = None,
        monitors: Optional[list[MonitorInfo]] = None,
    ) -> None:
        self._config = config
        self._event_bus = event_bus
        self._monitors = monitors
        self._logger = logging.getLogger("phoneguard.player")
        self._lock = threading.RLock()
        self._volume = config.volume
        self._muted = config.muted
        self._current_selection: Optional[MemeSelection] = None
        self._last_selection: Optional[MemeSelection] = None
        self._backend = backend or self._init_backend(config, vlc_module=vlc_module, cv2_module=cv2_module)

        self._logger.info("MemePlayer initialized with backend='%s'.", self.backend_name)
        for limitation in self._backend.capabilities.limitations:
            self._logger.warning("Player limitation (%s): %s", self.backend_name, limitation)

    def _init_backend(self, config: PlaybackConfig, vlc_module: Any = None, cv2_module: Any = None) -> BasePlayerBackend:
        if config.preferred_backend in {"auto", "vlc"}:
            try:
                return VLCPlayerBackend(config, vlc_module=vlc_module)
            except Exception as exc:
                self._logger.warning("VLC backend unavailable (%s); falling back to OpenCV player.", exc)
        return OpenCVFallbackBackend(config, cv2_module=cv2_module)

    @property
    def backend_name(self) -> str:
        return self._backend.capabilities.backend_name

    @property
    def capabilities(self) -> PlayerCapabilities:
        return self._backend.capabilities

    @property
    def current_selection(self) -> Optional[MemeSelection]:
        with self._lock:
            return self._current_selection

    @property
    def last_selection(self) -> Optional[MemeSelection]:
        with self._lock:
            return self._last_selection

    @property
    def is_muted(self) -> bool:
        with self._lock:
            return self._muted

    def _publish(self, event_name: str, payload: dict[str, Any]) -> None:
        if self._event_bus is not None:
            self._event_bus.publish(event_name, payload=payload, source="player")

    def play_selection(
        self,
        selection: MemeSelection,
        loop: Optional[bool] = None,
        on_finished: Optional[Callable[[], None]] = None,
    ) -> None:
        use_loop = (self._config.mode == "until_gone") if loop is None else loop
        monitor = resolve_monitor(self._config.monitor_index, monitors=self._monitors)
        with self._lock:
            self._current_selection = self._last_selection = selection
            vol, muted = self._volume, self._muted

        def _on_done() -> None:
            self._publish("playback.finished", {"names": [i.name for i in selection.items], "backend": self.backend_name})
            if on_finished is not None:
                on_finished()

        def _on_err(msg: str) -> None:
            self._publish("playback.error", {"message": msg, "backend": self.backend_name})

        if selection.banner_title:
            self._publish(
                "meme.banner",
                {
                    "title": selection.banner_title,
                    "is_legendary": selection.is_legendary,
                    "rarity": selection.selected_tier.value,
                    "duration_sec": self._config.legendary_banner_sec if selection.is_legendary else 1.5,
                },
            )

        self._backend.play(
            items=selection.items,
            loop=use_loop,
            monitor=monitor,
            volume=vol,
            muted=muted,
            banner_text=selection.banner_title,
            is_legendary=selection.is_legendary,
            on_finished=_on_done,
            on_error=_on_err,
        )
        self._publish(
            "playback.started",
            {
                "names": [i.name for i in selection.items], "paths": [i.path for i in selection.items],
                "rarity": selection.selected_tier.value, "is_legendary": selection.is_legendary,
                "monitor_index": monitor.index, "backend": self.backend_name,
                "mode": self._config.mode, "volume": vol, "muted": muted,
            },
        )

    def stop(self) -> None:
        self._backend.stop()
        with self._lock:
            prev, self._current_selection = self._current_selection, None
        if prev is not None:
            self._publish("playback.stopped", {"names": [i.name for i in prev.items], "backend": self.backend_name})

    def pause(self) -> None:
        self._backend.pause()
        self._publish("playback.paused", {"backend": self.backend_name})

    def resume(self) -> None:
        self._backend.resume()
        self._publish("playback.resumed", {"backend": self.backend_name})

    def skip(self) -> None:
        self._backend.skip()
        self._publish("playback.skipped", {"backend": self.backend_name})

    def set_volume(self, volume: int) -> None:
        clamped = max(0, min(100, int(volume)))
        with self._lock:
            self._volume = clamped
        self._backend.set_volume(clamped)

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)
        self._backend.set_muted(bool(muted))

    def toggle_mute(self) -> bool:
        with self._lock:
            new_muted = not self._muted
            self._muted = new_muted
        self._backend.set_muted(new_muted)
        self._publish("playback.mute_toggled", {"muted": new_muted, "backend": self.backend_name})
        return new_muted

    def replay_last(self, loop: Optional[bool] = None, on_finished: Optional[Callable[[], None]] = None) -> bool:
        with self._lock:
            target = self._current_selection or self._last_selection
        if target is None:
            return False
        self.play_selection(target, loop=loop, on_finished=on_finished)
        return True

    def status(self) -> PlaybackStatus:
        return self._backend.status()

    def apply_config(self, config: PlaybackConfig) -> None:
        with self._lock:
            self._config = config
            self._volume = max(0, min(100, int(config.volume)))
            self._muted = bool(config.muted)
            if hasattr(self._backend, "_config"):
                self._backend._config = config
            vol, muted = self._volume, self._muted
        self._backend.set_volume(vol)
        self._backend.set_muted(muted)

    def shutdown(self) -> None:
        self._backend.shutdown()
        with self._lock:
            self._current_selection = None


class PlaybackController:
    """Coordinates detection triggers, gesture controls, head-pose selection rules, and cooldowns."""

    def __init__(
        self,
        config: AppConfig,
        event_bus: EventBus,
        state_machine: DetectionStateMachine,
        meme_engine: Optional[MemeEngine] = None,
        player: Optional[MemePlayer] = None,
        meme_history: Optional[MemeHistoryRepository] = None,
        session_id: Optional[int] = None,
        focus_suppress_fn: Optional[Callable[[], bool]] = None,
    ) -> None:
        self._config = config
        self._event_bus = event_bus
        self._state_machine = state_machine
        self.meme_engine = meme_engine or MemeEngine(config.playback, config.meme_engine, event_bus=event_bus)
        self.player = player or MemePlayer(config.playback, event_bus=event_bus)
        self._meme_history = meme_history
        self._session_id = session_id
        self._focus_suppress_fn = focus_suppress_fn
        self._logger = logging.getLogger("phoneguard.playback_controller")

        self._lock = threading.RLock()
        self._unsubs: list[Callable[[], None]] = []
        self._started = False
        self._focus_suppressed = False
        self._pending_tag: Optional[str] = None
        self._pending_rarity_multipliers: Optional[dict[RarityTier, float]] = None

    def apply_config(self, config: AppConfig) -> None:
        with self._lock:
            self._config = config
        self.meme_engine.apply_config(config.playback, config.meme_engine)
        self.player.apply_config(config.playback)

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            subscriptions = [
                ("state.changed", self._on_state_changed),
                ("gesture.recognized", self._on_gesture_recognized),
                ("head_pose.looking_down", self._on_head_pose_rule),
                ("head_pose.looking_away", self._on_head_pose_rule),
                ("head_pose.looking_forward", self._on_head_pose_rule),
                ("focus.started", self._on_focus_state_event),
                ("focus.phase_changed", self._on_focus_state_event),
                ("focus.paused", self._on_focus_state_event),
                ("focus.resumed", self._on_focus_state_event),
                ("focus.stopped", self._on_focus_state_event),
            ]
            self._unsubs = [self._event_bus.subscribe(ev, fn) for ev, fn in subscriptions]
            self._started = True
            self._logger.info(
                "PlaybackController active (mode=%s, backend=%s, cooldown=%.1fs).",
                self._config.playback.mode, self.player.backend_name, self._config.playback.cooldown_sec,
            )

    def stop(self) -> None:
        with self._lock:
            for unsub in self._unsubs:
                try:
                    unsub()
                except Exception:
                    pass
            self._unsubs.clear()
            self._started = False
        self.player.shutdown()

    def _is_focus_suppressed(self) -> bool:
        if self._focus_suppress_fn is not None:
            return bool(self._focus_suppress_fn())
        with self._lock:
            return self._focus_suppressed

    def _on_focus_state_event(self, event: Event) -> None:
        suppressed = bool(event.payload.get("suppress_playback", False))
        with self._lock:
            self._focus_suppressed = suppressed
            if suppressed:
                self._pending_tag = self._pending_rarity_multipliers = None
        if suppressed:
            self.player.stop()
            if self._state_machine.state == DetectorState.PLAYING:
                self._state_machine.notify_playback_finished()

    def _on_state_changed(self, event: Event) -> None:
        prev, curr = event.payload.get("previous_state"), event.payload.get("current_state")
        if curr == DetectorState.PLAYING.value and prev != DetectorState.PLAYING.value:
            if self._is_focus_suppressed():
                with self._lock:
                    self._pending_tag = self._pending_rarity_multipliers = None
                self.player.stop()
                self._event_bus.publish("playback.suppressed_by_focus", payload={"reason": "focus_mode_active"}, source="playback_controller")
                self._state_machine.notify_playback_finished()
                return
            self._start_playback_for_trigger()
        elif (prev == DetectorState.PLAYING.value and curr != DetectorState.PLAYING.value) or curr in {DetectorState.PAUSED.value, DetectorState.FOCUS_LOCKED.value}:
            self.player.stop()

    def _on_head_pose_rule(self, event: Event) -> None:
        mapped_tag = event.payload.get("mapped_tag")
        boost_tier = event.payload.get("rarity_boost_tier")
        boost_mult = event.payload.get("rarity_boost_multiplier", 1.0)
        with self._lock:
            if mapped_tag:
                self._pending_tag = str(mapped_tag)
            if boost_tier:
                try:
                    self._pending_rarity_multipliers = {RarityTier(str(boost_tier).lower()): max(1.0, float(boost_mult))}
                except ValueError:
                    pass

    def _on_gesture_recognized(self, event: Event) -> None:
        gesture_name = str(event.payload.get("gesture", "")).upper()
        if gesture_name == GestureType.OPEN_PALM.value:
            self.player.stop()
            if self._state_machine.state == DetectorState.PLAYING:
                self._state_machine.notify_playback_finished()
        elif gesture_name == GestureType.PEACE_SIGN.value:
            self.player.skip()
        elif gesture_name == GestureType.FIST.value:
            self.player.toggle_mute()
        elif gesture_name == GestureType.THUMBS_UP.value:
            selection = self.player.current_selection or self.player.last_selection
            action = self._config.gestures.thumbs_up_action
            if selection is not None and "like" in action:
                self.meme_engine.boost_score(selection.primary.key, delta=self._config.gestures.like_score_delta)
            if "replay" in action and not self._is_focus_suppressed():
                self.player.replay_last(loop=(self._config.playback.mode == "until_gone"), on_finished=self._on_natural_completion)

    def _record_selection(self, selection: MemeSelection) -> None:
        if self._meme_history is None or self._session_id is None:
            return
        for item in selection.items:
            try:
                self._meme_history.record_play(
                    session_id=self._session_id, meme_name=item.name, playback_mode=self._config.playback.mode,
                    rarity=item.rarity.value, file_path=item.path, weight=item.weight,
                    is_jackpot=(item.rarity.value == "legendary"), backend=self.player.backend_name,
                )
            except Exception:
                self._logger.exception("Failed to persist meme playback history for '%s'.", item.name)

    def _on_natural_completion(self) -> None:
        if self._config.playback.mode == "play_once":
            self._state_machine.notify_playback_finished()

    def _start_playback_for_trigger(self) -> None:
        if self._is_focus_suppressed():
            return
        with self._lock:
            tag, mults = self._pending_tag, self._pending_rarity_multipliers
            self._pending_tag = self._pending_rarity_multipliers = None
        try:
            selection = self.meme_engine.select_next(preferred_tag=tag, rarity_multipliers=mults)
        except EmptyMemeLibraryError as exc:
            self._logger.warning("Cannot play meme: %s", exc)
            self._event_bus.publish("playback.empty_library", payload={"memes_dir": self._config.playback.memes_dir}, source="playback_controller")
            return

        self._record_selection(selection)
        vol = selection.primary.volume_override if selection.primary.volume_override is not None else self._config.playback.volume
        self.player.set_volume(vol)
        self.player.set_muted(self._config.playback.muted)
        self.player.play_selection(selection, loop=(self._config.playback.mode == "until_gone"), on_finished=self._on_natural_completion)
