"""FastAPI local web dashboard with Jinja2 templates and stdlib HTTP/ASGI compatibility."""

from __future__ import annotations

from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import re
import threading
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, unquote, urlparse

from phoneguard.achievements import AchievementService
from phoneguard.config import AppConfig, ConfigError, config_to_dict, save_config, update_config_from_dict, validate_config
from phoneguard.database import SettingsRepository
from phoneguard.event_bus import EventBus
from phoneguard.focus import FocusModeManager
from phoneguard.history_stats import HistoryAndStatsService
from phoneguard.library_service import (
    LibraryDuplicateError,
    LibrarySecurityError,
    LibraryService,
    LibrarySizeError,
    LibraryValidationError,
    resolve_confined_path,
)
from phoneguard.pipeline import DetectionPipeline
from phoneguard.player import PlaybackController
from phoneguard.state_machine import DetectorState
from phoneguard.web.i18n import get_translations
from phoneguard.web.templating import TemplateRenderer

try:
    import cv2  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    cv2 = None  # type: ignore

try:
    from fastapi import FastAPI, Request, Response  # type: ignore
    from fastapi.responses import HTMLResponse, PlainTextResponse  # type: ignore
    import uvicorn  # type: ignore

    HAS_FASTAPI = True
except ModuleNotFoundError:  # pragma: no cover
    HAS_FASTAPI = False


WEB_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"

_STATIC_MIME = {
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml; charset=utf-8",
    ".png": "image/png",
}


class DashboardResponse:
    """Framework-neutral HTTP response representation."""

    def __init__(
        self,
        body: bytes | str,
        status_code: int = 200,
        content_type: str = "application/json; charset=utf-8",
        headers: Optional[dict[str, str]] = None,
    ) -> None:
        self.body = body.encode("utf-8") if isinstance(body, str) else body
        self.status_code = int(status_code)
        self.content_type = content_type
        self.headers = {"X-Content-Type-Options": "nosniff"}
        if headers:
            self.headers.update(headers)


def _json_resp(data: Any, status_code: int = 200) -> DashboardResponse:
    return DashboardResponse(
        json.dumps(data, ensure_ascii=False),
        status_code=status_code,
        content_type="application/json; charset=utf-8",
    )


class DashboardContext:
    """Shared service context for the local web dashboard."""

    def __init__(
        self,
        *,
        config: AppConfig,
        event_bus: EventBus,
        library_service: LibraryService,
        focus_manager: FocusModeManager,
        achievement_service: AchievementService,
        history_service: HistoryAndStatsService,
        settings_repo: Optional[SettingsRepository] = None,
        pipeline: Optional[DetectionPipeline] = None,
        playback_controller: Optional[PlaybackController] = None,
        config_path: Optional[str | Path] = None,
        on_config_updated: Optional[Callable[[AppConfig], None]] = None,
    ) -> None:
        self.config = config
        self.event_bus = event_bus
        self.library_service = library_service
        self.focus_manager = focus_manager
        self.achievement_service = achievement_service
        self.history_service = history_service
        self.settings_repo = settings_repo
        self.pipeline = pipeline
        self.playback_controller = playback_controller
        self.config_path = Path(config_path) if config_path is not None else None
        self.on_config_updated = on_config_updated
        self.renderer = TemplateRenderer(TEMPLATES_DIR)
        self.logger = logging.getLogger("phoneguard.web")
        self._lock = threading.RLock()
        self._overlays_enabled = True
        saved = self.settings_repo.get_value("dashboard_language") if self.settings_repo is not None else None
        self._language = saved if saved in {"ar", "en"} else self.config.dashboard.language

    @property
    def language(self) -> str:
        with self._lock:
            return self._language

    def set_language(self, lang: str) -> str:
        norm = str(lang).strip().lower()
        if norm not in {"ar", "en"}:
            raise ValueError("language must be 'ar' or 'en'.")
        with self._lock:
            self._language = norm
            self.config = replace(self.config, dashboard=replace(self.config.dashboard, language=norm))
        if self.settings_repo is not None:
            self.settings_repo.set_value("dashboard_language", norm)
        if self.config_path is not None:
            try:
                save_config(self.config, self.config_path)
            except Exception:
                pass
        return norm

    def render_page(self, template_name: str, active_page: str, extra: Optional[dict[str, Any]] = None) -> DashboardResponse:
        ctx = {
            **get_translations(self.language),
            "active_page": active_page,
            "config": config_to_dict(self.config),
            "status": self.get_system_status(),
            "hotkey": self.config.focus.hotkey_toggle,
            **(extra or {}),
        }
        return DashboardResponse(self.renderer.render(template_name, ctx), status_code=200, content_type="text/html; charset=utf-8")

    def get_system_status(self) -> dict[str, Any]:
        if self.pipeline is not None:
            cam = self.pipeline.camera.stats
            state = self.pipeline.state_machine.state.value
            fps = self.pipeline.fps
            res = self.pipeline.last_result
            phone_detected = bool(res.phone_detected) if res else False
            pickup_candidate = bool(res.pickup_candidate) if res else False
            confidence = round(float(res.confidence), 3) if res else 0.0
            camera_info = {
                "connected": cam.is_connected,
                "paused": cam.is_paused,
                "consent_granted": cam.consent_granted,
                "frames_captured": cam.frames_captured,
                "dropped_frames": cam.dropped_frames,
                "reconnect_count": cam.reconnect_count,
                "last_error": cam.last_error,
                "source": str(self.config.camera.source),
            }
        else:
            state, fps, phone_detected, pickup_candidate, confidence = DetectorState.IDLE.value, 0.0, False, False, 0.0
            camera_info = {
                "connected": False, "paused": True, "consent_granted": True,
                "frames_captured": 0, "dropped_frames": 0, "reconnect_count": 0,
                "last_error": None, "source": str(self.config.camera.source),
            }

        if self.playback_controller is not None:
            player = self.playback_controller.player
            cur = player.current_selection
            playback_info = {
                "status": player.status().value,
                "backend": player.backend_name,
                "muted": player.is_muted,
                "volume": self.config.playback.volume,
                "current_meme": cur.primary.name if cur is not None else None,
                "current_rarity": cur.selected_tier.value if cur is not None else None,
            }
        else:
            playback_info = {
                "status": "IDLE",
                "backend": self.config.playback.preferred_backend,
                "muted": self.config.playback.muted,
                "volume": self.config.playback.volume,
                "current_meme": None,
                "current_rarity": None,
            }

        stats = self.history_service.get_statistics()
        focus_status = self.focus_manager.get_status()
        library_items = self.library_service.list_items()
        return {
            "state": state,
            "fps": fps,
            "phone_detected": phone_detected,
            "pickup_candidate": pickup_candidate,
            "confidence": confidence,
            "overlays_enabled": self._overlays_enabled,
            "privacy_blur_camera": self.config.dashboard.privacy_blur_camera,
            "camera": camera_info,
            "playback": playback_info,
            "focus": focus_status,
            "quick_stats": {
                "daily_detections": stats["daily"]["detections"],
                "daily_plays": stats["daily"]["meme_plays"],
                "library_total": len(library_items),
                "library_enabled": sum(1 for item in library_items if item["enabled"]),
                "focus_streak": focus_status["current_streak"],
            },
            "language": self.language,
        }

    def control_detection(self, action: str, data: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        payload = data or {}
        act = action.strip().lower()
        if act == "overlays":
            self._overlays_enabled = bool(payload.get("enabled", not self._overlays_enabled))
            return {"overlays_enabled": self._overlays_enabled}

        if act == "privacy_blur":
            new_blur = bool(payload.get("enabled", not self.config.dashboard.privacy_blur_camera))
            self.config = replace(self.config, dashboard=replace(self.config.dashboard, privacy_blur_camera=new_blur))
            return {"privacy_blur_camera": new_blur}

        if self.pipeline is None:
            return {"ok": False, "state": DetectorState.IDLE.value, "message": "Vision pipeline not attached."}

        player = self.playback_controller.player if self.playback_controller is not None else None
        if act == "start":
            if self.pipeline.state_machine.state == DetectorState.PAUSED:
                self.pipeline.resume(reason="dashboard_start")
            else:
                self.pipeline.start()
        elif act == "pause":
            self.pipeline.pause(reason="dashboard_pause")
        elif act == "stop":
            self.pipeline.pause(reason="dashboard_stop")
            if player is not None:
                player.stop()
        elif act == "skip_meme" and player is not None:
            player.skip()
        elif act == "stop_meme" and player is not None:
            player.stop()
        elif act == "toggle_mute" and player is not None:
            player.toggle_mute()
        elif act == "volume" and player is not None:
            player.set_volume(max(0, min(100, int(payload.get("volume", self.config.playback.volume)))))
        else:
            raise ValueError(f"Unknown control action '{action}'.")

        return {"ok": True, "status": self.get_system_status()}

    def render_camera_preview(self, overlays: Optional[bool] = None) -> DashboardResponse:
        show_overlays = self._overlays_enabled if overlays is None else bool(overlays)
        frame = self.pipeline.latest_frame if self.pipeline is not None else None
        if frame is not None and cv2 is not None:
            try:
                canvas = frame.copy()
                if self.config.dashboard.privacy_blur_camera:
                    canvas = cv2.GaussianBlur(canvas, (45, 45), 0)
                if show_overlays and self.pipeline is not None and self.pipeline.last_result is not None:
                    res = self.pipeline.last_result
                    for pbox in res.person_boxes:
                        cv2.rectangle(canvas, (int(pbox.x1), int(pbox.y1)), (int(pbox.x2), int(pbox.y2)), (56, 189, 248), 2)
                    for box in res.phone_boxes:
                        color = (16, 185, 129) if res.pickup_candidate else (245, 158, 11)
                        cv2.rectangle(canvas, (int(box.x1), int(box.y1)), (int(box.x2), int(box.y2)), color, 3)
                        cv2.putText(
                            canvas, f"Phone {box.confidence:.2f}",
                            (int(box.x1), max(16, int(box.y1) - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
                        )
                ok, encoded = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    return DashboardResponse(bytes(encoded), status_code=200, content_type="image/jpeg")
            except Exception:
                pass

        status = self.get_system_status()
        cam_label = "ONLINE" if status["camera"]["connected"] else "STANDBY / OFFLINE"
        blur_note = "PRIVACY BLUR ON" if self.config.dashboard.privacy_blur_camera else "NO LIVE FRAME"
        overlay_note = "OVERLAYS ON" if show_overlays else "OVERLAYS OFF"
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="450" viewBox="0 0 800 450">'
            '<rect width="800" height="450" fill="#0B111C"/>'
            '<rect x="24" y="24" width="752" height="402" rx="16" fill="#131C2B" stroke="#243247" stroke-width="2"/>'
            '<circle cx="400" cy="185" r="42" fill="#10B981" fill-opacity="0.14" stroke="#10B981" stroke-width="2"/>'
            '<rect x="380" y="170" width="40" height="30" rx="6" fill="none" stroke="#10B981" stroke-width="2.5"/>'
            '<circle cx="400" cy="185" r="7" fill="#10B981"/>'
            f'<text x="400" y="260" text-anchor="middle" fill="#F8FAFC" font-family="sans-serif" font-size="20" font-weight="600">Camera Preview · {cam_label}</text>'
            f'<text x="400" y="292" text-anchor="middle" fill="#94A3B8" font-family="sans-serif" font-size="14">State: {status["state"]} · {status["fps"]} FPS · {overlay_note} · {blur_note}</text>'
            "</svg>"
        )
        return DashboardResponse(svg, status_code=200, content_type="image/svg+xml; charset=utf-8")

    def update_settings(self, payload: dict[str, Any]) -> AppConfig:
        """Validate, apply, and optionally persist updated dashboard settings."""
        updated = update_config_from_dict(self.config, payload)
        self.config = updated
        with self._lock:
            self._language = updated.dashboard.language
        if self.settings_repo is not None:
            self.settings_repo.set_value("dashboard_language", updated.dashboard.language)
        if self.config_path is not None:
            save_config(updated, self.config_path)
        if self.playback_controller is not None:
            self.playback_controller.player.set_volume(updated.playback.volume)
            self.playback_controller.player.set_muted(updated.playback.muted)
        self.library_service.update_config(updated)
        if self.on_config_updated is not None:
            self.on_config_updated(updated)
        self.event_bus.publish("settings.updated", payload={"language": updated.dashboard.language}, source="dashboard")
        return updated


class DashboardRouter:
    """Shared framework-agnostic request dispatcher backing both FastAPI and stdlib HTTP server."""

    def __init__(self, ctx: DashboardContext) -> None:
        self.ctx = ctx

    def handle_request(
        self,
        method: str,
        path: str,
        *,
        query: Optional[dict[str, str]] = None,
        json_body: Optional[dict[str, Any]] = None,
        uploads: Optional[list[tuple[str, bytes, dict[str, str]]]] = None,
        range_header: Optional[str] = None,
    ) -> DashboardResponse:
        m = method.upper()
        q = query or {}
        clean_path = path.split("?", 1)[0]

        try:
            if m == "GET" and clean_path.startswith("/static/"):
                rel = unquote(clean_path[len("/static/"):])
                try:
                    asset = resolve_confined_path(STATIC_DIR, rel)
                except LibrarySecurityError:
                    return _json_resp({"detail": "Forbidden static path."}, status_code=403)
                if not asset.is_file():
                    return _json_resp({"detail": "Static asset not found."}, status_code=404)
                return DashboardResponse(asset.read_bytes(), status_code=200, content_type=_STATIC_MIME.get(asset.suffix.lower(), "application/octet-stream"))

            if m == "GET":
                page_map = {
                    "/": ("home.html", "home", None),
                    "/library": ("library.html", "library", {"items": self.ctx.library_service.list_items()}),
                    "/focus": ("focus.html", "focus", None),
                    "/achievements": ("achievements.html", "achievements", {"achievements": self.ctx.achievement_service.list_achievements()}),
                    "/history": ("history.html", "history", {"stats": self.ctx.history_service.get_statistics()}),
                    "/settings": ("settings.html", "settings", None),
                }
                if clean_path in page_map:
                    tpl, active, extra = page_map[clean_path]
                    return self.ctx.render_page(tpl, active, extra)

            if m == "GET" and (clean_path.startswith("/media/meme/") or clean_path.startswith("/media/thumb/")):
                is_meme = clean_path.startswith("/media/meme/")
                vid_str = clean_path[len("/media/meme/" if is_meme else "/media/thumb/"):]
                if not vid_str.isdigit():
                    return _json_resp({"detail": "Invalid video ID."}, status_code=400)
                resolved = (
                    self.ctx.library_service.get_media_file(int(vid_str))
                    if is_meme
                    else self.ctx.library_service.get_thumbnail_file(int(vid_str))
                )
                if resolved is None:
                    return _json_resp({"detail": "Video not found." if is_meme else "Thumbnail not found."}, status_code=404)
                fpath, mime = resolved
                return _serve_media_with_range(fpath, mime, range_header) if is_meme else DashboardResponse(fpath.read_bytes(), status_code=200, content_type=mime)

            if m == "GET" and clean_path == "/api/status":
                return _json_resp(self.ctx.get_system_status())
            if m == "GET" and clean_path == "/api/camera/preview":
                ov_raw = q.get("overlays")
                return self.ctx.render_camera_preview(overlays=None if ov_raw is None else ov_raw not in {"0", "false", "False"})
            if m == "POST" and clean_path.startswith("/api/control/"):
                return _json_resp(self.ctx.control_detection(clean_path[len("/api/control/"):], json_body))

            if m == "GET" and clean_path == "/api/library":
                return _json_resp({"items": self.ctx.library_service.list_items()})
            if m == "POST" and clean_path == "/api/library/scan":
                items = self.ctx.library_service.scan_and_sync()
                return _json_resp({"scanned": len(items), "items": self.ctx.library_service.list_items()})
            if m == "POST" and clean_path == "/api/library/auto-rarity":
                ids = json_body.get("ids") if isinstance(json_body, dict) else None
                updated = self.ctx.library_service.auto_assign_rarity(video_ids=ids)
                return _json_resp({"updated": len(updated), "items": updated})
            if m == "POST" and clean_path == "/api/library/bulk":
                body = json_body or {}
                affected = self.ctx.library_service.bulk_action(
                    [int(i) for i in body.get("ids", [])], str(body.get("action", "")), rarity=body.get("rarity")
                )
                return _json_resp({"affected": affected, "items": self.ctx.library_service.list_items()})
            if m == "POST" and clean_path == "/api/library/upload":
                return self._handle_upload(uploads or [])

            if clean_path.startswith("/api/library/"):
                vid_str = clean_path[len("/api/library/"):]
                if not vid_str.isdigit():
                    return _json_resp({"detail": "Invalid video ID."}, status_code=400)
                vid = int(vid_str)
                if m == "PATCH":
                    updated = self.ctx.library_service.update_video(vid, json_body or {})
                    return _json_resp({"item": updated}) if updated is not None else _json_resp({"detail": "Video not found."}, status_code=404)
                if m == "DELETE":
                    return _json_resp({"deleted": True, "id": vid}) if self.ctx.library_service.delete_video(vid) else _json_resp({"detail": "Video not found."}, status_code=404)

            focus_actions = {
                "/api/focus/start": self.ctx.focus_manager.start,
                "/api/focus/pause": self.ctx.focus_manager.pause,
                "/api/focus/resume": self.ctx.focus_manager.resume,
                "/api/focus/stop": self.ctx.focus_manager.stop,
                "/api/focus/skip": self.ctx.focus_manager.skip_phase,
                "/api/focus/hotkey": self.ctx.focus_manager.handle_hotkey,
            }
            if m == "GET" and clean_path == "/api/focus":
                return _json_resp(self.ctx.focus_manager.get_status())
            if m == "POST" and clean_path in focus_actions:
                return _json_resp(focus_actions[clean_path]())
            if m == "PUT" and clean_path == "/api/focus/config":
                body = json_body or {}
                focus_keys = (
                    "focus_minutes", "short_break_minutes", "long_break_minutes",
                    "rounds_before_long_break", "phone_behavior_during_focus",
                    "break_fun_enabled", "break_allow_memes", "hotkey_toggle",
                )
                updated_focus = self.ctx.focus_manager.update_config(**{k: body.get(k) for k in focus_keys})
                self.ctx.config = validate_config(replace(self.ctx.config, focus=updated_focus))
                if self.ctx.config_path is not None:
                    save_config(self.ctx.config, self.ctx.config_path)
                if self.ctx.on_config_updated is not None:
                    self.ctx.on_config_updated(self.ctx.config)
                return _json_resp(self.ctx.focus_manager.get_status())

            if m == "GET" and clean_path == "/api/achievements":
                return _json_resp(self.ctx.achievement_service.list_achievements())
            if m == "GET" and clean_path == "/api/toasts":
                return _json_resp({"toasts": self.ctx.achievement_service.get_toasts(since_id=int(q.get("since_id", "0") or 0))})

            hist_filters = {k: q.get(k) for k in ("search", "date_from", "date_to", "rarity", "event_type")}
            if m == "GET" and clean_path == "/api/history":
                return _json_resp(
                    self.ctx.history_service.query(
                        **hist_filters, limit=int(q.get("limit", "100") or 100), offset=int(q.get("offset", "0") or 0)
                    )
                )
            if m == "GET" and clean_path == "/api/history/export.csv":
                return DashboardResponse(
                    "\ufeff" + self.ctx.history_service.export_csv(**hist_filters),
                    status_code=200,
                    content_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="phoneguard_history.csv"'},
                )
            if m == "POST" and clean_path == "/api/history/clear":
                return _json_resp({"cleared": self.ctx.history_service.clear_history(confirm=bool((json_body or {}).get("confirm", False)))})
            if m == "GET" and clean_path == "/api/stats":
                return _json_resp(self.ctx.history_service.get_statistics())

            if m == "GET" and clean_path == "/api/settings":
                return _json_resp(config_to_dict(self.ctx.config))
            if m == "PUT" and clean_path == "/api/settings":
                return _json_resp({"saved": True, "config": config_to_dict(self.ctx.update_settings(json_body or {}))})
            if m == "POST" and clean_path == "/api/language":
                new_lang = self.ctx.set_language(str((json_body or {}).get("language", "ar")))
                return _json_resp({"language": new_lang, **get_translations(new_lang)})

            return _json_resp({"detail": f"Route not found: {m} {clean_path}"}, status_code=404)

        except (ConfigError, LibraryValidationError, ValueError) as exc:
            return _json_resp({"detail": str(exc)}, status_code=400)
        except LibrarySecurityError as exc:
            return _json_resp({"detail": str(exc)}, status_code=403)
        except Exception as exc:
            self.ctx.logger.exception("Dashboard request error on %s %s", m, clean_path)
            return _json_resp({"detail": f"Internal server error: {exc}"}, status_code=500)

    def _handle_upload(self, files: list[tuple[str, bytes, dict[str, str]]]) -> DashboardResponse:
        if not files:
            return _json_resp({"detail": "No files uploaded."}, status_code=400)
        uploaded_items: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        highest_error_status = 400
        for fname, fbytes, meta in files:
            try:
                tags_raw = meta.get("tags", "")
                tags = [t.strip() for t in tags_raw.split(",") if t.strip()] if tags_raw else []
                item = self.ctx.library_service.handle_upload(
                    filename=fname, data=fbytes, rarity=meta.get("rarity") or None, title=meta.get("title") or None, tags=tags
                )
                uploaded_items.append(item)
            except LibrarySizeError as exc:
                highest_error_status = 413
                errors.append({"filename": fname, "error": str(exc), "code": "file_too_large"})
            except LibraryDuplicateError as exc:
                highest_error_status = 409
                errors.append({"filename": fname, "error": str(exc), "code": "duplicate", "existing_id": exc.existing_item.id})
            except (LibraryValidationError, LibrarySecurityError) as exc:
                errors.append({"filename": fname, "error": str(exc), "code": "invalid_file"})
        return _json_resp({"uploaded": uploaded_items, "errors": errors}, status_code=201 if uploaded_items else highest_error_status)


def _range_416(size: int, detail: str = "Requested range not satisfiable.") -> DashboardResponse:
    return DashboardResponse(
        json.dumps({"detail": detail}),
        status_code=416,
        content_type="application/json; charset=utf-8",
        headers={"Content-Range": f"bytes */{size}", "Accept-Ranges": "bytes"},
    )


def _serve_media_with_range(fpath: Path, mime: str, range_header: Optional[str]) -> DashboardResponse:
    """Serve local media bytes with HTTP 206 Partial Content support for video seeking."""
    size = fpath.stat().st_size
    if not range_header or not range_header.strip().lower().startswith("bytes="):
        return DashboardResponse(fpath.read_bytes(), status_code=200, content_type=mime, headers={"Accept-Ranges": "bytes"})
    if size == 0:
        return _range_416(0)

    spec = range_header.split("=", 1)[1].split(",", 1)[0].strip()
    match = re.fullmatch(r"(\d*)-(\d*)", spec)
    if not match or (not match.group(1) and not match.group(2)):
        return _range_416(size, "Invalid Range header.")

    start_raw, end_raw = match.group(1), match.group(2)
    if start_raw and end_raw:
        start, end = int(start_raw), min(int(end_raw), size - 1)
    elif start_raw:
        start, end = int(start_raw), size - 1
    else:
        suffix_len = int(end_raw)
        if suffix_len <= 0:
            return _range_416(size)
        start, end = max(0, size - suffix_len), size - 1

    if start < 0 or start >= size or end < start:
        return _range_416(size)

    with fpath.open("rb") as fh:
        fh.seek(start)
        chunk = fh.read(end - start + 1)

    return DashboardResponse(
        chunk, status_code=206, content_type=mime, headers={"Content-Range": f"bytes {start}-{end}/{size}", "Accept-Ranges": "bytes"}
    )


def _decode_disposition_param(header_line: str, param: str) -> Optional[str]:
    """Extract parameter value from Content-Disposition supporting UTF-8 & RFC 5987 filename*."""
    ext_match = re.search(rf";\s*{param}\*\s*=\s*([^;\r\n]+)", header_line, re.IGNORECASE)
    if ext_match:
        raw_ext = ext_match.group(1).strip().strip('"')
        if "''" in raw_ext:
            charset, encoded = raw_ext.split("''", 1)
            return unquote(encoded, encoding=charset or "utf-8", errors="replace")
        return unquote(raw_ext, encoding="utf-8", errors="replace")

    quoted = re.search(rf';\s*{param}\s*=\s*"((?:\\.|[^"\\])*)"', header_line, re.IGNORECASE)
    if quoted:
        return quoted.group(1).replace('\\"', '"').replace("\\\\", "\\")
    unquoted = re.search(rf";\s*{param}\s*=\s*([^;\r\n]+)", header_line, re.IGNORECASE)
    return unquoted.group(1).strip() if unquoted else None


def _parse_multipart_form_data(content_type: str, body: bytes) -> list[tuple[str, bytes, dict[str, str]]]:
    """Parse RFC 7578 multipart/form-data preserving raw UTF-8 Arabic filenames without latin-1 mojibake."""
    if "multipart/form-data" not in content_type.lower():
        return []
    b_match = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type, re.IGNORECASE)
    if not b_match:
        return []
    delimiter = b"--" + (b_match.group(1) or b_match.group(2)).encode("utf-8", errors="surrogateescape")

    fields: dict[str, str] = {}
    file_parts: list[tuple[str, bytes]] = []
    for chunk in body.split(delimiter)[1:]:
        if chunk.startswith(b"--"):
            break
        chunk = chunk[2:] if chunk.startswith(b"\r\n") else (chunk[1:] if chunk.startswith(b"\n") else chunk)
        sep = b"\r\n\r\n" if b"\r\n\r\n" in chunk else b"\n\n"
        sep_idx = chunk.find(sep)
        if sep_idx == -1:
            continue

        raw_headers, payload = chunk[:sep_idx], chunk[sep_idx + len(sep):]
        payload = payload[:-2] if payload.endswith(b"\r\n") else (payload[:-1] if payload.endswith(b"\n") else payload)
        try:
            header_text = raw_headers.decode("utf-8")
        except UnicodeDecodeError:
            header_text = raw_headers.decode("latin-1", errors="replace")

        disp_line = next((ln for ln in header_text.splitlines() if ln.lower().startswith("content-disposition:")), "")
        if "form-data" not in disp_line.lower():
            continue

        name = _decode_disposition_param(disp_line, "name")
        filename = _decode_disposition_param(disp_line, "filename")
        if filename is not None:
            if filename or payload:
                file_parts.append((filename, payload))
        elif name:
            fields[name] = payload.decode("utf-8", errors="replace")

    return [(fname, fbytes, dict(fields)) for fname, fbytes in file_parts]


def _parse_request_payload(
    method: str, path: str, content_type: str, raw_body: bytes, max_req_bytes: int
) -> tuple[Optional[list[tuple[str, bytes, dict[str, str]]]], Optional[dict[str, Any]], Optional[DashboardResponse]]:
    if len(raw_body) > max_req_bytes:
        return None, None, _json_resp({"detail": "Request payload exceeds upload limit."}, 413)
    if path == "/api/library/upload" and method == "POST":
        return _parse_multipart_form_data(content_type, raw_body), None, None
    if raw_body and "application/json" in content_type.lower():
        try:
            return None, json.loads(raw_body.decode("utf-8")), None
        except json.JSONDecodeError:
            return None, None, _json_resp({"detail": "Invalid JSON body."}, 400)
    return None, None, None


def create_fastapi_app(ctx: DashboardContext) -> Any:
    """Create a real FastAPI application wrapping ``DashboardRouter`` when FastAPI is installed."""
    if not HAS_FASTAPI:
        raise RuntimeError("FastAPI is not installed. Run 'pip install -r requirements.txt'.")

    router = DashboardRouter(ctx)
    api = FastAPI(title="PhoneGuard Memes Dashboard", docs_url="/api/docs", redoc_url=None)
    max_req_bytes = (int(ctx.config.dashboard.max_upload_mb) + 4) * 1024 * 1024

    def _to_fastapi_response(resp: DashboardResponse) -> Response:
        if resp.content_type.startswith("text/html"):
            return HTMLResponse(content=resp.body, status_code=resp.status_code, headers=resp.headers)
        if resp.content_type.startswith("text/csv"):
            return PlainTextResponse(content=resp.body, status_code=resp.status_code, media_type="text/csv", headers=resp.headers)
        return Response(content=resp.body, status_code=resp.status_code, media_type=resp.content_type.split(";")[0], headers=resp.headers)

    @api.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def catch_all(request: Request, full_path: str = "") -> Response:
        path = "/" + full_path if full_path else "/"
        raw_body = await request.body()
        uploads, json_body, err_resp = _parse_request_payload(
            request.method, path, request.headers.get("content-type", ""), raw_body, max_req_bytes
        )
        if err_resp is not None:
            return _to_fastapi_response(err_resp)
        return _to_fastapi_response(
            router.handle_request(
                request.method, path, query=dict(request.query_params), json_body=json_body,
                uploads=uploads, range_header=request.headers.get("range"),
            )
        )

    return api


class DashboardTestClient:
    """In-memory HTTP-like client for fast deterministic unit tests of all dashboard routes."""

    def __init__(self, ctx: DashboardContext) -> None:
        self.router = DashboardRouter(ctx)

    def request(
        self,
        method: str,
        path: str,
        *,
        query: Optional[dict[str, str]] = None,
        json_body: Optional[dict[str, Any]] = None,
        uploads: Optional[list[tuple[str, bytes, dict[str, str]]]] = None,
        range_header: Optional[str] = None,
    ) -> DashboardResponse:
        parsed = urlparse(path)
        q = {k: vals[-1] for k, vals in parse_qs(parsed.query).items()}
        if query:
            q.update(query)
        return self.router.handle_request(
            method, parsed.path or "/", query=q, json_body=json_body, uploads=uploads, range_header=range_header
        )

    def get(self, path: str, **kwargs: Any) -> DashboardResponse:
        return self.request("GET", path, **kwargs)

    def post(self, path: str, **kwargs: Any) -> DashboardResponse:
        return self.request("POST", path, **kwargs)

    def put(self, path: str, **kwargs: Any) -> DashboardResponse:
        return self.request("PUT", path, **kwargs)

    def patch(self, path: str, **kwargs: Any) -> DashboardResponse:
        return self.request("PATCH", path, **kwargs)

    def delete(self, path: str, **kwargs: Any) -> DashboardResponse:
        return self.request("DELETE", path, **kwargs)


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class DashboardServer:
    """Runs the local dashboard server via Uvicorn/FastAPI or stdlib ThreadingHTTPServer."""

    def __init__(self, ctx: DashboardContext) -> None:
        host = ctx.config.dashboard.host.strip()
        if host.lower() not in {"127.0.0.1", "localhost", "::1"} and not ctx.config.dashboard.allow_public_bind:
            raise ConfigError("Refusing to bind dashboard outside localhost without dashboard.allow_public_bind=true.")
        self.ctx = ctx
        self.router = DashboardRouter(ctx)
        self.host = host
        self.port = int(ctx.config.dashboard.port)
        self._logger = logging.getLogger("phoneguard.web.server")
        self._httpd: Optional[_QuietThreadingHTTPServer] = None
        self._uvicorn_server: Any = None
        self._thread: Optional[threading.Thread] = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return

        if HAS_FASTAPI:
            uv_cfg = uvicorn.Config(create_fastapi_app(self.ctx), host=self.host, port=self.port, log_level="warning", access_log=False)
            self._uvicorn_server = uvicorn.Server(uv_cfg)
            self._thread = threading.Thread(target=self._uvicorn_server.run, name="DashboardUvicorn", daemon=True)
            self._thread.start()
            self._logger.info("Local web dashboard (FastAPI/Uvicorn) serving at %s", self.url)
            return

        router = self.router
        max_req_bytes = (int(self.ctx.config.dashboard.max_upload_mb) + 4) * 1024 * 1024

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _dispatch(self, method: str) -> None:
                parsed = urlparse(self.path)
                query = {k: vals[-1] for k, vals in parse_qs(parsed.query).items()}
                content_len = int(self.headers.get("Content-Length", "0") or 0)
                if content_len > max_req_bytes:
                    self._write_response(_json_resp({"detail": "Payload exceeds maximum allowed upload limit."}, 413))
                    return
                raw_body = self.rfile.read(content_len) if content_len > 0 else b""
                uploads, json_body, err_resp = _parse_request_payload(
                    method, parsed.path, self.headers.get("Content-Type", ""), raw_body, max_req_bytes
                )
                if err_resp is not None:
                    self._write_response(err_resp)
                    return
                self._write_response(
                    router.handle_request(
                        method, parsed.path or "/", query=query, json_body=json_body,
                        uploads=uploads, range_header=self.headers.get("Range"),
                    )
                )

            def _write_response(self, resp: DashboardResponse) -> None:
                self.send_response(resp.status_code)
                self.send_header("Content-Type", resp.content_type)
                self.send_header("Content-Length", str(len(resp.body)))
                for k, v in resp.headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(resp.body)

            def do_GET(self) -> None: self._dispatch("GET")
            def do_POST(self) -> None: self._dispatch("POST")
            def do_PUT(self) -> None: self._dispatch("PUT")
            def do_PATCH(self) -> None: self._dispatch("PATCH")
            def do_DELETE(self) -> None: self._dispatch("DELETE")

        self._httpd = _QuietThreadingHTTPServer((self.host, self.port), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="DashboardStdlibHTTP", daemon=True)
        self._thread.start()
        self._logger.info("Local web dashboard serving at %s", self.url)

    def stop(self) -> None:
        if self._uvicorn_server is not None:
            self._uvicorn_server.should_exit = True
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._thread is not None and self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=3.0)
        self._thread = None


def create_dashboard_app(ctx: DashboardContext) -> Any:
    """Return FastAPI instance if installed, or ``DashboardRouter`` otherwise."""
    return create_fastapi_app(ctx) if HAS_FASTAPI else DashboardRouter(ctx)
