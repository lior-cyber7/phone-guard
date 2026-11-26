"""Meme library management, secure upload validation, metadata, thumbnails, and directory watcher."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import html
import json
import logging
from pathlib import Path
import re
import struct
import threading
import time
from typing import Any, Iterable, Optional

from phoneguard.config import AppConfig, ensure_directory
from phoneguard.database import LibraryItemRecord, LibraryRepository
from phoneguard.event_bus import EventBus
from phoneguard.meme_engine import MemeEngine, RarityTier, _infer_tier_from_path, _load_library_metadata

try:
    import cv2  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    cv2 = None  # type: ignore


SUPPORTED_MIME_BY_EXT: dict[str, str] = {
    ".mp4": "video/mp4",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".gif": "image/gif",
}
_VALID_RARITIES = frozenset({"common", "rare", "epic", "legendary"})
_DISALLOWED_MAGIC_PREFIXES = (
    b"MZ", b"\x7fELF", b"#!/", b"<html", b"<HTML",
    b"<!DOCTYPE", b"<!doctype", b"<script", b"<?php", b"PK\x03\x04",
)


class LibraryError(RuntimeError):
    """Base error for library operations."""


class LibraryValidationError(LibraryError):
    """Raised when an uploaded file fails extension, signature, or format checks."""


class LibrarySizeError(LibraryError):
    """Raised when an uploaded file exceeds max_upload_mb."""


class LibraryDuplicateError(LibraryError):
    """Raised when an identical file hash already exists in the library."""

    def __init__(self, message: str, existing_item: LibraryItemRecord) -> None:
        super().__init__(message)
        self.existing_item = existing_item


class LibrarySecurityError(LibraryError):
    """Raised when a path escapes the confined library or thumbnail directory."""


def resolve_confined_path(base_dir: str | Path, candidate: str | Path) -> Path:
    """Resolve ``candidate`` relative to ``base_dir`` and ensure it stays strictly inside ``base_dir``."""
    root = Path(base_dir).resolve()
    cand_path = Path(candidate)
    resolved = cand_path.resolve() if cand_path.is_absolute() else (root / cand_path).resolve()
    if resolved != root and not resolved.is_relative_to(root):
        raise LibrarySecurityError(f"Unsafe path traversal blocked: {candidate!r}")
    return resolved


def sanitize_upload_filename(raw_filename: str, allowed_extensions: Iterable[str]) -> tuple[str, str]:
    """Sanitize an untrusted upload filename while preserving Arabic and Unicode characters."""
    normalized_allowed = {
        ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in allowed_extensions
    }
    name_only = raw_filename.replace("\\", "/").split("/")[-1].replace("\x00", "").strip()
    if not name_only:
        raise LibraryValidationError("Filename must not be empty.")

    p = Path(name_only)
    ext = p.suffix.lower()
    if ext not in normalized_allowed or ext not in SUPPORTED_MIME_BY_EXT:
        raise LibraryValidationError(
            f"Unsupported file extension '{ext or '(none)'}'. Allowed: {', '.join(sorted(normalized_allowed))}."
        )

    cleaned_stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", p.stem)
    cleaned_stem = re.sub(r"\.{2,}", ".", cleaned_stem).strip(" ._-")[:120]
    if not cleaned_stem:
        cleaned_stem = f"meme_{int(time.time())}"
    return f"{cleaned_stem}{ext}", ext


def validate_media_bytes(data: bytes, ext: str) -> str:
    """Verify file magic bytes match the claimed media extension and return its safe MIME type."""
    ext = ext.lower()
    if ext not in SUPPORTED_MIME_BY_EXT:
        raise LibraryValidationError(f"Unsupported media format '{ext}'.")
    if not data or len(data) < 12:
        raise LibraryValidationError("Uploaded file is empty or too small to be a valid media file.")

    head = data[:64]
    stripped_head = head.lstrip()
    if any(head.startswith(p) or stripped_head.startswith(p) for p in _DISALLOWED_MAGIC_PREFIXES):
        raise LibraryValidationError("Rejected unsafe or executable file signature.")

    if ext == ".gif" and data[:6] not in (b"GIF87a", b"GIF89a"):
        raise LibraryValidationError("Invalid GIF header signature.")
    if ext in {".mp4", ".mov"} and data[4:8] not in {b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot"}:
        raise LibraryValidationError(f"Invalid {ext.upper()} container signature.")
    if ext in {".mkv", ".webm"} and not data.startswith(b"\x1a\x45\xdf\xa3"):
        raise LibraryValidationError(f"Invalid {ext.upper()} EBML header signature.")

    return SUPPORTED_MIME_BY_EXT[ext]


def _extract_gif_metadata(data: bytes) -> tuple[float, int, int]:
    if len(data) < 10 or data[:6] not in (b"GIF87a", b"GIF89a"):
        return 0.0, 0, 0
    width, height = struct.unpack_from("<HH", data, 6)
    idx, total_cs, frames = 0, 0, 0
    while idx < len(data) - 7:
        pos = data.find(b"\x21\xf9\x04", idx)
        if pos == -1 or pos + 6 >= len(data):
            break
        total_cs += max(2, struct.unpack_from("<H", data, pos + 4)[0])
        frames += 1
        idx = pos + 6
    return (round(total_cs / 100.0, 2) if frames > 0 else 1.5), int(width), int(height)


def _extract_mp4_metadata(data: bytes) -> tuple[float, int, int]:
    duration, width, height = 0.0, 0, 0
    mvhd_idx = data.find(b"mvhd")
    if mvhd_idx != -1 and mvhd_idx + 24 <= len(data):
        version = data[mvhd_idx + 4]
        try:
            if version == 0:
                timescale, dur = struct.unpack_from(">II", data, mvhd_idx + 16)
            elif version == 1 and mvhd_idx + 36 <= len(data):
                timescale, dur = struct.unpack_from(">IQ", data, mvhd_idx + 24)
            else:
                timescale, dur = 0, 0
            if timescale > 0:
                duration = round(dur / timescale, 2)
        except struct.error:
            pass

    tkhd_idx = data.find(b"tkhd")
    if tkhd_idx != -1 and tkhd_idx + 88 <= len(data):
        offset = tkhd_idx + (80 if data[tkhd_idx + 4] == 0 else 92)
        if offset + 8 <= len(data):
            try:
                w_fixed, h_fixed = struct.unpack_from(">II", data, offset)
                w_val, h_val = w_fixed >> 16, h_fixed >> 16
                if 1 <= w_val <= 16384 and 1 <= h_val <= 16384:
                    width, height = int(w_val), int(h_val)
            except struct.error:
                pass

    return duration, width, height


def extract_media_metadata(file_path: Path, cv2_module: Any = None) -> dict[str, Any]:
    """Extract duration, width, height, and orientation safely using cv2 or binary fallback."""
    duration, width, height = 0.0, 0, 0
    ext = file_path.suffix.lower()

    active_cv2 = cv2_module if cv2_module is not None else cv2
    if active_cv2 is not None and ext != ".gif":
        cap = None
        try:
            cap = active_cv2.VideoCapture(str(file_path))
            if cap is not None and cap.isOpened():
                width = int(cap.get(active_cv2.CAP_PROP_FRAME_WIDTH) or 0)
                height = int(cap.get(active_cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                fps = float(cap.get(active_cv2.CAP_PROP_FPS) or 0.0)
                frame_count = float(cap.get(active_cv2.CAP_PROP_FRAME_COUNT) or 0.0)
                if fps > 0 and frame_count > 0:
                    duration = round(frame_count / fps, 2)
        except Exception:
            pass
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    if width == 0 or height == 0 or duration == 0.0:
        try:
            head = file_path.read_bytes()[:262144]
            if ext == ".gif":
                d2, w2, h2 = _extract_gif_metadata(head)
            elif ext in {".mp4", ".mov"}:
                d2, w2, h2 = _extract_mp4_metadata(head)
            else:
                d2, w2, h2 = (0.0, 0, 0)
            duration = d2 if duration == 0.0 and d2 > 0 else duration
            width = w2 if width == 0 and w2 > 0 else width
            height = h2 if height == 0 and h2 > 0 else height
        except Exception:
            pass

    if width > 0 and height > 0:
        orientation = "portrait" if height > width else ("landscape" if width > height else "square")
    else:
        orientation = "unknown"

    return {
        "duration_sec": float(duration),
        "width": int(width),
        "height": int(height),
        "orientation": orientation,
    }


def generate_thumbnail(
    *,
    video_path: Path,
    thumbnails_dir: Path,
    sha256: str,
    title: str,
    rarity: str,
    width: int,
    height: int,
    duration_sec: float,
    cv2_module: Any = None,
) -> Path:
    """Generate a thumbnail inside ``thumbnails_dir`` via OpenCV frame capture or clean SVG fallback."""
    ensure_directory(thumbnails_dir)
    active_cv2 = cv2_module if cv2_module is not None else cv2

    if active_cv2 is not None and video_path.suffix.lower() != ".gif":
        jpg_path = resolve_confined_path(thumbnails_dir, f"{sha256[:24]}.jpg")
        cap = None
        try:
            cap = active_cv2.VideoCapture(str(video_path))
            if cap is not None and cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    active_cv2.imwrite(str(jpg_path), frame)
                    if jpg_path.exists() and jpg_path.stat().st_size > 0:
                        return jpg_path
        except Exception:
            pass
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    svg_path = resolve_confined_path(thumbnails_dir, f"{sha256[:24]}.svg")
    accent = {"common": "#64748B", "rare": "#38BDF8", "epic": "#A855F7", "legendary": "#F59E0B"}.get(
        rarity.lower(), "#64748B"
    )
    res_label = f"{width}x{height}" if width > 0 and height > 0 else video_path.suffix.upper().lstrip(".")
    dur_label = f"{duration_sec:.1f}s" if duration_sec > 0 else "--"
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="180" viewBox="0 0 320 180">'
        '<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#0f172a"/><stop offset="100%" stop-color="#1e293b"/>'
        '</linearGradient></defs>'
        '<rect width="320" height="180" rx="12" fill="url(#bg)"/>'
        f'<rect x="0" y="0" width="320" height="5" fill="{accent}"/>'
        f'<circle cx="160" cy="82" r="24" fill="{accent}" fill-opacity="0.18" stroke="{accent}" stroke-width="2"/>'
        f'<polygon points="153,71 153,93 173,82" fill="{accent}"/>'
        f'<text x="160" y="132" text-anchor="middle" fill="#f8fafc" font-family="sans-serif" font-size="14" font-weight="600">{html.escape(title[:28])}</text>'
        f'<text x="160" y="154" text-anchor="middle" fill="#94a3b8" font-family="sans-serif" font-size="11">{html.escape(rarity.upper())} · {html.escape(res_label)} · {html.escape(dur_label)}</text>'
        "</svg>"
    )
    svg_path.write_text(svg, encoding="utf-8")
    return svg_path


class LibraryService:
    """Coordinates filesystem ``./memes``, ``library.json``, SQLite metadata, and MemeEngine."""

    def __init__(
        self,
        config: AppConfig,
        library_repo: LibraryRepository,
        meme_engine: Optional[MemeEngine] = None,
        event_bus: Optional[EventBus] = None,
        cv2_module: Any = None,
    ) -> None:
        self._config = config
        self._repo = library_repo
        self._meme_engine = meme_engine
        self._event_bus = event_bus
        self._cv2 = cv2_module
        self._logger = logging.getLogger("phoneguard.library")
        self._lock = threading.RLock()
        self._initial_scan_done = False

        ensure_directory(self._config.playback.memes_dir)
        ensure_directory(self._config.dashboard.thumbnails_dir)

    @property
    def memes_dir(self) -> Path:
        return Path(self._config.playback.memes_dir).resolve()

    @property
    def jackpot_dir(self) -> Path:
        return Path(self._config.playback.jackpot_dir).resolve()

    @property
    def thumbnails_dir(self) -> Path:
        return Path(self._config.dashboard.thumbnails_dir).resolve()

    def update_config(self, config: AppConfig) -> None:
        with self._lock:
            self._config = config
            ensure_directory(self._config.playback.memes_dir)
            ensure_directory(self._config.dashboard.thumbnails_dir)

    def _save_json_metadata(self, records: list[LibraryItemRecord]) -> None:
        meta_path = Path(self._config.meme_engine.metadata_file)
        ensure_directory(meta_path.parent)
        payload: dict[str, dict[str, Any]] = {}
        for rec in records:
            entry: dict[str, Any] = {
                "title": rec.title,
                "rarity": rec.rarity,
                "weight": rec.weight,
                "enabled": rec.enabled,
                "is_vertical": rec.orientation == "portrait",
                "tags": list(rec.tags),
            }
            if rec.volume_override is not None:
                entry["volume_override"] = rec.volume_override
            payload[rec.rel_path] = entry
        meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def _persist_and_sync(self) -> None:
        self._save_json_metadata(self._repo.list_all())
        if self._meme_engine is not None:
            self._meme_engine.reload_library()

    def _publish(self, event_name: str, payload: dict[str, Any]) -> None:
        if self._event_bus is not None:
            self._event_bus.publish(event_name, payload=payload, source="library")

    def _extract_and_thumb(self, file_path: Path, sha256: str, title: str, rarity: str) -> tuple[dict[str, Any], Path]:
        meta_info = extract_media_metadata(file_path, cv2_module=self._cv2)
        thumb_path = generate_thumbnail(
            video_path=file_path,
            thumbnails_dir=self.thumbnails_dir,
            sha256=sha256,
            title=title,
            rarity=rarity,
            width=meta_info["width"],
            height=meta_info["height"],
            duration_sec=meta_info["duration_sec"],
            cv2_module=self._cv2,
        )
        return meta_info, thumb_path

    def scan_and_sync(self) -> list[LibraryItemRecord]:
        """Scan ``./memes`` and ``./memes/jackpot``, synchronize SQLite metadata, and reload MemeEngine."""
        with self._lock:
            memes_root, jackpot_root = self.memes_dir, self.jackpot_dir
            extensions = {ext.lower() for ext in self._config.playback.supported_extensions}
            json_meta = _load_library_metadata(self._config.meme_engine.metadata_file)
            disabled_cfg = {entry.strip().lower() for entry in self._config.meme_engine.disabled_videos}

            active_rel_paths: set[str] = set()
            seen_resolved: set[Path] = set()

            for root in (memes_root, jackpot_root):
                if not root.exists():
                    continue
                for file_path in sorted(root.rglob("*")):
                    if not file_path.is_file() or file_path.suffix.lower() not in extensions:
                        continue
                    resolved = file_path.resolve()
                    if resolved in seen_resolved:
                        continue
                    seen_resolved.add(resolved)

                    try:
                        rel_path = resolved.relative_to(memes_root).as_posix()
                    except ValueError:
                        rel_path = file_path.name
                    active_rel_paths.add(rel_path)

                    existing = self._repo.get_by_rel_path(rel_path)
                    meta = json_meta.get(rel_path) or json_meta.get(file_path.name) or {}

                    digest = hashlib.sha256()
                    with resolved.open("rb") as handle:
                        for chunk in iter(lambda: handle.read(65536), b""):
                            digest.update(chunk)
                    sha256 = digest.hexdigest()

                    inferred_tier = _infer_tier_from_path(resolved, memes_root, jackpot_root).value
                    rarity = str(meta.get("rarity", existing.rarity if existing else inferred_tier)).lower()
                    if rarity not in _VALID_RARITIES:
                        rarity = inferred_tier
                    title = str(meta.get("title", existing.title if existing else file_path.stem))

                    if (
                        existing is not None
                        and existing.sha256 == sha256
                        and existing.thumbnail_path
                        and Path(existing.thumbnail_path).exists()
                    ):
                        meta_info = {
                            "duration_sec": existing.duration_sec,
                            "width": existing.width,
                            "height": existing.height,
                            "orientation": existing.orientation,
                        }
                        thumb_path = Path(existing.thumbnail_path)
                    else:
                        meta_info, thumb_path = self._extract_and_thumb(resolved, sha256, title, rarity)

                    cfg_disabled = file_path.name.lower() in disabled_cfg or rel_path.lower() in disabled_cfg
                    vol_override = meta.get("volume_override", existing.volume_override if existing else None)
                    raw_tags = meta.get("tags", list(existing.tags) if existing else [])

                    self._repo.upsert_item(
                        rel_path=rel_path,
                        title=title,
                        file_name=file_path.name,
                        sha256=sha256,
                        file_size=resolved.stat().st_size,
                        mime_type=SUPPORTED_MIME_BY_EXT.get(file_path.suffix.lower(), "application/octet-stream"),
                        duration_sec=meta_info["duration_sec"],
                        width=meta_info["width"],
                        height=meta_info["height"],
                        orientation=meta_info["orientation"],
                        rarity=rarity,
                        weight=float(meta.get("weight", existing.weight if existing else 1.0)),
                        enabled=bool(meta.get("enabled", existing.enabled if existing else True)) and not cfg_disabled,
                        volume_override=int(vol_override) if vol_override is not None else None,
                        tags=tuple(str(t).strip() for t in raw_tags if str(t).strip()),
                        thumbnail_path=str(thumb_path),
                    )

            self._repo.delete_missing_rel_paths(active_rel_paths)
            items = self._repo.list_all()
            self._initial_scan_done = True
            if self._meme_engine is not None:
                self._meme_engine.reload_library()

        self._publish("library.synced", {"count": len(items)})
        return items

    def list_items(self) -> list[dict[str, Any]]:
        if not self._initial_scan_done and not self._repo.list_all():
            self.scan_and_sync()
        return [self.serialize_item(item) for item in self._repo.list_all()]

    def serialize_item(self, item: LibraryItemRecord) -> dict[str, Any]:
        data = asdict(item)
        data["tags"] = list(item.tags)
        data["thumbnail_url"] = f"/media/thumb/{item.id}"
        data["stream_url"] = f"/media/meme/{item.id}"
        if self._config.dashboard.privacy_hide_paths:
            data["rel_path"] = item.file_name
            data["thumbnail_path"] = Path(item.thumbnail_path).name if item.thumbnail_path else ""
        return data

    def handle_upload(
        self,
        *,
        filename: str,
        data: bytes,
        rarity: Optional[str] = None,
        title: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Validate, store securely inside ``memes_dir``, extract metadata/thumbnail, and index."""
        max_bytes = int(self._config.dashboard.max_upload_mb) * 1024 * 1024
        if len(data) > max_bytes:
            raise LibrarySizeError(
                f"File '{filename}' exceeds the maximum allowed size of {self._config.dashboard.max_upload_mb} MB."
            )

        safe_name, ext = sanitize_upload_filename(filename, self._config.playback.supported_extensions)
        mime_type = validate_media_bytes(data, ext)
        sha256 = hashlib.sha256(data).hexdigest()

        with self._lock:
            existing_dup = self._repo.get_by_sha256(sha256)
            if existing_dup is not None:
                raise LibraryDuplicateError(
                    f"Duplicate video already exists as '{existing_dup.title}'.",
                    existing_item=existing_dup,
                )

            chosen_rarity = (rarity or "common").strip().lower()
            if chosen_rarity not in _VALID_RARITIES:
                chosen_rarity = "common"

            dest_path = resolve_confined_path(self.memes_dir, safe_name)
            counter = 1
            while dest_path.exists():
                dest_path = resolve_confined_path(self.memes_dir, f"{Path(safe_name).stem}_{counter}{ext}")
                counter += 1

            dest_path.write_bytes(data)
            try:
                final_title = (title or Path(safe_name).stem).strip() or Path(safe_name).stem
                meta_info, thumb_path = self._extract_and_thumb(dest_path, sha256, final_title, chosen_rarity)
            except Exception as exc:
                dest_path.unlink(missing_ok=True)
                raise LibraryValidationError(f"Uploaded file appears corrupt: {exc}") from exc

            rel_path = dest_path.resolve().relative_to(self.memes_dir).as_posix()
            clean_tags = tuple(str(t).strip() for t in (tags or []) if str(t).strip())
            record = self._repo.upsert_item(
                rel_path=rel_path,
                title=final_title,
                file_name=dest_path.name,
                sha256=sha256,
                file_size=len(data),
                mime_type=mime_type,
                duration_sec=meta_info["duration_sec"],
                width=meta_info["width"],
                height=meta_info["height"],
                orientation=meta_info["orientation"],
                rarity=chosen_rarity,
                weight=1.0,
                enabled=True,
                volume_override=None,
                tags=clean_tags,
                thumbnail_path=str(thumb_path),
            )
            self._persist_and_sync()

        self._publish("library.video_uploaded", {"id": record.id, "title": record.title, "rarity": record.rarity})
        return self.serialize_item(record)

    def update_video(self, video_id: int, updates: dict[str, Any]) -> Optional[dict[str, Any]]:
        rarity = updates.get("rarity")
        if rarity is not None:
            rarity = str(rarity).strip().lower()
            if rarity not in _VALID_RARITIES:
                raise LibraryValidationError("rarity must be common, rare, epic, or legendary.")

        title = updates.get("title")
        if title is not None:
            title = str(title).strip()
            if not title:
                raise LibraryValidationError("title must not be empty.")

        weight = updates.get("weight")
        if weight is not None:
            weight = float(weight)
            if weight <= 0:
                raise LibraryValidationError("weight must be > 0.")

        enabled = bool(updates["enabled"]) if updates.get("enabled") is not None else None

        volume_override = ...
        if "volume_override" in updates:
            raw_vol = updates["volume_override"]
            if raw_vol in (None, ""):
                volume_override = None
            else:
                v_int = int(raw_vol)
                if not (0 <= v_int <= 100):
                    raise LibraryValidationError("volume_override must be between 0 and 100.")
                volume_override = v_int

        tags = updates.get("tags")
        if tags is not None:
            if isinstance(tags, str):
                tags = [t.strip() for t in tags.split(",") if t.strip()]
            elif isinstance(tags, list):
                tags = [str(t).strip() for t in tags if str(t).strip()]
            else:
                raise LibraryValidationError("tags must be a list or comma-separated string.")

        with self._lock:
            updated = self._repo.update_fields(
                video_id,
                title=title,
                rarity=rarity,
                weight=weight,
                enabled=enabled,
                volume_override=volume_override,
                tags=tags,
            )
            if updated is None:
                return None
            self._persist_and_sync()

        self._publish("library.video_updated", {"id": updated.id, "title": updated.title, "rarity": updated.rarity})
        return self.serialize_item(updated)

    def delete_video(self, video_id: int) -> bool:
        with self._lock:
            item = self._repo.get_by_id(video_id)
            if item is None:
                return False
            try:
                resolve_confined_path(self.memes_dir, item.rel_path).unlink(missing_ok=True)
            except LibrarySecurityError:
                self._logger.warning("Skipped unsafe path unlink during delete: %s", item.rel_path)

            if item.thumbnail_path:
                try:
                    resolve_confined_path(self.thumbnails_dir, Path(item.thumbnail_path).name).unlink(missing_ok=True)
                except LibrarySecurityError:
                    pass

            deleted = self._repo.delete_by_id(video_id)
            self._persist_and_sync()

        if deleted:
            self._publish("library.video_deleted", {"id": video_id, "title": item.title})
        return deleted

    def auto_assign_rarity(self, video_ids: Optional[list[int]] = None) -> list[dict[str, Any]]:
        """Auto-assign balanced rarity tiers based on path, duration, and weight distribution."""
        with self._lock:
            targets = [i for i in self._repo.list_all() if video_ids is None or i.id in video_ids]
            updated_records: list[LibraryItemRecord] = []

            for idx, item in enumerate(sorted(targets, key=lambda x: x.id)):
                rel_lower = item.rel_path.lower()
                if "jackpot" in rel_lower or "legendary" in rel_lower:
                    tier = RarityTier.LEGENDARY.value
                elif item.duration_sec >= 25.0 or item.weight >= 3.0 or (idx % 10 == 9):
                    tier = RarityTier.EPIC.value
                elif item.orientation == "portrait" or item.weight >= 1.5 or (idx % 4 == 2):
                    tier = RarityTier.RARE.value
                else:
                    tier = RarityTier.COMMON.value
                rec = self._repo.update_fields(item.id, rarity=tier)
                if rec is not None:
                    updated_records.append(rec)

            self._persist_and_sync()

        return [self.serialize_item(r) for r in updated_records]

    def bulk_action(self, video_ids: list[int], action: str, rarity: Optional[str] = None) -> int:
        action_norm = action.strip().lower()
        if action_norm == "auto_rarity":
            return len(self.auto_assign_rarity(video_ids=video_ids))
        patch_map: dict[str, dict[str, Any]] = {
            "enable": {"enabled": True},
            "disable": {"enabled": False},
            "set_rarity": {"rarity": rarity or "common"},
        }
        if action_norm not in patch_map and action_norm != "delete":
            raise LibraryValidationError(f"Unsupported bulk action '{action}'.")
        affected = 0
        for vid in video_ids:
            ok = self.delete_video(int(vid)) if action_norm == "delete" else (
                self.update_video(int(vid), patch_map[action_norm]) is not None
            )
            if ok:
                affected += 1
        return affected

    def get_media_file(self, video_id: int) -> Optional[tuple[Path, str]]:
        item = self._repo.get_by_id(video_id)
        if item is None:
            return None
        path = resolve_confined_path(self.memes_dir, item.rel_path)
        return (path, item.mime_type or "application/octet-stream") if path.is_file() else None

    def get_thumbnail_file(self, video_id: int) -> Optional[tuple[Path, str]]:
        item = self._repo.get_by_id(video_id)
        if item is None or not item.thumbnail_path:
            return None
        path = resolve_confined_path(self.thumbnails_dir, Path(item.thumbnail_path).name)
        if not path.is_file():
            return None
        return path, ("image/svg+xml" if path.suffix.lower() == ".svg" else "image/jpeg")


class MemesDirectoryWatcher:
    """Polls ``memes_dir`` and ``jackpot_dir`` for new or removed files and triggers sync."""

    def __init__(self, library_service: LibraryService, interval_sec: float = 2.0) -> None:
        self._service = library_service
        self._interval = max(0.5, float(interval_sec))
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_snapshot: Optional[tuple[tuple[str, int, int], ...]] = None

    def _snapshot(self) -> tuple[tuple[str, int, int], ...]:
        root = self._service.memes_dir
        if not root.exists():
            return ()
        entries: list[tuple[str, int, int]] = []
        for p in sorted(root.rglob("*")):
            if p.is_file():
                try:
                    st = p.stat()
                    entries.append((p.relative_to(root).as_posix(), st.st_size, int(st.st_mtime_ns)))
                except OSError:
                    continue
        return tuple(entries)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._last_snapshot = self._snapshot()
        self._thread = threading.Thread(target=self._loop, name="MemesWatcher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self._thread = None

    def apply_config(self, interval_sec: float, enabled: bool = True) -> None:
        self._interval = max(0.5, float(interval_sec))
        if not enabled:
            self.stop()
        elif self._thread is None or not self._thread.is_alive():
            self.start()

    def _loop(self) -> None:
        while not self._stop_event.wait(timeout=self._interval):
            snap = self._snapshot()
            if snap != self._last_snapshot:
                self._last_snapshot = snap
                try:
                    self._service.scan_and_sync()
                except Exception:
                    pass
