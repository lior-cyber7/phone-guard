"""Reaction history event recorder, search/filtering, CSV export, and real statistics."""

from __future__ import annotations

import csv
import io
import json
import logging
from typing import Any, Callable, Optional

from phoneguard.database import LibraryRepository, ReactionHistoryRecord, ReactionHistoryRepository
from phoneguard.event_bus import Event, EventBus


def _csv_safe_cell(value: Any) -> str:
    text = "" if value is None else str(value)
    return "'" + text if text and text[0] in ("=", "+", "-", "@", "\t", "\r") else text


class HistoryAndStatsService:
    """Subscribes to internal EventBus events to persist reaction history and compute stats."""

    def __init__(
        self,
        history_repo: ReactionHistoryRepository,
        library_repo: Optional[LibraryRepository] = None,
        event_bus: Optional[EventBus] = None,
        session_id: Optional[int] = None,
    ) -> None:
        self._history_repo = history_repo
        self._library_repo = library_repo
        self._session_id = session_id
        self._logger = logging.getLogger("phoneguard.history")
        self._unsubs: list[Callable[[], None]] = []

        if event_bus is not None:
            subscriptions = (
                ("detection.phone_confirmed", self._on_phone_confirmed),
                ("playback.started", self._on_playback_started),
                ("gesture.recognized", self._on_gesture),
                ("head_pose.looking_down", self._on_head_pose),
                ("head_pose.looking_away", self._on_head_pose),
                ("head_pose.looking_forward", self._on_head_pose),
                ("focus.started", self._on_focus_event),
                ("focus.round_completed", self._on_focus_event),
                ("focus.phone_interruption", self._on_focus_event),
                ("focus.stopped", self._on_focus_event),
                ("achievement.unlocked", self._on_achievement_unlocked),
            )
            self._unsubs = [event_bus.subscribe(ev, fn) for ev, fn in subscriptions]

    def shutdown(self) -> None:
        for unsub in self._unsubs:
            try:
                unsub()
            except Exception:
                pass
        self._unsubs.clear()

    def _record(
        self,
        *,
        event_type: str,
        meme_title: Optional[str] = None,
        rarity: Optional[str] = None,
        play_count: Optional[int] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        try:
            self._history_repo.record_event(
                session_id=self._session_id,
                event_type=event_type,
                meme_title=meme_title,
                rarity=rarity,
                play_count=play_count,
                details=details,
            )
        except Exception:
            self._logger.exception("Failed to persist reaction history event '%s'.", event_type)

    def _on_phone_confirmed(self, event: Event) -> None:
        self._record(
            event_type="phone_detected",
            details={k: event.payload.get(k) for k in ("confidence", "strategy", "frame_id")},
        )

    def _on_playback_started(self, event: Event) -> None:
        names = event.payload.get("names") or []
        paths = event.payload.get("paths") or []
        rarity = str(event.payload.get("rarity", "common")).lower()
        primary_name = str(names[0]) if names else ""
        updated_play_count: Optional[int] = None

        if self._library_repo is not None and primary_name:
            for idx, item_name in enumerate(names):
                item_path = str(paths[idx]) if idx < len(paths) else None
                rec = self._library_repo.increment_play(str(item_name), file_path=item_path)
                if rec is not None and updated_play_count is None:
                    updated_play_count = rec.play_count

        self._record(
            event_type="meme_played",
            meme_title=primary_name or None,
            rarity=rarity,
            play_count=updated_play_count,
            details={
                "names": names,
                "backend": event.payload.get("backend"),
                "mode": event.payload.get("mode"),
                "is_legendary": bool(event.payload.get("is_legendary")),
            },
        )

    def _on_gesture(self, event: Event) -> None:
        self._record(
            event_type="gesture",
            details={"gesture": event.payload.get("gesture"), "held_sec": event.payload.get("held_sec")},
        )

    def _on_head_pose(self, event: Event) -> None:
        self._record(
            event_type="head_pose",
            details={
                "event_name": event.name,
                **{k: event.payload.get(k) for k in ("direction", "yaw", "pitch")},
            },
        )

    def _on_focus_event(self, event: Event) -> None:
        self._record(event_type="focus", details={"focus_event": event.name, **event.payload})

    def _on_achievement_unlocked(self, event: Event) -> None:
        self._record(
            event_type="achievement",
            meme_title=str(event.payload.get("title_en") or ""),
            details={k: event.payload.get(k) for k in ("achievement_id", "title_en", "title_ar")},
        )

    @staticmethod
    def serialize_record(rec: ReactionHistoryRecord) -> dict[str, Any]:
        return {
            "id": rec.id,
            "session_id": rec.session_id,
            "event_type": rec.event_type,
            "meme_title": rec.meme_title,
            "rarity": rec.rarity,
            "play_count": rec.play_count,
            "details": rec.details,
            "created_at": rec.created_at,
        }

    def query(
        self,
        *,
        search: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        rarity: Optional[str] = None,
        event_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        filters = dict(search=search, date_from=date_from, date_to=date_to, rarity=rarity, event_type=event_type)
        rows = self._history_repo.query_history(**filters, limit=limit, offset=offset)
        total = self._history_repo.count_history(**filters)
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "items": [self.serialize_record(r) for r in rows],
        }

    def export_csv(
        self,
        *,
        search: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        rarity: Optional[str] = None,
        event_type: Optional[str] = None,
    ) -> str:
        rows = self._history_repo.query_history(
            search=search, date_from=date_from, date_to=date_to, rarity=rarity, event_type=event_type, limit=10000, offset=0
        )
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["id", "timestamp", "event_type", "meme_title", "rarity", "play_count", "details"])
        for row in rows:
            writer.writerow(
                [
                    row.id,
                    _csv_safe_cell(row.created_at),
                    _csv_safe_cell(row.event_type),
                    _csv_safe_cell(row.meme_title or ""),
                    _csv_safe_cell(row.rarity or ""),
                    "" if row.play_count is None else row.play_count,
                    _csv_safe_cell(json.dumps(row.details, ensure_ascii=False)),
                ]
            )
        return buf.getvalue()

    def clear_history(self, confirm: bool = False) -> int:
        if not confirm:
            raise ValueError("Confirmation is required to clear reaction history.")
        return self._history_repo.clear_history()

    def get_statistics(self) -> dict[str, Any]:
        return self._history_repo.compute_stats_summary()
