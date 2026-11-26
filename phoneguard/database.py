"""SQLite connection management, schema initialization, and repository layer."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import sqlite3
import threading
from typing import Any, Iterator, Optional

from phoneguard.config import DatabaseConfig, ensure_directory, utc_now_iso

SCHEMA_VERSION = 2

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS app_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    status TEXT NOT NULL,
    config_snapshot TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS detection_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.0,
    state TEXT NOT NULL,
    details TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES app_sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS meme_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    meme_name TEXT NOT NULL,
    file_path TEXT NOT NULL DEFAULT '',
    rarity TEXT NOT NULL DEFAULT 'common',
    weight REAL NOT NULL DEFAULT 1.0,
    is_jackpot INTEGER NOT NULL DEFAULT 0,
    playback_mode TEXT NOT NULL,
    backend TEXT NOT NULL DEFAULT 'unknown',
    played_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES app_sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS meme_library_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rel_path TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    file_name TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    file_size INTEGER NOT NULL DEFAULT 0,
    mime_type TEXT NOT NULL DEFAULT '',
    duration_sec REAL NOT NULL DEFAULT 0.0,
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    orientation TEXT NOT NULL DEFAULT 'unknown',
    rarity TEXT NOT NULL DEFAULT 'common',
    weight REAL NOT NULL DEFAULT 1.0,
    enabled INTEGER NOT NULL DEFAULT 1,
    volume_override INTEGER,
    tags TEXT NOT NULL DEFAULT '[]',
    thumbnail_path TEXT NOT NULL DEFAULT '',
    play_count INTEGER NOT NULL DEFAULT 0,
    last_played_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_library_sha256 ON meme_library_items(sha256);

CREATE TABLE IF NOT EXISTS focus_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    mode TEXT NOT NULL,
    planned_duration_sec INTEGER NOT NULL,
    actual_duration_sec INTEGER NOT NULL DEFAULT 0,
    round_number INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL,
    phone_interruptions INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS achievements_unlocked (
    achievement_id TEXT PRIMARY KEY,
    title_en TEXT NOT NULL,
    title_ar TEXT NOT NULL,
    description_en TEXT NOT NULL,
    description_ar TEXT NOT NULL,
    category TEXT NOT NULL,
    icon TEXT NOT NULL,
    unlocked_at TEXT NOT NULL,
    details TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS reaction_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER,
    event_type TEXT NOT NULL,
    meme_title TEXT,
    rarity TEXT,
    play_count INTEGER,
    details TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_reaction_history_created ON reaction_history(created_at);
CREATE INDEX IF NOT EXISTS idx_reaction_history_type ON reaction_history(event_type);
"""


@dataclass(frozen=True)
class SessionRecord:
    id: int
    started_at: str
    ended_at: Optional[str]
    status: str
    config_snapshot: str


@dataclass(frozen=True)
class EventLogRecord:
    id: int
    session_id: int
    event_type: str
    confidence: float
    state: str
    details: dict[str, Any]
    created_at: str


@dataclass(frozen=True)
class MemeHistoryRecord:
    id: int
    session_id: int
    meme_name: str
    file_path: str
    rarity: str
    weight: float
    is_jackpot: bool
    playback_mode: str
    backend: str
    played_at: str


@dataclass(frozen=True)
class LibraryItemRecord:
    id: int
    rel_path: str
    title: str
    file_name: str
    sha256: str
    file_size: int
    mime_type: str
    duration_sec: float
    width: int
    height: int
    orientation: str
    rarity: str
    weight: float
    enabled: bool
    volume_override: Optional[int]
    tags: tuple[str, ...]
    thumbnail_path: str
    play_count: int
    last_played_at: Optional[str]
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class FocusSessionRecord:
    id: int
    started_at: str
    ended_at: Optional[str]
    mode: str
    planned_duration_sec: int
    actual_duration_sec: int
    round_number: int
    status: str
    phone_interruptions: int


@dataclass(frozen=True)
class UnlockedAchievementRecord:
    achievement_id: str
    title_en: str
    title_ar: str
    description_en: str
    description_ar: str
    category: str
    icon: str
    unlocked_at: str
    details: dict[str, Any]


@dataclass(frozen=True)
class ReactionHistoryRecord:
    id: int
    session_id: Optional[int]
    event_type: str
    meme_title: Optional[str]
    rarity: Optional[str]
    play_count: Optional[int]
    details: dict[str, Any]
    created_at: str


class DatabaseManager:
    """Manages SQLite connections, transactions, schema setup, and clean teardown."""

    def __init__(self, config: DatabaseConfig) -> None:
        self._config = config
        self._db_path = config.path
        self._lock = threading.RLock()
        self._connections: list[sqlite3.Connection] = []
        self._thread_local = threading.local()
        self._closed = False
        self._logger = logging.getLogger("phoneguard.database")

    @property
    def db_path(self) -> str:
        return self._db_path

    def initialize(self) -> None:
        """Ensure parent directory exists and initialize database tables."""
        if self._db_path != ":memory:":
            ensure_directory(Path(self._db_path).parent)

        with self.transaction() as conn:
            conn.executescript(SCHEMA_SQL)
            existing_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(meme_history)").fetchall()}
            migrations = {
                "file_path": "ALTER TABLE meme_history ADD COLUMN file_path TEXT NOT NULL DEFAULT ''",
                "rarity": "ALTER TABLE meme_history ADD COLUMN rarity TEXT NOT NULL DEFAULT 'common'",
                "weight": "ALTER TABLE meme_history ADD COLUMN weight REAL NOT NULL DEFAULT 1.0",
                "backend": "ALTER TABLE meme_history ADD COLUMN backend TEXT NOT NULL DEFAULT 'unknown'",
            }
            for col_name, ddl in migrations.items():
                if col_name not in existing_cols:
                    conn.execute(ddl)
            conn.execute(
                """
                INSERT INTO app_settings (key, value, updated_at)
                VALUES ('schema_version', ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (str(SCHEMA_VERSION), utc_now_iso()),
            )
        self._logger.info("SQLite database initialized at %s (schema v%d)", self._db_path, SCHEMA_VERSION)

    def get_connection(self) -> sqlite3.Connection:
        """Return a thread-local SQLite connection configured with row factory and pragmas."""
        with self._lock:
            if self._closed:
                raise RuntimeError("DatabaseManager is closed.")
            conn: Optional[sqlite3.Connection] = getattr(self._thread_local, "conn", None)
            if conn is None:
                conn = sqlite3.connect(self._db_path, check_same_thread=False, timeout=10.0)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA foreign_keys = ON;")
                if self._config.wal_mode and self._db_path != ":memory:":
                    conn.execute("PRAGMA journal_mode = WAL;")
                self._thread_local.conn = conn
                self._connections.append(conn)
            return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Context manager that commits on success and rolls back on exception."""
        conn = self.get_connection()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def close(self) -> None:
        """Close all tracked SQLite connections cleanly."""
        with self._lock:
            self._closed = True
            for conn in self._connections:
                try:
                    conn.close()
                except Exception:
                    pass
            self._connections.clear()
            if hasattr(self._thread_local, "conn"):
                delattr(self._thread_local, "conn")
        self._logger.info("SQLite connections closed.")


class _BaseRepository:
    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def _one(self, sql: str, params: tuple[Any, ...] = ()) -> Optional[sqlite3.Row]:
        return self._db.get_connection().execute(sql, params).fetchone()

    def _all(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        return self._db.get_connection().execute(sql, params).fetchall()

    def _scalar(self, sql: str, params: tuple[Any, ...] = (), default: int = 0) -> int:
        row = self._one(sql, params)
        return int(row[0]) if row is not None and row[0] is not None else default


def _opt_str(val: Any) -> Optional[str]:
    return str(val) if val is not None else None


class SessionRepository(_BaseRepository):
    """Repository for application lifecycle sessions in ``app_sessions``."""

    @staticmethod
    def _row(r: sqlite3.Row) -> SessionRecord:
        return SessionRecord(int(r["id"]), str(r["started_at"]), _opt_str(r["ended_at"]), str(r["status"]), str(r["config_snapshot"]))

    def create_session(self, config_snapshot: dict[str, Any]) -> SessionRecord:
        started_at = utc_now_iso()
        snapshot_json = json.dumps(config_snapshot, ensure_ascii=False)
        with self._db.transaction() as conn:
            cur = conn.execute(
                "INSERT INTO app_sessions (started_at, ended_at, status, config_snapshot) VALUES (?, NULL, 'running', ?)",
                (started_at, snapshot_json),
            )
            return SessionRecord(int(cur.lastrowid), started_at, None, "running", snapshot_json)

    def end_session(self, session_id: int, status: str = "stopped") -> bool:
        with self._db.transaction() as conn:
            cur = conn.execute(
                "UPDATE app_sessions SET ended_at = ?, status = ? WHERE id = ?",
                (utc_now_iso(), status, session_id),
            )
            return cur.rowcount > 0

    def get_session(self, session_id: int) -> Optional[SessionRecord]:
        row = self._one("SELECT id, started_at, ended_at, status, config_snapshot FROM app_sessions WHERE id = ?", (session_id,))
        return self._row(row) if row is not None else None

    def list_recent_sessions(self, limit: int = 10) -> list[SessionRecord]:
        rows = self._all("SELECT id, started_at, ended_at, status, config_snapshot FROM app_sessions ORDER BY id DESC LIMIT ?", (max(1, limit),))
        return [self._row(r) for r in rows]


class EventLogRepository(_BaseRepository):
    """Repository for foundation event records in ``detection_events``."""

    def record_event(
        self,
        session_id: int,
        event_type: str,
        state: str,
        confidence: float = 0.0,
        details: Optional[dict[str, Any]] = None,
    ) -> int:
        with self._db.transaction() as conn:
            cur = conn.execute(
                "INSERT INTO detection_events (session_id, event_type, confidence, state, details, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, event_type, float(confidence), state, json.dumps(details or {}, ensure_ascii=False), utc_now_iso()),
            )
            return int(cur.lastrowid)

    def list_events_by_session(self, session_id: int, limit: int = 100) -> list[EventLogRecord]:
        rows = self._all(
            "SELECT id, session_id, event_type, confidence, state, details, created_at FROM detection_events WHERE session_id = ? ORDER BY id ASC LIMIT ?",
            (session_id, max(1, limit)),
        )
        return [
            EventLogRecord(int(r["id"]), int(r["session_id"]), str(r["event_type"]), float(r["confidence"]), str(r["state"]), json.loads(str(r["details"])), str(r["created_at"]))
            for r in rows
        ]

    def count_events(self, session_id: Optional[int] = None) -> int:
        if session_id is not None:
            return self._scalar("SELECT COUNT(*) FROM detection_events WHERE session_id = ?", (session_id,))
        return self._scalar("SELECT COUNT(*) FROM detection_events")


class SettingsRepository(_BaseRepository):
    """Key-value persistence repository for ``app_settings``."""

    def set_value(self, key: str, value: str) -> None:
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, value, utc_now_iso()),
            )

    def get_value(self, key: str, default: Optional[str] = None) -> Optional[str]:
        row = self._one("SELECT value FROM app_settings WHERE key = ?", (key,))
        return str(row["value"]) if row is not None else default


class MemeHistoryRepository(_BaseRepository):
    """Repository for recording and querying played memes in ``meme_history``."""

    def record_play(
        self,
        session_id: int,
        meme_name: str,
        playback_mode: str,
        rarity: str = "common",
        file_path: str = "",
        weight: float = 1.0,
        is_jackpot: bool = False,
        backend: str = "unknown",
    ) -> int:
        with self._db.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO meme_history (session_id, meme_name, file_path, rarity, weight, is_jackpot, playback_mode, backend, played_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, meme_name, file_path, rarity, float(weight), 1 if is_jackpot else 0, playback_mode, backend, utc_now_iso()),
            )
            return int(cur.lastrowid)

    def list_recent(self, limit: int = 20, session_id: Optional[int] = None) -> list[MemeHistoryRecord]:
        where = "WHERE session_id = ?" if session_id is not None else ""
        params = (session_id, max(1, limit)) if session_id is not None else (max(1, limit),)
        rows = self._all(
            f"SELECT id, session_id, meme_name, file_path, rarity, weight, is_jackpot, playback_mode, backend, played_at FROM meme_history {where} ORDER BY id DESC LIMIT ?",
            params,
        )
        return [
            MemeHistoryRecord(
                int(r["id"]), int(r["session_id"]), str(r["meme_name"]), str(r["file_path"]),
                str(r["rarity"]), float(r["weight"]), bool(r["is_jackpot"]), str(r["playback_mode"]),
                str(r["backend"]), str(r["played_at"]),
            )
            for r in rows
        ]

    def count_plays(self, session_id: Optional[int] = None) -> int:
        if session_id is not None:
            return self._scalar("SELECT COUNT(*) FROM meme_history WHERE session_id = ?", (session_id,))
        return self._scalar("SELECT COUNT(*) FROM meme_history")


class LibraryRepository(_BaseRepository):
    """Repository for meme video metadata, thumbnails, and play counts in ``meme_library_items``."""

    @staticmethod
    def _row_to_record(r: sqlite3.Row) -> LibraryItemRecord:
        raw_tags = json.loads(str(r["tags"] or "[]"))
        tags = tuple(str(t) for t in raw_tags) if isinstance(raw_tags, list) else ()
        return LibraryItemRecord(
            id=int(r["id"]),
            rel_path=str(r["rel_path"]),
            title=str(r["title"]),
            file_name=str(r["file_name"]),
            sha256=str(r["sha256"]),
            file_size=int(r["file_size"]),
            mime_type=str(r["mime_type"]),
            duration_sec=float(r["duration_sec"]),
            width=int(r["width"]),
            height=int(r["height"]),
            orientation=str(r["orientation"]),
            rarity=str(r["rarity"]),
            weight=float(r["weight"]),
            enabled=bool(r["enabled"]),
            volume_override=int(r["volume_override"]) if r["volume_override"] is not None else None,
            tags=tags,
            thumbnail_path=str(r["thumbnail_path"]),
            play_count=int(r["play_count"]),
            last_played_at=_opt_str(r["last_played_at"]),
            created_at=str(r["created_at"]),
            updated_at=str(r["updated_at"]),
        )

    def upsert_item(
        self,
        rel_path: str,
        title: str,
        file_name: str,
        sha256: str,
        file_size: int,
        mime_type: str,
        duration_sec: float,
        width: int,
        height: int,
        orientation: str,
        rarity: str,
        weight: float,
        enabled: bool,
        volume_override: Optional[int],
        tags: tuple[str, ...] | list[str],
        thumbnail_path: str,
    ) -> LibraryItemRecord:
        now = utc_now_iso()
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO meme_library_items (
                    rel_path, title, file_name, sha256, file_size, mime_type,
                    duration_sec, width, height, orientation, rarity, weight,
                    enabled, volume_override, tags, thumbnail_path,
                    play_count, last_played_at, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?, ?)
                ON CONFLICT(rel_path) DO UPDATE SET
                    file_name = excluded.file_name, sha256 = excluded.sha256,
                    file_size = excluded.file_size, mime_type = excluded.mime_type,
                    duration_sec = excluded.duration_sec, width = excluded.width,
                    height = excluded.height, orientation = excluded.orientation,
                    thumbnail_path = excluded.thumbnail_path, updated_at = excluded.updated_at
                """,
                (
                    rel_path, title, file_name, sha256, int(file_size), mime_type,
                    float(duration_sec), int(width), int(height), orientation, rarity, float(weight),
                    1 if enabled else 0, volume_override, json.dumps(list(tags), ensure_ascii=False),
                    thumbnail_path, now, now,
                ),
            )
            row = conn.execute("SELECT * FROM meme_library_items WHERE rel_path = ?", (rel_path,)).fetchone()
            assert row is not None
            return self._row_to_record(row)

    def get_by_id(self, item_id: int) -> Optional[LibraryItemRecord]:
        row = self._one("SELECT * FROM meme_library_items WHERE id = ?", (int(item_id),))
        return self._row_to_record(row) if row is not None else None

    def get_by_rel_path(self, rel_path: str) -> Optional[LibraryItemRecord]:
        row = self._one("SELECT * FROM meme_library_items WHERE rel_path = ?", (rel_path,))
        return self._row_to_record(row) if row is not None else None

    def get_by_sha256(self, sha256: str) -> Optional[LibraryItemRecord]:
        row = self._one("SELECT * FROM meme_library_items WHERE sha256 = ?", (sha256,))
        return self._row_to_record(row) if row is not None else None

    def list_all(self) -> list[LibraryItemRecord]:
        return [self._row_to_record(r) for r in self._all("SELECT * FROM meme_library_items ORDER BY id DESC")]

    def update_fields(
        self,
        item_id: int,
        *,
        title: Optional[str] = None,
        rarity: Optional[str] = None,
        weight: Optional[float] = None,
        enabled: Optional[bool] = None,
        volume_override: Any = ...,
        tags: Optional[list[str] | tuple[str, ...]] = None,
        thumbnail_path: Optional[str] = None,
    ) -> Optional[LibraryItemRecord]:
        fields_map: dict[str, Any] = {}
        if title is not None:
            fields_map["title"] = title
        if rarity is not None:
            fields_map["rarity"] = rarity
        if weight is not None:
            fields_map["weight"] = max(0.01, float(weight))
        if enabled is not None:
            fields_map["enabled"] = 1 if enabled else 0
        if volume_override is not ...:
            fields_map["volume_override"] = None if volume_override is None else max(0, min(100, int(volume_override)))
        if tags is not None:
            fields_map["tags"] = json.dumps(list(tags), ensure_ascii=False)
        if thumbnail_path is not None:
            fields_map["thumbnail_path"] = thumbnail_path

        if not fields_map:
            return self.get_by_id(item_id)

        fields_map["updated_at"] = utc_now_iso()
        set_sql = ", ".join(f"{col} = ?" for col in fields_map)
        with self._db.transaction() as conn:
            conn.execute(f"UPDATE meme_library_items SET {set_sql} WHERE id = ?", (*fields_map.values(), int(item_id)))
            row = conn.execute("SELECT * FROM meme_library_items WHERE id = ?", (int(item_id),)).fetchone()
            return self._row_to_record(row) if row is not None else None

    def increment_play(self, file_name_or_rel_path: str, file_path: Optional[str] = None) -> Optional[LibraryItemRecord]:
        now = utc_now_iso()
        with self._db.transaction() as conn:
            row = None
            if file_path:
                norm_posix = Path(file_path).as_posix()
                for cand in conn.execute("SELECT id, rel_path FROM meme_library_items").fetchall():
                    rel = str(cand["rel_path"])
                    if norm_posix == rel or norm_posix.endswith("/" + rel):
                        row = cand
                        break
            if row is None:
                row = conn.execute("SELECT id FROM meme_library_items WHERE rel_path = ? LIMIT 1", (file_name_or_rel_path,)).fetchone()
            if row is None:
                row = conn.execute("SELECT id FROM meme_library_items WHERE file_name = ? LIMIT 1", (file_name_or_rel_path,)).fetchone()
            if row is None:
                return None
            item_id = int(row["id"])
            conn.execute(
                "UPDATE meme_library_items SET play_count = play_count + 1, last_played_at = ?, updated_at = ? WHERE id = ?",
                (now, now, item_id),
            )
            updated = conn.execute("SELECT * FROM meme_library_items WHERE id = ?", (item_id,)).fetchone()
            return self._row_to_record(updated) if updated is not None else None

    def delete_by_id(self, item_id: int) -> bool:
        with self._db.transaction() as conn:
            return conn.execute("DELETE FROM meme_library_items WHERE id = ?", (int(item_id),)).rowcount > 0

    def delete_missing_rel_paths(self, active_rel_paths: set[str]) -> int:
        with self._db.transaction() as conn:
            rows = conn.execute("SELECT id, rel_path FROM meme_library_items").fetchall()
            to_delete = [int(r["id"]) for r in rows if str(r["rel_path"]) not in active_rel_paths]
            if to_delete:
                conn.executemany("DELETE FROM meme_library_items WHERE id = ?", [(i,) for i in to_delete])
            return len(to_delete)


class FocusRepository(_BaseRepository):
    """Repository for Pomodoro focus and break session history in ``focus_sessions``."""

    @staticmethod
    def _row_to_record(r: sqlite3.Row) -> FocusSessionRecord:
        return FocusSessionRecord(
            int(r["id"]), str(r["started_at"]), _opt_str(r["ended_at"]), str(r["mode"]),
            int(r["planned_duration_sec"]), int(r["actual_duration_sec"]), int(r["round_number"]),
            str(r["status"]), int(r["phone_interruptions"]),
        )

    def create_session(
        self,
        mode: str,
        planned_duration_sec: int,
        round_number: int = 1,
        started_at: Optional[str] = None,
    ) -> FocusSessionRecord:
        with self._db.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO focus_sessions (started_at, ended_at, mode, planned_duration_sec, actual_duration_sec, round_number, status, phone_interruptions)
                VALUES (?, NULL, ?, ?, 0, ?, 'running', 0)
                """,
                (started_at or utc_now_iso(), mode, int(planned_duration_sec), int(round_number)),
            )
            row = conn.execute("SELECT * FROM focus_sessions WHERE id = ?", (int(cur.lastrowid),)).fetchone()
            assert row is not None
            return self._row_to_record(row)

    def finish_session(
        self,
        session_id: int,
        status: str,
        actual_duration_sec: int,
        phone_interruptions: int,
        ended_at: Optional[str] = None,
    ) -> Optional[FocusSessionRecord]:
        with self._db.transaction() as conn:
            conn.execute(
                "UPDATE focus_sessions SET ended_at = ?, status = ?, actual_duration_sec = ?, phone_interruptions = ? WHERE id = ?",
                (ended_at or utc_now_iso(), status, max(0, int(actual_duration_sec)), max(0, int(phone_interruptions)), int(session_id)),
            )
            row = conn.execute("SELECT * FROM focus_sessions WHERE id = ?", (int(session_id),)).fetchone()
            return self._row_to_record(row) if row is not None else None

    def increment_interruptions(self, session_id: int) -> None:
        with self._db.transaction() as conn:
            conn.execute("UPDATE focus_sessions SET phone_interruptions = phone_interruptions + 1 WHERE id = ?", (int(session_id),))

    def list_recent(self, limit: int = 50) -> list[FocusSessionRecord]:
        return [self._row_to_record(r) for r in self._all("SELECT * FROM focus_sessions ORDER BY id DESC LIMIT ?", (max(1, int(limit)),))]


class AchievementRepository(_BaseRepository):
    """Repository for unlocked achievements in ``achievements_unlocked``."""

    @staticmethod
    def _row_to_record(r: sqlite3.Row) -> UnlockedAchievementRecord:
        return UnlockedAchievementRecord(
            str(r["achievement_id"]), str(r["title_en"]), str(r["title_ar"]),
            str(r["description_en"]), str(r["description_ar"]), str(r["category"]),
            str(r["icon"]), str(r["unlocked_at"]), json.loads(str(r["details"] or "{}")),
        )

    def unlock_once(
        self,
        *,
        achievement_id: str,
        title_en: str,
        title_ar: str,
        description_en: str,
        description_ar: str,
        category: str,
        icon: str,
        details: Optional[dict[str, Any]] = None,
        unlocked_at: Optional[str] = None,
    ) -> tuple[UnlockedAchievementRecord, bool]:
        """Atomically insert an achievement if not already unlocked. Returns (record, newly_unlocked)."""
        with self._db.transaction() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO achievements_unlocked (
                    achievement_id, title_en, title_ar, description_en, description_ar, category, icon, unlocked_at, details
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    achievement_id, title_en, title_ar, description_en, description_ar,
                    category, icon, unlocked_at or utc_now_iso(), json.dumps(details or {}, ensure_ascii=False),
                ),
            )
            row = conn.execute("SELECT * FROM achievements_unlocked WHERE achievement_id = ?", (achievement_id,)).fetchone()
            assert row is not None
            return self._row_to_record(row), cur.rowcount > 0

    def is_unlocked(self, achievement_id: str) -> bool:
        return self._one("SELECT 1 FROM achievements_unlocked WHERE achievement_id = ?", (achievement_id,)) is not None

    def list_unlocked(self) -> list[UnlockedAchievementRecord]:
        rows = self._all("SELECT * FROM achievements_unlocked ORDER BY unlocked_at DESC, achievement_id ASC")
        return [self._row_to_record(r) for r in rows]


class ReactionHistoryRepository(_BaseRepository):
    """Repository for searchable reaction history and aggregated statistics."""

    @staticmethod
    def _row_to_record(r: sqlite3.Row) -> ReactionHistoryRecord:
        return ReactionHistoryRecord(
            id=int(r["id"]),
            session_id=int(r["session_id"]) if r["session_id"] is not None else None,
            event_type=str(r["event_type"]),
            meme_title=_opt_str(r["meme_title"]),
            rarity=_opt_str(r["rarity"]),
            play_count=int(r["play_count"]) if r["play_count"] is not None else None,
            details=json.loads(str(r["details"] or "{}")),
            created_at=str(r["created_at"]),
        )

    def record_event(
        self,
        *,
        event_type: str,
        session_id: Optional[int] = None,
        meme_title: Optional[str] = None,
        rarity: Optional[str] = None,
        play_count: Optional[int] = None,
        details: Optional[dict[str, Any]] = None,
        created_at: Optional[str] = None,
    ) -> int:
        with self._db.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO reaction_history (session_id, event_type, meme_title, rarity, play_count, details, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id, event_type, meme_title, rarity, play_count,
                    json.dumps(details or {}, ensure_ascii=False), created_at or utc_now_iso(),
                ),
            )
            return int(cur.lastrowid)

    @staticmethod
    def _build_where(
        *,
        search: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        rarity: Optional[str] = None,
        event_type: Optional[str] = None,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if search and search.strip():
            term = f"%{search.strip()}%"
            clauses.append("(event_type LIKE ? OR COALESCE(meme_title, '') LIKE ? OR details LIKE ?)")
            params.extend([term, term, term])
        if date_from and date_from.strip():
            clauses.append("substr(created_at, 1, 10) >= ?")
            params.append(date_from.strip()[:10])
        if date_to and date_to.strip():
            clauses.append("substr(created_at, 1, 10) <= ?")
            params.append(date_to.strip()[:10])
        if rarity and rarity.strip() and rarity.strip().lower() != "all":
            clauses.append("LOWER(COALESCE(rarity, '')) = ?")
            params.append(rarity.strip().lower())
        if event_type and event_type.strip() and event_type.strip().lower() != "all":
            clauses.append("event_type = ?")
            params.append(event_type.strip())
        return (f"WHERE {' AND '.join(clauses)}" if clauses else ""), params

    def query_history(
        self,
        *,
        search: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        rarity: Optional[str] = None,
        event_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[ReactionHistoryRecord]:
        where_sql, params = self._build_where(search=search, date_from=date_from, date_to=date_to, rarity=rarity, event_type=event_type)
        rows = self._all(
            f"SELECT * FROM reaction_history {where_sql} ORDER BY id DESC LIMIT ? OFFSET ?",
            (*params, max(1, int(limit)), max(0, int(offset))),
        )
        return [self._row_to_record(r) for r in rows]

    def count_history(
        self,
        *,
        search: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        rarity: Optional[str] = None,
        event_type: Optional[str] = None,
    ) -> int:
        where_sql, params = self._build_where(search=search, date_from=date_from, date_to=date_to, rarity=rarity, event_type=event_type)
        return self._scalar(f"SELECT COUNT(*) FROM reaction_history {where_sql}", tuple(params))

    def clear_history(self) -> int:
        with self._db.transaction() as conn:
            return int(conn.execute("DELETE FROM reaction_history").rowcount)

    def compute_stats_summary(self, now: Optional[datetime] = None) -> dict[str, Any]:
        """Compute genuine daily, weekly, and overall statistics from SQLite records."""
        ref_now = now or datetime.now(timezone.utc)
        today_prefix = ref_now.strftime("%Y-%m-%d")
        week_start_prefix = (ref_now - timedelta(days=6)).strftime("%Y-%m-%d")

        counts = {
            "phone_detected": {"day": 0, "week": 0, "total": 0},
            "meme_played": {"day": 0, "week": 0, "total": 0},
        }
        for row in self._all(
            """
            SELECT event_type,
                   SUM(CASE WHEN substr(created_at, 1, 10) = ? THEN 1 ELSE 0 END) AS day_cnt,
                   SUM(CASE WHEN substr(created_at, 1, 10) >= ? THEN 1 ELSE 0 END) AS week_cnt,
                   COUNT(*) AS total_cnt
            FROM reaction_history
            WHERE event_type IN ('phone_detected', 'meme_played')
            GROUP BY event_type
            """,
            (today_prefix, week_start_prefix),
        ):
            ev = str(row["event_type"])
            counts[ev] = {"day": int(row["day_cnt"] or 0), "week": int(row["week_cnt"] or 0), "total": int(row["total_cnt"] or 0)}

        top_row = self._one(
            """
            SELECT meme_title, COUNT(*) AS plays
            FROM reaction_history
            WHERE event_type = 'meme_played' AND meme_title IS NOT NULL AND meme_title != ''
            GROUP BY meme_title
            ORDER BY plays DESC, meme_title ASC
            LIMIT 1
            """
        )
        most_played_meme = {"title": str(top_row["meme_title"]), "plays": int(top_row["plays"])} if top_row is not None else None

        rarity_distribution = {"common": 0, "rare": 0, "epic": 0, "legendary": 0}
        for row in self._all(
            "SELECT LOWER(COALESCE(rarity, 'common')) AS tier, COUNT(*) AS cnt FROM reaction_history WHERE event_type = 'meme_played' GROUP BY tier"
        ):
            tier = str(row["tier"])
            if tier in rarity_distribution:
                rarity_distribution[tier] = int(row["cnt"])

        focus_row = self._one(
            """
            SELECT SUM(CASE WHEN mode = 'focus' AND status = 'completed' THEN 1 ELSE 0 END) AS completed_rounds,
                   COALESCE(SUM(CASE WHEN mode = 'focus' THEN actual_duration_sec ELSE 0 END), 0) AS total_sec,
                   COALESCE(SUM(CASE WHEN mode = 'focus' THEN phone_interruptions ELSE 0 END), 0) AS interruptions,
                   SUM(CASE WHEN mode IN ('short_break', 'long_break') AND status = 'completed' THEN 1 ELSE 0 END) AS completed_breaks
            FROM focus_sessions
            """
        )
        series_map: dict[str, dict[str, Any]] = {
            (day_str := (ref_now - timedelta(days=offset)).strftime("%Y-%m-%d")): {"date": day_str, "detections": 0, "plays": 0}
            for offset in range(6, -1, -1)
        }
        for row in self._all(
            """
            SELECT substr(created_at, 1, 10) AS day, event_type, COUNT(*) AS cnt
            FROM reaction_history
            WHERE substr(created_at, 1, 10) >= ? AND event_type IN ('phone_detected', 'meme_played')
            GROUP BY day, event_type
            """,
            (week_start_prefix,),
        ):
            day_str = str(row["day"])
            if day_str in series_map:
                key = "detections" if str(row["event_type"]) == "phone_detected" else "plays"
                series_map[day_str][key] = int(row["cnt"])

        return {
            "daily": {"detections": counts["phone_detected"]["day"], "meme_plays": counts["meme_played"]["day"]},
            "weekly": {"detections": counts["phone_detected"]["week"], "meme_plays": counts["meme_played"]["week"]},
            "totals": {"detections": counts["phone_detected"]["total"], "meme_plays": counts["meme_played"]["total"]},
            "most_played_meme": most_played_meme,
            "rarity_distribution": rarity_distribution,
            "focus": {
                "completed_rounds": int((focus_row["completed_rounds"] or 0) if focus_row else 0),
                "completed_breaks": int((focus_row["completed_breaks"] or 0) if focus_row else 0),
                "total_focus_minutes": round(int((focus_row["total_sec"] or 0) if focus_row else 0) / 60.0, 1),
                "interruptions": int((focus_row["interruptions"] or 0) if focus_row else 0),
            },
            "daily_series": list(series_map.values()),
        }
