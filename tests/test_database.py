"""Unit tests for SQLite DatabaseManager and repositories."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import tempfile
import unittest

from phoneguard.config import DatabaseConfig
from phoneguard.database import (
    DatabaseManager,
    EventLogRepository,
    SCHEMA_VERSION,
    SessionRepository,
    SettingsRepository,
)


class TestDatabaseLayer(unittest.TestCase):
    """Tests for schema initialization, transactions, repositories, and cleanup."""

    def test_initialize_creates_tables_and_schema_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "nested" / "phoneguard.db"
            db = DatabaseManager(DatabaseConfig(path=str(db_path), wal_mode=True))
            try:
                db.initialize()
                self.assertTrue(db_path.exists())

                conn = db.get_connection()
                rows = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
                table_names = {str(r["name"]) for r in rows}
                self.assertTrue(
                    {"app_sessions", "detection_events", "meme_history", "app_settings"}.issubset(
                        table_names
                    )
                )

                settings = SettingsRepository(db)
                self.assertEqual(settings.get_value("schema_version"), str(SCHEMA_VERSION))
            finally:
                db.close()

    def test_session_event_and_settings_repositories(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            db = DatabaseManager(DatabaseConfig(path=str(db_path), wal_mode=False))
            try:
                db.initialize()
                sessions = SessionRepository(db)
                events = EventLogRepository(db)
                settings = SettingsRepository(db)

                session = sessions.create_session({"app": {"name": "PhoneGuard Memes"}})
                self.assertEqual(session.status, "running")
                self.assertIsNone(session.ended_at)

                fetched = sessions.get_session(session.id)
                self.assertIsNotNone(fetched)
                assert fetched is not None
                self.assertEqual(fetched.id, session.id)

                event_id = events.record_event(
                    session_id=session.id,
                    event_type="app.started",
                    state="IDLE",
                    confidence=0.95,
                    details={"note": "boot"},
                )
                self.assertGreater(event_id, 0)
                self.assertEqual(events.count_events(session.id), 1)

                listed = events.list_events_by_session(session.id)
                self.assertEqual(len(listed), 1)
                self.assertEqual(listed[0].details["note"], "boot")
                self.assertAlmostEqual(listed[0].confidence, 0.95)

                settings.set_value("theme", "dark")
                self.assertEqual(settings.get_value("theme"), "dark")
                settings.set_value("theme", "light")
                self.assertEqual(settings.get_value("theme"), "light")
                self.assertEqual(settings.get_value("missing", default="fallback"), "fallback")

                self.assertTrue(sessions.end_session(session.id, status="stopped"))
                ended = sessions.get_session(session.id)
                assert ended is not None
                self.assertEqual(ended.status, "stopped")
                self.assertIsNotNone(ended.ended_at)

                recent = sessions.list_recent_sessions(limit=5)
                self.assertEqual(len(recent), 1)
            finally:
                db.close()

    def test_transaction_rollback_and_foreign_key_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "rollback.db"
            db = DatabaseManager(DatabaseConfig(path=str(db_path), wal_mode=False))
            try:
                db.initialize()
                events = EventLogRepository(db)
                settings = SettingsRepository(db)

                # Foreign key violation must fail cleanly.
                with self.assertRaises(sqlite3.IntegrityError):
                    events.record_event(session_id=9999, event_type="orphan", state="IDLE")

                # Explicit error inside transaction rolls back partial writes.
                with self.assertRaises(RuntimeError):
                    with db.transaction() as conn:
                        conn.execute(
                            "INSERT INTO app_settings (key, value, updated_at) VALUES (?, ?, ?)",
                            ("transient", "1", "2026-01-01T00:00:00+00:00"),
                        )
                        raise RuntimeError("abort transaction")

                self.assertIsNone(settings.get_value("transient"))
            finally:
                db.close()

            with self.assertRaises(RuntimeError):
                db.get_connection()


if __name__ == "__main__":
    unittest.main()
