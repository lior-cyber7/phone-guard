"""Unit tests for PhoneGuardApp lifecycle, cleanup hooks, logging, and CLI entrypoint."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from phoneguard.app import PhoneGuardApp
from phoneguard.config import DatabaseConfig, LoggingConfig, PlaybackConfig, load_config
from phoneguard.event_bus import Event
from phoneguard.main import run


class TestAppLifecycleAndCLI(unittest.TestCase):
    """Tests for PhoneGuardApp startup/shutdown, LIFO cleanup hooks, and CLI check-only mode."""

    def _build_temp_config(self, root: Path):
        base = load_config(None)
        return replace(
            base,
            app=replace(base.app, environment="test"),
            playback=PlaybackConfig(memes_dir=str(root / "memes")),
            database=DatabaseConfig(path=str(root / "data" / "phoneguard.db"), wal_mode=False),
            logging=LoggingConfig(level="DEBUG", log_dir=str(root / "logs")),
        )

    def test_startup_shutdown_emits_events_persists_session_and_runs_lifo_hooks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cfg = self._build_temp_config(root)
            app = PhoneGuardApp(cfg)

            observed_events: list[str] = []
            cleanup_order: list[str] = []

            app.event_bus.subscribe("*", lambda event: observed_events.append(event.name))
            app.register_cleanup(lambda: cleanup_order.append("first"))
            app.register_cleanup(lambda: (_ for _ in ()).throw(RuntimeError("hook failure")))
            app.register_cleanup(lambda: cleanup_order.append("third"))

            session_id = app.startup()
            self.assertTrue(app.is_running)
            self.assertEqual(app.startup(), session_id)
            self.assertTrue((root / "memes").is_dir())
            self.assertTrue((root / "logs" / "phoneguard.log").is_file())

            running_record = app.sessions.get_session(session_id)
            assert running_record is not None
            self.assertEqual(running_record.status, "running")

            app.shutdown()
            # Idempotent second shutdown call should safely be a no-op.
            app.shutdown()

            self.assertFalse(app.is_running)
            self.assertEqual(observed_events, ["app.started", "app.stopping"])
            self.assertEqual(cleanup_order, ["third", "first"])

            # Re-open DB briefly to confirm session closure and event logs were committed.
            verify_app = PhoneGuardApp(cfg)
            verify_app.db.initialize()
            try:
                ended_record = verify_app.sessions.get_session(session_id)
                assert ended_record is not None
                self.assertEqual(ended_record.status, "stopped")
                self.assertIsNotNone(ended_record.ended_at)

                session_events = verify_app.event_logs.list_events_by_session(session_id)
                self.assertEqual([e.event_type for e in session_events], ["app.started", "app.stopped"])
            finally:
                verify_app.db.close()

    def test_cli_check_only_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cfg_file = root / "config.yaml"
            cfg_file.write_text(
                f"""
app:
  name: "PhoneGuard Memes"
  environment: "test"
playback:
  memes_dir: "{(root / 'memes').as_posix()}"
database:
  path: "{(root / 'data' / 'cli.db').as_posix()}"
  wal_mode: false
logging:
  level: "INFO"
  log_dir: "{(root / 'logs').as_posix()}"
""",
                encoding="utf-8",
            )

            exit_code = run(["--config", str(cfg_file), "--log-level", "DEBUG", "--check-only"])
            self.assertEqual(exit_code, 0)
            self.assertTrue((root / "data" / "cli.db").exists())
            self.assertTrue((root / "logs" / "phoneguard.log").exists())

            missing_code = run(["--config", str(root / "missing.yaml"), "--check-only"])
            self.assertEqual(missing_code, 2)


if __name__ == "__main__":
    unittest.main()
