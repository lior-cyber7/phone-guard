"""Application lifecycle manager coordinating EventBus, SQLite, vision, playback, Focus, achievements, history, and dashboard."""

from __future__ import annotations

from dataclasses import asdict
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys
import threading
from typing import Callable, Optional

from phoneguard.achievements import AchievementService
from phoneguard.config import AppConfig, LoggingConfig, ensure_directory
from phoneguard.database import (
    AchievementRepository,
    DatabaseManager,
    EventLogRepository,
    FocusRepository,
    LibraryRepository,
    MemeHistoryRepository,
    ReactionHistoryRepository,
    SessionRepository,
    SettingsRepository,
)
from phoneguard.event_bus import EventBus
from phoneguard.focus import FocusModeManager
from phoneguard.history_stats import HistoryAndStatsService
from phoneguard.library_service import LibraryService, MemesDirectoryWatcher
from phoneguard.pipeline import DetectionPipeline
from phoneguard.player import PlaybackController
from phoneguard.web.app import DashboardContext, DashboardServer

ROOT_LOGGER_NAME = "phoneguard"


def configure_logging(config: LoggingConfig) -> logging.Logger:
    """Configure UTF-8 console and rotating file logging and return the root logger."""
    log_file = ensure_directory(config.log_dir) / "phoneguard.log"
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    numeric_level = getattr(logging, config.level.upper(), logging.INFO)
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    logger.setLevel(numeric_level)
    shutdown_logging()
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(threadName)-12s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        filename=log_file,
        maxBytes=config.max_bytes,
        backupCount=config.backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger


def shutdown_logging() -> None:
    """Flush and close all active handlers so log files are unlocked cleanly on Windows."""
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    for handler in list(logger.handlers):
        try:
            handler.flush()
            handler.close()
        finally:
            logger.removeHandler(handler)


class PhoneGuardApp:
    """Manages startup, runtime coordination, and idempotent shutdown of core services."""

    def __init__(
        self,
        config: AppConfig,
        enable_vision: bool = False,
        enable_playback: bool = False,
        enable_dashboard: bool = False,
        config_path: Optional[str | Path] = None,
        pipeline_factory: Optional[Callable[[AppConfig, EventBus, EventLogRepository, int], DetectionPipeline]] = None,
        playback_controller_factory: Optional[
            Callable[[AppConfig, EventBus, DetectionPipeline, MemeHistoryRepository, int], PlaybackController]
        ] = None,
    ) -> None:
        self.config = config
        self._enable_vision = enable_vision
        self._enable_playback = enable_playback
        self._enable_dashboard = enable_dashboard
        self._config_path = Path(config_path) if config_path is not None else None
        self._pipeline_factory = pipeline_factory
        self._playback_controller_factory = playback_controller_factory
        self._logger: Optional[logging.Logger] = None

        self.event_bus = EventBus()
        self.db = DatabaseManager(config.database)
        self.sessions = SessionRepository(self.db)
        self.event_logs = EventLogRepository(self.db)
        self.meme_history = MemeHistoryRepository(self.db)
        self.settings = SettingsRepository(self.db)
        self.library_repo = LibraryRepository(self.db)
        self.focus_repo = FocusRepository(self.db)
        self.achievement_repo = AchievementRepository(self.db)
        self.reaction_history_repo = ReactionHistoryRepository(self.db)

        self.pipeline: Optional[DetectionPipeline] = None
        self.playback_controller: Optional[PlaybackController] = None
        self.focus_manager: Optional[FocusModeManager] = None
        self.history_service: Optional[HistoryAndStatsService] = None
        self.achievement_service: Optional[AchievementService] = None
        self.library_service: Optional[LibraryService] = None
        self._library_watcher: Optional[MemesDirectoryWatcher] = None
        self.dashboard_context: Optional[DashboardContext] = None
        self.dashboard_server: Optional[DashboardServer] = None

        self.session_id: Optional[int] = None
        self._started = False
        self._stop_event = threading.Event()
        self._cleanup_hooks: list[Callable[[], None]] = []

    @property
    def is_running(self) -> bool:
        return self._started and not self._stop_event.is_set()

    def register_cleanup(self, hook: Callable[[], None]) -> None:
        """Register a teardown callback to run during shutdown (LIFO order)."""
        if not callable(hook):
            raise TypeError("Cleanup hook must be callable.")
        self._cleanup_hooks.append(hook)

    def startup(self) -> int:
        """Initialize logging, SQLite, Focus/Achievements/History, vision, playback, and dashboard."""
        if self._started:
            assert self.session_id is not None
            return self.session_id

        self._stop_event.clear()
        self._logger = configure_logging(self.config.logging)
        self._logger.info("Starting %s (env=%s)", self.config.app.name, self.config.app.environment)

        ensure_directory(self.config.playback.memes_dir)
        self.db.initialize()

        session = self.sessions.create_session(asdict(self.config))
        self.session_id = session.id
        self.event_logs.record_event(
            session_id=session.id,
            event_type="app.started",
            state="IDLE",
            details={"environment": self.config.app.environment},
        )
        self._started = True

        self.focus_manager = FocusModeManager(
            config=self.config.focus,
            focus_repo=self.focus_repo,
            event_bus=self.event_bus,
            auto_tick=(self._enable_vision or self._enable_dashboard),
        )
        self.register_cleanup(self.focus_manager.shutdown)

        self.history_service = HistoryAndStatsService(
            history_repo=self.reaction_history_repo,
            library_repo=self.library_repo,
            event_bus=self.event_bus,
            session_id=session.id,
        )
        self.register_cleanup(self.history_service.shutdown)

        self.achievement_service = AchievementService(
            achievement_repo=self.achievement_repo,
            history_repo=self.reaction_history_repo,
            library_repo=self.library_repo,
            event_bus=self.event_bus,
        )
        self.register_cleanup(self.achievement_service.shutdown)

        self.event_bus.publish(
            "app.started",
            payload={"session_id": session.id, "environment": self.config.app.environment},
            source="lifecycle",
        )

        if self._enable_vision:
            self.pipeline = (
                self._pipeline_factory(self.config, self.event_bus, self.event_logs, session.id)
                if self._pipeline_factory is not None
                else DetectionPipeline(
                    config=self.config,
                    event_bus=self.event_bus,
                    event_logs=self.event_logs,
                    session_id=session.id,
                )
            )
            if self._enable_playback:
                self.playback_controller = (
                    self._playback_controller_factory(
                        self.config, self.event_bus, self.pipeline, self.meme_history, session.id
                    )
                    if self._playback_controller_factory is not None
                    else PlaybackController(
                        config=self.config,
                        event_bus=self.event_bus,
                        state_machine=self.pipeline.state_machine,
                        meme_history=self.meme_history,
                        session_id=session.id,
                        focus_suppress_fn=self.focus_manager.should_suppress_playback,
                    )
                )
                self.register_cleanup(self.playback_controller.stop)
                self.playback_controller.start()

            self.register_cleanup(self.pipeline.stop)
            self.pipeline.start()

        meme_engine = self.playback_controller.meme_engine if self.playback_controller is not None else None
        self.library_service = LibraryService(
            config=self.config,
            library_repo=self.library_repo,
            meme_engine=meme_engine,
            event_bus=self.event_bus,
        )

        if self._enable_dashboard and self.config.dashboard.enabled:
            self.library_service.scan_and_sync()
            if self.config.dashboard.auto_watch_memes_dir:
                self._library_watcher = MemesDirectoryWatcher(
                    self.library_service,
                    interval_sec=self.config.dashboard.watch_interval_sec,
                )
                self.register_cleanup(self._library_watcher.stop)
                self._library_watcher.start()

            self.dashboard_context = DashboardContext(
                config=self.config,
                event_bus=self.event_bus,
                library_service=self.library_service,
                focus_manager=self.focus_manager,
                achievement_service=self.achievement_service,
                history_service=self.history_service,
                settings_repo=self.settings,
                pipeline=self.pipeline,
                playback_controller=self.playback_controller,
                config_path=self._config_path,
                on_config_updated=self._apply_updated_config,
            )
            self.dashboard_server = DashboardServer(self.dashboard_context)
            self.register_cleanup(self.dashboard_server.stop)
            self.dashboard_server.start()

        self._logger.info("Foundation services ready (session_id=%d).", session.id)
        return session.id

    def _apply_updated_config(self, updated: AppConfig) -> None:
        self.config = updated
        if self.pipeline is not None:
            self.pipeline.apply_config(updated)
        if self.playback_controller is not None:
            self.playback_controller.apply_config(updated)
        if self.focus_manager is not None:
            self.focus_manager.update_config(**asdict(updated.focus))
        if self.library_service is not None:
            self.library_service.update_config(updated)
        if self._library_watcher is not None:
            self._library_watcher.apply_config(
                interval_sec=updated.dashboard.watch_interval_sec,
                enabled=updated.dashboard.auto_watch_memes_dir,
            )

    def request_shutdown(self) -> None:
        """Signal the main wait loop to exit cleanly."""
        self._stop_event.set()

    def wait_for_shutdown(self, poll_interval_sec: float = 0.25) -> None:
        """Block until ``request_shutdown()`` is called."""
        while not self._stop_event.wait(timeout=poll_interval_sec):
            pass

    def shutdown(self) -> None:
        """Idempotent teardown: notify listeners, run cleanup hooks, close DB, and flush logs."""
        if not self._started:
            return

        self._stop_event.set()
        if self._logger is not None:
            self._logger.info("Shutting down %s...", self.config.app.name)

        self.event_bus.publish(
            "app.stopping",
            payload={"session_id": self.session_id},
            source="lifecycle",
        )

        for hook in reversed(self._cleanup_hooks):
            try:
                hook()
            except Exception:
                if self._logger is not None:
                    self._logger.exception("Error while running cleanup hook %r", hook)
        self._cleanup_hooks.clear()

        if self.session_id is not None:
            try:
                self.event_logs.record_event(session_id=self.session_id, event_type="app.stopped", state="IDLE")
                self.sessions.end_session(self.session_id, status="stopped")
            except Exception:
                if self._logger is not None:
                    self._logger.exception("Failed to finalize session %d", self.session_id)

        self.event_bus.clear()
        self.db.close()
        self._started = False

        if self._logger is not None:
            self._logger.info("Shutdown complete.")
        shutdown_logging()

    def __enter__(self) -> "PhoneGuardApp":
        self.startup()
        return self

    def __exit__(self, _exc_type: object, _exc_val: object, _exc_tb: object) -> None:
        self.shutdown()
