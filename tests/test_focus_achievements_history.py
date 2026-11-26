"""Unit and integration tests for Phase 7: Focus Mode, Achievements, Reaction History, and Stats."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
import struct
import tempfile
import unittest

from phoneguard.achievements import AchievementService
from phoneguard.config import load_config
from phoneguard.database import (
    AchievementRepository,
    DatabaseManager,
    FocusRepository,
    LibraryRepository,
    ReactionHistoryRepository,
)
from phoneguard.detector import DetectionResult
from phoneguard.event_bus import Event, EventBus
from phoneguard.focus import FocusModeManager, FocusPhase
from phoneguard.gestures import GestureType
from phoneguard.history_stats import HistoryAndStatsService
from phoneguard.library_service import LibraryService
from phoneguard.meme_engine import MemeEngine, MemeItem, RarityTier
from phoneguard.player import BasePlayerBackend, MemePlayer, PlaybackController, PlayerCapabilities, PlaybackStatus
from phoneguard.state_machine import DetectionStateMachine, DetectorState


class _FakePlayerBackend(BasePlayerBackend):
    capabilities = PlayerCapabilities(
        backend_name="fake",
        audio=True,
        fullscreen=True,
        monitor_selection=True,
        volume_control=True,
        pause_resume=True,
    )

    def __init__(self) -> None:
        self.play_calls: list[list[str]] = []
        self.stop_calls = 0
        self._status = PlaybackStatus.IDLE

    def play(self, items, loop, monitor, volume, muted, banner_text=None, is_legendary=False, on_finished=None, on_error=None):
        self.play_calls.append([i.name for i in items])
        self._status = PlaybackStatus.PLAYING

    def stop(self) -> None:
        self.stop_calls += 1
        self._status = PlaybackStatus.STOPPED

    def pause(self) -> None:
        self._status = PlaybackStatus.PAUSED

    def resume(self) -> None:
        self._status = PlaybackStatus.PLAYING

    def skip(self) -> None:
        pass

    def set_volume(self, volume: int) -> None:
        pass

    def set_muted(self, muted: bool) -> None:
        pass

    def status(self) -> PlaybackStatus:
        return self._status


class TestFocusAchievementsHistoryStats(unittest.TestCase):
    """Tests for Pomodoro Focus Mode, Achievements, History persistence/CSV, and real Statistics."""

    def test_focus_pomodoro_rounds_long_break_and_pause_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = load_config(None)
            cfg = replace(
                cfg,
                focus=replace(
                    cfg.focus,
                    focus_minutes=1,
                    short_break_minutes=1,
                    long_break_minutes=2,
                    rounds_before_long_break=4,
                ),
                database=replace(cfg.database, path=str(tmp / "focus.db")),
            )
            db = DatabaseManager(cfg.database)
            db.initialize()
            try:
                now_box = [100.0]
                bus = EventBus()
                focus = FocusModeManager(
                    cfg.focus,
                    focus_repo=FocusRepository(db),
                    event_bus=bus,
                    clock_fn=lambda: now_box[0],
                )

                focus.start(now=now_box[0])
                self.assertEqual(focus.phase, FocusPhase.FOCUS)
                self.assertTrue(focus.should_suppress_playback())
                self.assertEqual(focus.remaining_seconds(now=100.0), 60)

                # Pause and resume preserve remaining seconds
                now_box[0] = 120.0
                focus.pause(now=120.0)
                self.assertEqual(focus.phase, FocusPhase.PAUSED)
                self.assertEqual(focus.remaining_seconds(now=150.0), 40)
                focus.resume(now=150.0)
                self.assertEqual(focus.phase, FocusPhase.FOCUS)
                self.assertEqual(focus.remaining_seconds(now=150.0), 40)

                # Complete rounds 1 -> short break -> 2 -> short break -> 3 -> short break -> 4 -> LONG BREAK
                t = 190.0
                for rnd in (1, 2, 3):
                    focus.tick(now=t)
                    self.assertEqual(focus.phase, FocusPhase.SHORT_BREAK, f"Round {rnd} should enter short break")
                    self.assertFalse(focus.should_suppress_playback())
                    t += 60.0
                    focus.tick(now=t)
                    self.assertEqual(focus.phase, FocusPhase.FOCUS)
                    t += 60.0

                focus.tick(now=t)
                self.assertEqual(focus.phase, FocusPhase.LONG_BREAK)
                st = focus.get_status(now=t)
                self.assertEqual(st["completed_rounds"], 4)
                self.assertEqual(st["current_streak"], 4)
                self.assertEqual(st["remaining_sec"], 120)

                # Hotkey toggles stop/pause/resume cleanly
                focus.stop(now=t)
                self.assertEqual(focus.phase, FocusPhase.IDLE)
                focus.handle_hotkey(now=t + 1.0)
                self.assertEqual(focus.phase, FocusPhase.FOCUS)
            finally:
                db.close()

    def test_focus_suppresses_playback_without_leaking_after_break(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = load_config(None)
            cfg = replace(
                cfg,
                focus=replace(cfg.focus, focus_minutes=1, short_break_minutes=1, phone_behavior_during_focus="gentle_reminder"),
                database=replace(cfg.database, path=str(tmp / "supp.db")),
            )
            db = DatabaseManager(cfg.database)
            db.initialize()
            try:
                bus = EventBus()
                reminders: list[Event] = []
                bus.subscribe("focus.gentle_reminder", reminders.append)

                focus = FocusModeManager(cfg.focus, focus_repo=FocusRepository(db), event_bus=bus, clock_fn=lambda: 10.0)
                fsm = DetectionStateMachine(confirm_frames=1, absence_timeout_sec=1.0, cooldown_sec=0.0, event_bus=bus)
                backend = _FakePlayerBackend()
                player = MemePlayer(cfg.playback, event_bus=bus, backend=backend)
                engine = MemeEngine(
                    cfg.playback,
                    cfg.meme_engine,
                    event_bus=bus,
                    items=[MemeItem(path="a.mp4", name="a.mp4", rarity=RarityTier.COMMON)],
                )
                controller = PlaybackController(
                    cfg,
                    event_bus=bus,
                    state_machine=fsm,
                    meme_engine=engine,
                    player=player,
                    focus_suppress_fn=focus.should_suppress_playback,
                )
                controller.start()

                focus.start(now=10.0)
                # Confirm phone while Focus is active -> Playback MUST be suppressed!
                fsm.update(
                    DetectionResult(
                        frame_id=1,
                        timestamp=10.0,
                        is_fresh=True,
                        phone_detected=True,
                        pickup_candidate=True,
                        confidence=0.9,
                        phone_boxes=(),
                        person_boxes=(),
                        strategy="hybrid",
                        device="cpu",
                    ),
                    now=10.0,
                )
                bus.publish("detection.phone_confirmed", payload={"confidence": 0.9}, source="pipeline")

                self.assertEqual(backend.play_calls, [])
                self.assertEqual(fsm.state, DetectorState.IDLE)
                self.assertEqual(len(reminders), 1)
                self.assertEqual(focus.get_status(now=10.0)["total_interruptions"], 1)

                # Transition to Break -> earlier suppressed event must NOT trigger playback automatically!
                focus.skip_phase(now=15.0)
                self.assertEqual(focus.phase, FocusPhase.SHORT_BREAK)
                self.assertEqual(backend.play_calls, [])

                # New phone confirmation during Break DOES play memes normally
                fsm.update(
                    DetectionResult(
                        frame_id=2,
                        timestamp=20.0,
                        is_fresh=True,
                        phone_detected=True,
                        pickup_candidate=True,
                        confidence=0.92,
                        phone_boxes=(),
                        person_boxes=(),
                        strategy="hybrid",
                        device="cpu",
                    ),
                    now=20.0,
                )
                self.assertEqual(backend.play_calls, [["a.mp4"]])
                controller.stop()
            finally:
                db.close()

    def test_achievements_all_ten_unlock_persist_and_prevent_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = load_config(None)
            cfg = replace(
                cfg,
                playback=replace(cfg.playback, memes_dir=str(tmp / "memes"), jackpot_dir=str(tmp / "memes" / "jackpot")),
                dashboard=replace(cfg.dashboard, thumbnails_dir=str(tmp / "thumbs")),
                database=replace(cfg.database, path=str(tmp / "ach.db")),
            )
            db = DatabaseManager(cfg.database)
            db.initialize()
            try:
                bus = EventBus()
                lib_repo = LibraryRepository(db)
                hist_repo = ReactionHistoryRepository(db)
                ach_repo = AchievementRepository(db)

                # Seed 2 enabled library videos & watch both so Collector unlocks
                (tmp / "memes").mkdir(parents=True, exist_ok=True)
                gif_data = b"GIF89a" + struct.pack("<HHBBB", 100, 100, 0x80, 0, 0) + b"\x00\x00\x00\xff\xff\xff;"
                (tmp / "memes" / "m1.gif").write_bytes(gif_data)
                (tmp / "memes" / "m2.gif").write_bytes(gif_data + b"2")
                lib_service = LibraryService(cfg, lib_repo, event_bus=bus)
                lib_service.scan_and_sync()

                # Midnight timestamp triggers Night Owl
                night_dt = datetime(2026, 11, 26, 1, 30, tzinfo=timezone.utc)
                hist_service = HistoryAndStatsService(hist_repo, library_repo=lib_repo, event_bus=bus)
                ach_service = AchievementService(
                    ach_repo,
                    history_repo=hist_repo,
                    library_repo=lib_repo,
                    event_bus=bus,
                    now_fn=lambda: night_dt,
                )

                # Trigger 100 detections
                for idx in range(100):
                    bus.publish("detection.phone_confirmed", payload={"confidence": 0.9, "frame_id": idx + 1})

                # Watch 5 memes including legendary & both library videos
                for name, rarity in [("m1.gif", "common"), ("m2.gif", "legendary"), ("m1.gif", "rare"), ("m1.gif", "epic"), ("m1.gif", "common")]:
                    bus.publish(
                        "playback.started",
                        payload={"names": [name], "rarity": rarity, "is_legendary": rarity == "legendary"},
                    )
                bus.publish("meme.legendary", payload={"name": "m2.gif"})

                # Use all 4 gestures
                for g in GestureType:
                    bus.publish("gesture.recognized", payload={"gesture": g.value, "held_sec": 0.8})

                # Complete 4 clean focus rounds
                bus.publish("focus.round_completed", payload={"clean_rounds_streak": 4, "round": 4})

                catalog = ach_service.list_achievements()
                self.assertEqual(catalog["total"], 10)
                self.assertEqual(catalog["unlocked_count"], 10)
                unlocked_ids = {item["id"] for item in catalog["items"] if item["unlocked"]}
                self.assertEqual(
                    unlocked_ids,
                    {
                        "first_detection",
                        "triggers_10",
                        "triggers_50",
                        "triggers_100",
                        "meme_survivor",
                        "legendary_encounter",
                        "collector",
                        "focus_master",
                        "gesture_wizard",
                        "night_owl",
                    },
                )

                # Re-evaluating must NOT produce duplicate unlocks
                second_pass = ach_service.evaluate_all()
                self.assertEqual(second_pass, [])
                self.assertGreaterEqual(len(ach_service.get_toasts()), 10)

                hist_service.shutdown()
                ach_service.shutdown()
            finally:
                db.close()

    def test_history_filtering_csv_export_clear_and_real_statistics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = load_config(None)
            cfg = replace(cfg, database=replace(cfg.database, path=str(tmp / "hist.db")))
            db = DatabaseManager(cfg.database)
            db.initialize()
            try:
                hist_repo = ReactionHistoryRepository(db)
                focus_repo = FocusRepository(db)
                service = HistoryAndStatsService(hist_repo)

                today = datetime.now(timezone.utc).strftime("%Y-%m-%dT12:00:00+00:00")
                old_day = (datetime.now(timezone.utc) - timedelta(days=10)).strftime("%Y-%m-%dT10:00:00+00:00")

                hist_repo.record_event(event_type="phone_detected", details={"confidence": 0.88}, created_at=today)
                hist_repo.record_event(event_type="meme_played", meme_title="cat.mp4", rarity="epic", play_count=3, created_at=today)
                hist_repo.record_event(event_type="meme_played", meme_title="cat.mp4", rarity="rare", play_count=2, created_at=today)
                hist_repo.record_event(event_type="meme_played", meme_title="=FORMULA", rarity="common", play_count=1, created_at=old_day)

                s1 = focus_repo.create_session("focus", 1500, round_number=1)
                focus_repo.finish_session(s1.id, status="completed", actual_duration_sec=1500, phone_interruptions=2)

                # Filtering
                by_search = service.query(search="cat.mp4")
                self.assertEqual(by_search["total"], 2)
                by_rarity = service.query(rarity="epic")
                self.assertEqual(by_rarity["total"], 1)
                by_type = service.query(event_type="phone_detected")
                self.assertEqual(by_type["total"], 1)

                # CSV export (including formula neutralization check)
                csv_out = service.export_csv()
                self.assertIn("meme_played", csv_out)
                self.assertIn("'=FORMULA", csv_out)

                # Real statistics
                stats = service.get_statistics()
                self.assertEqual(stats["daily"]["detections"], 1)
                self.assertEqual(stats["daily"]["meme_plays"], 2)
                self.assertEqual(stats["totals"]["meme_plays"], 3)
                self.assertEqual(stats["most_played_meme"], {"title": "cat.mp4", "plays": 2})
                self.assertEqual(stats["rarity_distribution"]["epic"], 1)
                self.assertEqual(stats["focus"]["completed_rounds"], 1)
                self.assertEqual(stats["focus"]["interruptions"], 2)
                self.assertEqual(len(stats["daily_series"]), 7)

                # Clear requires confirmation
                with self.assertRaises(ValueError):
                    service.clear_history(confirm=False)
                cleared = service.clear_history(confirm=True)
                self.assertEqual(cleared, 4)
                self.assertEqual(service.query()["total"], 0)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
