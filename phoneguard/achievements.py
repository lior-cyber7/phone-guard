"""Data-driven achievement system with SQLite persistence, EventBus notifications, and toast queue."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import threading
from typing import Any, Callable, Optional

from phoneguard.database import (
    AchievementRepository,
    LibraryRepository,
    ReactionHistoryRepository,
    UnlockedAchievementRecord,
)
from phoneguard.event_bus import Event, EventBus
from phoneguard.gestures import GestureType


SUPPORTED_GESTURE_SET = frozenset(g.value for g in GestureType)


@dataclass(frozen=True)
class AchievementContext:
    """Snapshot of persisted and live metrics evaluated against achievement definitions."""

    total_detections: int
    total_meme_plays: int
    today_meme_plays: int
    legendary_seen: bool
    enabled_library_count: int
    watched_enabled_count: int
    clean_focus_rounds_streak: int
    used_gestures: frozenset[str]
    night_owl_triggered: bool


@dataclass(frozen=True)
class AchievementDefinition:
    """Declarative achievement definition enabling easy future additions."""

    achievement_id: str
    title_en: str
    title_ar: str
    description_en: str
    description_ar: str
    category: str
    icon: str
    target: int
    progress_fn: Callable[[AchievementContext], int]
    condition_fn: Callable[[AchievementContext], bool]


def _trigger_achievement(aid: str, title_en: str, title_ar: str, icon: str, target: int) -> AchievementDefinition:
    desc_en = f"Detect your phone for the first time." if target == 1 else f"Trigger PhoneGuard {target} times."
    desc_ar = {
        1: "تم رصد استخدام الهاتف لأول مرة.",
        10: "وصلت إلى 10 مرات من تفعيل كشف الهاتف.",
        50: "وصلت إلى 50 مرة من تفعيل كشف الهاتف.",
        100: "إنجاز المئوية: 100 تفعيل لكشف الهاتف!",
    }[target]
    return AchievementDefinition(
        achievement_id=aid,
        title_en=title_en,
        title_ar=title_ar,
        description_en=desc_en,
        description_ar=desc_ar,
        category="detection",
        icon=icon,
        target=target,
        progress_fn=lambda c, t=target: min(t, c.total_detections),
        condition_fn=lambda c, t=target: c.total_detections >= t,
    )


ACHIEVEMENT_DEFINITIONS: tuple[AchievementDefinition, ...] = (
    _trigger_achievement("first_detection", "First Detection", "أول كشف", "📱", 1),
    _trigger_achievement("triggers_10", "10 Triggers", "10 تفعيلات", "⚡", 10),
    _trigger_achievement("triggers_50", "50 Triggers", "50 تفعيلاً", "🔥", 50),
    _trigger_achievement("triggers_100", "100 Triggers", "100 تفعيل", "💯", 100),
    AchievementDefinition(
        achievement_id="meme_survivor",
        title_en="Meme Survivor",
        title_ar="ناجي الميمات",
        description_en="Watch 5 memes in a single day.",
        description_ar="شاهدت 5 فيديوهات ميم في يوم واحد.",
        category="memes",
        icon="🎭",
        target=5,
        progress_fn=lambda c: min(5, c.today_meme_plays),
        condition_fn=lambda c: c.today_meme_plays >= 5,
    ),
    AchievementDefinition(
        achievement_id="legendary_encounter",
        title_en="Legendary Encounter",
        title_ar="اللقاء الأسطوري",
        description_en="Experience a Legendary rarity meme.",
        description_ar="حصلت على ميم من الفئة الأسطورية (Legendary)!",
        category="memes",
        icon="👑",
        target=1,
        progress_fn=lambda c: 1 if c.legendary_seen else 0,
        condition_fn=lambda c: c.legendary_seen,
    ),
    AchievementDefinition(
        achievement_id="collector",
        title_en="Collector",
        title_ar="جامع المكتبة",
        description_en="Watch every enabled video in your library at least once.",
        description_ar="شاهدت جميع الفيديوهات المفعّلة في مكتبتك مرة واحدة على الأقل.",
        category="memes",
        icon="🎬",
        target=1,
        progress_fn=lambda c: c.watched_enabled_count,
        condition_fn=lambda c: c.enabled_library_count > 0 and c.watched_enabled_count >= c.enabled_library_count,
    ),
    AchievementDefinition(
        achievement_id="focus_master",
        title_en="Focus Master",
        title_ar="سيد التركيز",
        description_en="Complete 4 Pomodoro rounds without phone detections.",
        description_ar="أكملت 4 جولات بومودورو متتالية دون أي مقاطعة من الهاتف.",
        category="focus",
        icon="🎯",
        target=4,
        progress_fn=lambda c: min(4, c.clean_focus_rounds_streak),
        condition_fn=lambda c: c.clean_focus_rounds_streak >= 4,
    ),
    AchievementDefinition(
        achievement_id="gesture_wizard",
        title_en="Gesture Wizard",
        title_ar="ساحر الإيماءات",
        description_en="Use all supported hand gestures (Open Palm, Peace, Fist, Thumbs Up).",
        description_ar="استخدمت جميع إيماءات اليد المدعومة بنجاح.",
        category="gestures",
        icon="🖐️",
        target=len(SUPPORTED_GESTURE_SET),
        progress_fn=lambda c: len(c.used_gestures & SUPPORTED_GESTURE_SET),
        condition_fn=lambda c: SUPPORTED_GESTURE_SET.issubset(c.used_gestures),
    ),
    AchievementDefinition(
        achievement_id="night_owl",
        title_en="Night Owl",
        title_ar="بومة الليل",
        description_en="Trigger an event after midnight (00:00 - 04:59).",
        description_ar="تم تفعيل حدث بعد منتصف الليل.",
        category="special",
        icon="🦉",
        target=1,
        progress_fn=lambda c: 1 if c.night_owl_triggered else 0,
        condition_fn=lambda c: c.night_owl_triggered,
    ),
)


class AchievementService:
    """Evaluates data-driven achievement rules, persists unlocks, and emits toast notifications."""

    def __init__(
        self,
        achievement_repo: AchievementRepository,
        history_repo: Optional[ReactionHistoryRepository] = None,
        library_repo: Optional[LibraryRepository] = None,
        event_bus: Optional[EventBus] = None,
        definitions: tuple[AchievementDefinition, ...] = ACHIEVEMENT_DEFINITIONS,
        now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._repo = achievement_repo
        self._history_repo = history_repo
        self._library_repo = library_repo
        self._event_bus = event_bus
        self._definitions = definitions
        self._now_fn = now_fn
        self._logger = logging.getLogger("phoneguard.achievements")
        self._lock = threading.RLock()

        self._session_detections = 0
        self._session_today_plays = 0
        self._session_legendary_seen = False
        self._session_clean_focus_rounds = 0
        self._used_gestures: set[str] = set()
        self._night_owl_triggered = False
        self._toast_seq = 0
        self._toasts: deque[dict[str, Any]] = deque(maxlen=50)
        self._unsubs: list[Callable[[], None]] = []

        if self._event_bus is not None:
            handlers = (
                ("detection.phone_confirmed", self._on_detection_event),
                ("playback.started", self._on_playback_started),
                ("meme.legendary", self._on_legendary_event),
                ("gesture.recognized", self._on_gesture_event),
                ("focus.round_completed", self._on_focus_round_completed),
                ("focus.phone_interruption", self._on_focus_interruption),
                ("focus.gentle_reminder", self._on_gentle_reminder),
            )
            self._unsubs = [self._event_bus.subscribe(ev, fn) for ev, fn in handlers]

    def shutdown(self) -> None:
        for unsub in self._unsubs:
            try:
                unsub()
            except Exception:
                pass
        self._unsubs.clear()

    def push_toast(
        self,
        *,
        toast_type: str,
        title_en: str,
        title_ar: str,
        message_en: str,
        message_ar: str,
        icon: str = "✨",
        extra: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._toast_seq += 1
            toast = {
                "id": self._toast_seq,
                "type": toast_type,
                "title_en": title_en,
                "title_ar": title_ar,
                "message_en": message_en,
                "message_ar": message_ar,
                "icon": icon,
                "created_at": self._now_fn().isoformat(timespec="seconds"),
                "extra": extra or {},
            }
            self._toasts.append(toast)
            return toast

    def get_toasts(self, since_id: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            return [t for t in self._toasts if int(t["id"]) > int(since_id)]

    def _mark_and_evaluate(self, update_fn: Callable[[], None]) -> None:
        with self._lock:
            update_fn()
            if 0 <= self._now_fn().hour < 5:
                self._night_owl_triggered = True
        self.evaluate_all()

    def _on_detection_event(self, _event: Event) -> None:
        self._mark_and_evaluate(lambda: setattr(self, "_session_detections", self._session_detections + 1))

    def _on_playback_started(self, event: Event) -> None:
        def _upd() -> None:
            self._session_today_plays += 1
            if bool(event.payload.get("is_legendary")) or str(event.payload.get("rarity", "")).lower() == "legendary":
                self._session_legendary_seen = True

        self._mark_and_evaluate(_upd)

    def _on_legendary_event(self, event: Event) -> None:
        self._mark_and_evaluate(lambda: setattr(self, "_session_legendary_seen", True))
        name = event.payload.get("name", "Jackpot")
        self.push_toast(
            toast_type="legendary",
            title_en="LEGENDARY ENCOUNTER!",
            title_ar="لقاء أسطوري!",
            message_en=f"Unlocked legendary meme: {name}",
            message_ar=f"تم تشغيل ميم أسطوري: {name}",
            icon="👑",
        )

    def _on_gesture_event(self, event: Event) -> None:
        gesture = str(event.payload.get("gesture", "")).strip().upper()
        self._mark_and_evaluate(lambda: self._used_gestures.add(gesture) if gesture else None)

    def _on_focus_round_completed(self, event: Event) -> None:
        clean_streak = int(event.payload.get("clean_rounds_streak", 0))
        self._mark_and_evaluate(
            lambda: setattr(self, "_session_clean_focus_rounds", max(self._session_clean_focus_rounds, clean_streak))
        )

    def _on_focus_interruption(self, _event: Event) -> None:
        self._mark_and_evaluate(lambda: None)

    def _on_gentle_reminder(self, event: Event) -> None:
        self.push_toast(
            toast_type="focus_reminder",
            title_en="Focus Mode Reminder",
            title_ar="تذكير وضع التركيز",
            message_en=str(event.payload.get("message_en", "Keep focusing!")),
            message_ar=str(event.payload.get("message_ar", "استمر بالتركيز!")),
            icon="🎯",
        )

    def build_context(self) -> AchievementContext:
        with self._lock:
            total_detections = self._session_detections
            total_plays = self._session_today_plays
            today_plays = self._session_today_plays
            legendary_seen = self._session_legendary_seen
            used_gestures = set(self._used_gestures)
            night_owl = self._night_owl_triggered

            if self._history_repo is not None:
                stats = self._history_repo.compute_stats_summary(now=self._now_fn())
                total_detections = max(total_detections, int(stats["totals"]["detections"]))
                total_plays = max(total_plays, int(stats["totals"]["meme_plays"]))
                today_plays = max(today_plays, int(stats["daily"]["meme_plays"]))
                if int(stats["rarity_distribution"].get("legendary", 0)) > 0:
                    legendary_seen = True

                for rec in self._history_repo.query_history(event_type="gesture", limit=500):
                    g_name = str(rec.details.get("gesture", "")).strip().upper()
                    if g_name:
                        used_gestures.add(g_name)

                if not night_owl:
                    for rec in self._history_repo.query_history(limit=200):
                        if rec.event_type in {"phone_detected", "meme_played", "gesture"}:
                            try:
                                if 0 <= datetime.fromisoformat(rec.created_at).hour < 5:
                                    night_owl = True
                                    break
                            except ValueError:
                                continue

            enabled_count, watched_enabled = 0, 0
            if self._library_repo is not None:
                enabled_items = [i for i in self._library_repo.list_all() if i.enabled]
                enabled_count = len(enabled_items)
                watched_enabled = sum(1 for i in enabled_items if i.play_count > 0)

            return AchievementContext(
                total_detections=total_detections,
                total_meme_plays=total_plays,
                today_meme_plays=today_plays,
                legendary_seen=legendary_seen,
                enabled_library_count=enabled_count,
                watched_enabled_count=watched_enabled,
                clean_focus_rounds_streak=self._session_clean_focus_rounds,
                used_gestures=frozenset(used_gestures),
                night_owl_triggered=night_owl,
            )

    def evaluate_all(self) -> list[UnlockedAchievementRecord]:
        """Evaluate every achievement rule and unlock any newly satisfied ones without duplicates."""
        ctx = self.build_context()
        newly_unlocked: list[UnlockedAchievementRecord] = []

        for defn in self._definitions:
            if not defn.condition_fn(ctx):
                continue
            record, created = self._repo.unlock_once(
                achievement_id=defn.achievement_id,
                title_en=defn.title_en,
                title_ar=defn.title_ar,
                description_en=defn.description_en,
                description_ar=defn.description_ar,
                category=defn.category,
                icon=defn.icon,
                details={"progress": defn.progress_fn(ctx), "target": defn.target},
                unlocked_at=self._now_fn().isoformat(timespec="seconds"),
            )
            if not created:
                continue

            newly_unlocked.append(record)
            self._logger.info("Achievement unlocked: %s (%s)", defn.title_en, defn.achievement_id)
            self.push_toast(
                toast_type="achievement",
                title_en=f"Achievement Unlocked: {defn.title_en}",
                title_ar=f"إنجاز جديد: {defn.title_ar}",
                message_en=defn.description_en,
                message_ar=defn.description_ar,
                icon=defn.icon,
                extra={"achievement_id": defn.achievement_id},
            )
            if self._event_bus is not None:
                self._event_bus.publish(
                    "achievement.unlocked",
                    payload={
                        "achievement_id": defn.achievement_id,
                        "title_en": defn.title_en,
                        "title_ar": defn.title_ar,
                        "description_en": defn.description_en,
                        "description_ar": defn.description_ar,
                        "icon": defn.icon,
                        "unlocked_at": record.unlocked_at,
                    },
                    source="achievements",
                )

        return newly_unlocked

    def list_achievements(self) -> dict[str, Any]:
        """Return full achievement catalog merged with unlock timestamps and live progress."""
        ctx = self.build_context()
        unlocked_records = self._repo.list_unlocked()
        unlocked_map = {r.achievement_id: r for r in unlocked_records}
        items: list[dict[str, Any]] = []
        unlocked_count = 0

        for defn in self._definitions:
            rec = unlocked_map.get(defn.achievement_id)
            is_unlocked = rec is not None
            unlocked_count += int(is_unlocked)
            progress_val = defn.target if is_unlocked else min(defn.target, defn.progress_fn(ctx))
            items.append(
                {
                    "id": defn.achievement_id,
                    "title_en": defn.title_en,
                    "title_ar": defn.title_ar,
                    "description_en": defn.description_en,
                    "description_ar": defn.description_ar,
                    "category": defn.category,
                    "icon": defn.icon,
                    "unlocked": is_unlocked,
                    "unlocked_at": rec.unlocked_at if rec is not None else None,
                    "progress": progress_val,
                    "target": defn.target,
                    "percent": int(round((progress_val / max(1, defn.target)) * 100)),
                }
            )

        return {
            "total": len(self._definitions),
            "unlocked_count": unlocked_count,
            "items": items,
            "history": [
                {
                    "id": r.achievement_id,
                    "title_en": r.title_en,
                    "title_ar": r.title_ar,
                    "icon": r.icon,
                    "unlocked_at": r.unlocked_at,
                }
                for r in unlocked_records
            ],
        }
