"""Configurable Pomodoro Focus Mode manager with phone suppression, breaks, streaks, and DB persistence."""

from __future__ import annotations

from dataclasses import replace
from enum import Enum
import logging
import threading
import time
from typing import Any, Callable, Optional

from phoneguard.config import FocusConfig
from phoneguard.database import FocusRepository
from phoneguard.event_bus import Event, EventBus


class FocusPhase(str, Enum):
    """Lifecycle states of the Pomodoro focus timer."""

    IDLE = "idle"
    FOCUS = "focus"
    SHORT_BREAK = "short_break"
    LONG_BREAK = "long_break"
    PAUSED = "paused"


_INT_BOUNDS = {
    "focus_minutes": (1, 180),
    "short_break_minutes": (1, 60),
    "long_break_minutes": (1, 120),
    "rounds_before_long_break": (1, 12),
}


class FocusModeManager:
    """Manages Pomodoro focus/break rounds, phone detection suppression, interruptions, and streaks."""

    def __init__(
        self,
        config: FocusConfig,
        focus_repo: Optional[FocusRepository] = None,
        event_bus: Optional[EventBus] = None,
        clock_fn: Callable[[], float] = time.monotonic,
        auto_tick: bool = False,
    ) -> None:
        self._config = config
        self._repo = focus_repo
        self._event_bus = event_bus
        self._clock = clock_fn
        self._logger = logging.getLogger("phoneguard.focus")
        self._lock = threading.RLock()

        self._phase = FocusPhase.IDLE
        self._paused_from: Optional[FocusPhase] = None
        self._phase_started_at: Optional[float] = None
        self._phase_duration_sec: int = 0
        self._remaining_on_pause_sec: float = 0.0
        self._current_session_id: Optional[int] = None

        self._current_round: int = 1
        self._completed_rounds: int = 0
        self._completed_focus_sessions: int = 0
        self._completed_break_sessions: int = 0
        self._current_streak: int = 0
        self._best_streak: int = 0
        self._clean_rounds_streak: int = 0
        self._round_interruptions: int = 0
        self._total_interruptions: int = 0
        self._last_interruption_at: Optional[float] = None
        self._last_gentle_reminder_at: Optional[float] = None

        self._ticker_stop = threading.Event()
        self._ticker_thread: Optional[threading.Thread] = None
        self._bus_unsub: Optional[Callable[[], None]] = (
            self._event_bus.subscribe("detection.phone_confirmed", self._on_phone_confirmed_event)
            if self._event_bus is not None
            else None
        )

        if auto_tick:
            self.start_ticker()

    @property
    def config(self) -> FocusConfig:
        with self._lock:
            return self._config

    @property
    def phase(self) -> FocusPhase:
        with self._lock:
            return self._phase

    @property
    def active_mode(self) -> FocusPhase:
        """Return underlying focus/break phase even when paused."""
        with self._lock:
            return self._paused_from if (self._phase == FocusPhase.PAUSED and self._paused_from is not None) else self._phase

    def update_config(
        self,
        *,
        focus_minutes: Optional[int] = None,
        short_break_minutes: Optional[int] = None,
        long_break_minutes: Optional[int] = None,
        rounds_before_long_break: Optional[int] = None,
        phone_behavior_during_focus: Optional[str] = None,
        break_fun_enabled: Optional[bool] = None,
        break_allow_memes: Optional[bool] = None,
        hotkey_toggle: Optional[str] = None,
    ) -> FocusConfig:
        with self._lock:
            updates: dict[str, Any] = {}
            int_vals = {
                "focus_minutes": focus_minutes,
                "short_break_minutes": short_break_minutes,
                "long_break_minutes": long_break_minutes,
                "rounds_before_long_break": rounds_before_long_break,
            }
            for name, raw in int_vals.items():
                if raw is not None:
                    val = int(raw)
                    lo, hi = _INT_BOUNDS[name]
                    if not (lo <= val <= hi):
                        raise ValueError(f"{name} must be between {lo} and {hi}.")
                    updates[name] = val

            if phone_behavior_during_focus is not None:
                beh = str(phone_behavior_during_focus).strip().lower()
                if beh not in {"silent", "gentle_reminder"}:
                    raise ValueError("phone_behavior_during_focus must be 'silent' or 'gentle_reminder'.")
                updates["phone_behavior_during_focus"] = beh
            if break_fun_enabled is not None:
                updates["break_fun_enabled"] = bool(break_fun_enabled)
            if break_allow_memes is not None:
                updates["break_allow_memes"] = bool(break_allow_memes)
            if hotkey_toggle is not None:
                updates["hotkey_toggle"] = str(hotkey_toggle).strip().lower()

            self._config = replace(self._config, **updates)
            return self._config

    def start_ticker(self) -> None:
        with self._lock:
            if self._ticker_thread is not None and self._ticker_thread.is_alive():
                return
            self._ticker_stop.clear()
            self._ticker_thread = threading.Thread(target=self._tick_loop, name="FocusTicker", daemon=True)
            self._ticker_thread.start()

    def stop_ticker(self) -> None:
        self._ticker_stop.set()
        thread = self._ticker_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._ticker_thread = None

    def shutdown(self) -> None:
        self.stop_ticker()
        if self._bus_unsub is not None:
            try:
                self._bus_unsub()
            except Exception:
                pass
            self._bus_unsub = None
        self.stop()

    def _tick_loop(self) -> None:
        while not self._ticker_stop.wait(timeout=0.5):
            try:
                self.tick()
            except Exception:
                self._logger.exception("Error in focus mode background tick.")

    def _publish(self, name: str, payload: dict[str, Any]) -> None:
        if self._event_bus is not None:
            self._event_bus.publish(name, payload=payload, source="focus")

    def should_suppress_playback(self) -> bool:
        """Return True whenever normal meme playback must be suppressed."""
        with self._lock:
            mode = self.active_mode
            if mode == FocusPhase.FOCUS:
                return True
            if mode in {FocusPhase.SHORT_BREAK, FocusPhase.LONG_BREAK}:
                return not (self._config.break_fun_enabled and self._config.break_allow_memes)
            return False

    def _begin_phase(self, phase: FocusPhase, now: float) -> None:
        minutes_map = {
            FocusPhase.FOCUS: self._config.focus_minutes,
            FocusPhase.SHORT_BREAK: self._config.short_break_minutes,
            FocusPhase.LONG_BREAK: self._config.long_break_minutes,
        }
        duration_sec = int(minutes_map.get(phase, 0)) * 60

        self._phase = phase
        self._paused_from = None
        self._phase_started_at = now
        self._phase_duration_sec = duration_sec
        self._remaining_on_pause_sec = float(duration_sec)
        self._round_interruptions = 0

        if self._repo is not None and phase != FocusPhase.IDLE:
            rec = self._repo.create_session(
                mode=phase.value,
                planned_duration_sec=duration_sec,
                round_number=self._current_round,
            )
            self._current_session_id = rec.id
        else:
            self._current_session_id = None

        self._publish(
            "focus.phase_changed",
            {
                "phase": phase.value,
                "round": self._current_round,
                "planned_duration_sec": duration_sec,
                "suppress_playback": self.should_suppress_playback(),
            },
        )

    def _close_active_session(self, status: str, now: float) -> None:
        if self._current_session_id is not None and self._repo is not None:
            self._repo.finish_session(
                self._current_session_id,
                status=status,
                actual_duration_sec=int(round(self._elapsed_locked(now))),
                phone_interruptions=self._round_interruptions,
            )
            self._current_session_id = None

    def _elapsed_locked(self, now: float) -> float:
        if self._phase == FocusPhase.IDLE:
            return 0.0
        if self._phase == FocusPhase.PAUSED:
            return max(0.0, float(self._phase_duration_sec) - self._remaining_on_pause_sec)
        if self._phase_started_at is None:
            return 0.0
        return max(0.0, min(float(self._phase_duration_sec), now - self._phase_started_at))

    def remaining_seconds(self, now: Optional[float] = None) -> int:
        current = self._clock() if now is None else float(now)
        with self._lock:
            if self._phase == FocusPhase.IDLE or (self._phase != FocusPhase.PAUSED and self._phase_started_at is None):
                return 0
            if self._phase == FocusPhase.PAUSED:
                return max(0, int(round(self._remaining_on_pause_sec)))
            rem = float(self._phase_duration_sec) - max(0.0, current - self._phase_started_at)  # type: ignore[operator]
            return max(0, int(round(rem)))

    def start(self, now: Optional[float] = None) -> dict[str, Any]:
        current = self._clock() if now is None else float(now)
        with self._lock:
            if self._phase == FocusPhase.PAUSED:
                return self.resume(now=current)
            if self._phase != FocusPhase.IDLE:
                return self.get_status(now=current)
            self._current_round = 1
            self._begin_phase(FocusPhase.FOCUS, now=current)
            self._publish(
                "focus.started",
                {
                    "phase": self._phase.value,
                    "round": self._current_round,
                    "suppress_playback": self.should_suppress_playback(),
                },
            )
            return self.get_status(now=current)

    def pause(self, now: Optional[float] = None) -> dict[str, Any]:
        current = self._clock() if now is None else float(now)
        with self._lock:
            if self._phase in {FocusPhase.IDLE, FocusPhase.PAUSED}:
                return self.get_status(now=current)
            self._remaining_on_pause_sec = max(0.0, float(self._phase_duration_sec) - self._elapsed_locked(current))
            self._paused_from = self._phase
            self._phase = FocusPhase.PAUSED
            self._publish(
                "focus.paused",
                {
                    "paused_from": self._paused_from.value,
                    "remaining_sec": int(round(self._remaining_on_pause_sec)),
                    "suppress_playback": self.should_suppress_playback(),
                },
            )
            return self.get_status(now=current)

    def resume(self, now: Optional[float] = None) -> dict[str, Any]:
        current = self._clock() if now is None else float(now)
        with self._lock:
            if self._phase != FocusPhase.PAUSED or self._paused_from is None:
                return self.get_status(now=current)
            target_phase = self._paused_from
            self._paused_from = None
            self._phase = target_phase
            elapsed_before_pause = max(0.0, float(self._phase_duration_sec) - self._remaining_on_pause_sec)
            self._phase_started_at = current - elapsed_before_pause
            self._publish(
                "focus.resumed",
                {
                    "phase": target_phase.value,
                    "remaining_sec": self.remaining_seconds(now=current),
                    "suppress_playback": self.should_suppress_playback(),
                },
            )
            return self.get_status(now=current)

    def stop(self, now: Optional[float] = None) -> dict[str, Any]:
        current = self._clock() if now is None else float(now)
        with self._lock:
            if self._phase == FocusPhase.IDLE:
                return self.get_status(now=current)
            self._close_active_session("stopped", now=current)
            self._phase = FocusPhase.IDLE
            self._paused_from = None
            self._phase_started_at = None
            self._phase_duration_sec = 0
            self._remaining_on_pause_sec = 0.0
            self._publish(
                "focus.stopped",
                {"completed_rounds": self._completed_rounds, "suppress_playback": False},
            )
            return self.get_status(now=current)

    def handle_hotkey(self, now: Optional[float] = None) -> dict[str, Any]:
        """Toggle focus mode via configured hotkey: IDLE -> start, active -> pause, PAUSED -> resume."""
        current = self._clock() if now is None else float(now)
        with self._lock:
            if self._phase == FocusPhase.IDLE:
                return self.start(now=current)
            if self._phase == FocusPhase.PAUSED:
                return self.resume(now=current)
            return self.pause(now=current)

    def skip_phase(self, now: Optional[float] = None) -> dict[str, Any]:
        """Advance immediately to the next focus/break phase."""
        current = self._clock() if now is None else float(now)
        with self._lock:
            if self._phase == FocusPhase.IDLE:
                return self.start(now=current)
            if self._phase == FocusPhase.PAUSED and self._paused_from is not None:
                self._phase = self._paused_from
                self._paused_from = None
            self._complete_current_phase(completed=True, now=current)
            return self.get_status(now=current)

    def _complete_current_phase(self, *, completed: bool, now: float) -> None:
        prev_phase = self._phase
        self._close_active_session("completed" if completed else "stopped", now=now)

        if prev_phase == FocusPhase.FOCUS:
            self._completed_rounds += 1
            self._completed_focus_sessions += 1
            clean_round = self._round_interruptions == 0
            if clean_round:
                self._current_streak += 1
                self._clean_rounds_streak += 1
                self._best_streak = max(self._best_streak, self._current_streak)
            else:
                self._current_streak = 0
                self._clean_rounds_streak = 0

            self._publish(
                "focus.round_completed",
                {
                    "round": self._current_round,
                    "completed_rounds": self._completed_rounds,
                    "interruptions": self._round_interruptions,
                    "clean_round": clean_round,
                    "current_streak": self._current_streak,
                    "clean_rounds_streak": self._clean_rounds_streak,
                },
            )
            next_phase = (
                FocusPhase.LONG_BREAK
                if self._current_round % self._config.rounds_before_long_break == 0
                else FocusPhase.SHORT_BREAK
            )
            self._begin_phase(next_phase, now=now)
        elif prev_phase in {FocusPhase.SHORT_BREAK, FocusPhase.LONG_BREAK}:
            self._completed_break_sessions += 1
            self._current_round += 1
            self._begin_phase(FocusPhase.FOCUS, now=now)

    def tick(self, now: Optional[float] = None) -> dict[str, Any]:
        """Advance focus timer and trigger automatic focus <-> break transitions."""
        current = self._clock() if now is None else float(now)
        with self._lock:
            if (
                self._phase not in {FocusPhase.IDLE, FocusPhase.PAUSED}
                and self._phase_started_at is not None
                and (current - self._phase_started_at) >= self._phase_duration_sec
            ):
                self._complete_current_phase(completed=True, now=current)
            return self.get_status(now=current)

    def _on_phone_confirmed_event(self, event: Event) -> None:
        self.handle_phone_detected(confidence=float(event.payload.get("confidence", 0.0)))

    def handle_phone_detected(self, confidence: float = 0.0, now: Optional[float] = None) -> dict[str, Any]:
        """Record a phone interruption during Focus and emit silent log or gentle reminder."""
        current = self._clock() if now is None else float(now)
        with self._lock:
            if self.active_mode != FocusPhase.FOCUS:
                return {"handled": False, "suppressed": False, "behavior": "normal"}

            behavior = self._config.phone_behavior_during_focus
            if self._last_interruption_at is not None and 0.0 < (current - self._last_interruption_at) < 1.5:
                return {"handled": True, "suppressed": True, "behavior": behavior, "debounced": True}

            self._last_interruption_at = current
            self._round_interruptions += 1
            self._total_interruptions += 1
            self._clean_rounds_streak = 0
            if self._current_session_id is not None and self._repo is not None:
                self._repo.increment_interruptions(self._current_session_id)

            self._publish(
                "focus.phone_interruption",
                {
                    "round": self._current_round,
                    "round_interruptions": self._round_interruptions,
                    "total_interruptions": self._total_interruptions,
                    "behavior": behavior,
                    "confidence": float(confidence),
                },
            )
            if behavior == "gentle_reminder":
                self._last_gentle_reminder_at = current
                self._publish(
                    "focus.gentle_reminder",
                    {
                        "message_en": "Focus mode is active — gently put your phone aside.",
                        "message_ar": "وضع التركيز مفعّل — ضع الهاتف جانباً بهدوء وأكمل جولتك.",
                        "round": self._current_round,
                        "interruptions": self._round_interruptions,
                    },
                )

            return {
                "handled": True,
                "suppressed": True,
                "behavior": behavior,
                "round_interruptions": self._round_interruptions,
                "total_interruptions": self._total_interruptions,
            }

    def get_status(self, now: Optional[float] = None) -> dict[str, Any]:
        current = self._clock() if now is None else float(now)
        with self._lock:
            rem = self.remaining_seconds(now=current)
            elapsed = int(round(self._elapsed_locked(current)))
            planned = int(self._phase_duration_sec)
            recent_sessions = (
                [
                    {
                        "id": s.id,
                        "mode": s.mode,
                        "round_number": s.round_number,
                        "planned_duration_sec": s.planned_duration_sec,
                        "actual_duration_sec": s.actual_duration_sec,
                        "status": s.status,
                        "phone_interruptions": s.phone_interruptions,
                        "started_at": s.started_at,
                    }
                    for s in self._repo.list_recent(limit=12)
                ]
                if self._repo is not None
                else []
            )
            return {
                "phase": self._phase.value,
                "active_mode": self.active_mode.value,
                "is_active": self._phase != FocusPhase.IDLE,
                "is_paused": self._phase == FocusPhase.PAUSED,
                "suppress_playback": self.should_suppress_playback(),
                "current_round": self._current_round,
                "rounds_before_long_break": self._config.rounds_before_long_break,
                "remaining_sec": rem,
                "remaining_formatted": f"{rem // 60:02d}:{rem % 60:02d}",
                "planned_sec": planned,
                "elapsed_sec": elapsed,
                "progress": round(min(1.0, elapsed / planned), 4) if planned > 0 else 0.0,
                "completed_rounds": self._completed_rounds,
                "completed_focus_sessions": self._completed_focus_sessions,
                "completed_break_sessions": self._completed_break_sessions,
                "current_streak": self._current_streak,
                "best_streak": self._best_streak,
                "clean_rounds_streak": self._clean_rounds_streak,
                "round_interruptions": self._round_interruptions,
                "total_interruptions": self._total_interruptions,
                "config": {
                    "focus_minutes": self._config.focus_minutes,
                    "short_break_minutes": self._config.short_break_minutes,
                    "long_break_minutes": self._config.long_break_minutes,
                    "rounds_before_long_break": self._config.rounds_before_long_break,
                    "phone_behavior_during_focus": self._config.phone_behavior_during_focus,
                    "break_fun_enabled": self._config.break_fun_enabled,
                    "break_allow_memes": self._config.break_allow_memes,
                    "hotkey_toggle": self._config.hotkey_toggle,
                },
                "recent_sessions": recent_sessions,
            }
