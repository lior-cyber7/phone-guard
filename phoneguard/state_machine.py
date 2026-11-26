"""Detection state machine with anti-flicker confirmation and time-based hysteresis."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
import threading
import time
from typing import Optional

from phoneguard.detector import DetectionResult
from phoneguard.event_bus import EventBus


class DetectorState(str, Enum):
    IDLE = "IDLE"
    DETECTING = "DETECTING"
    PLAYING = "PLAYING"
    COOLDOWN = "COOLDOWN"
    PAUSED = "PAUSED"
    FOCUS_LOCKED = "FOCUS_LOCKED"


@dataclass(frozen=True)
class StateTransition:
    previous_state: DetectorState
    current_state: DetectorState
    reason: str
    timestamp: float
    confidence: float = 0.0
    confirmations: int = 0


class DetectionStateMachine:
    """Anti-flicker state machine driven by fresh detection results and monotonic timestamps."""

    def __init__(
        self,
        confirm_frames: int = 8,
        absence_timeout_sec: float = 3.0,
        cooldown_sec: float = 10.0,
        event_bus: Optional[EventBus] = None,
        initial_state: DetectorState = DetectorState.IDLE,
        clock_fn=time.monotonic,
    ) -> None:
        self._lock = threading.RLock()
        self._event_bus = event_bus
        self._clock = clock_fn
        self._logger = logging.getLogger("phoneguard.state_machine")
        self._state = initial_state
        self._consecutive_confirmations = 0
        self._last_fresh_frame_id = 0
        self._last_seen_at: Optional[float] = None
        self._cooldown_started_at: Optional[float] = None
        self._focus_locked = initial_state == DetectorState.FOCUS_LOCKED
        self.apply_config(confirm_frames=confirm_frames, absence_timeout_sec=absence_timeout_sec, cooldown_sec=cooldown_sec)

    @property
    def state(self) -> DetectorState:
        with self._lock:
            return self._state

    @property
    def consecutive_confirmations(self) -> int:
        with self._lock:
            return self._consecutive_confirmations

    def apply_config(self, *, confirm_frames: int, absence_timeout_sec: float, cooldown_sec: float) -> None:
        if confirm_frames < 1:
            raise ValueError("confirm_frames must be >= 1.")
        if absence_timeout_sec < 0 or cooldown_sec < 0:
            raise ValueError("absence_timeout_sec and cooldown_sec must be >= 0.")
        with self._lock:
            self._confirm_frames = int(confirm_frames)
            self._absence_timeout_sec = float(absence_timeout_sec)
            self._cooldown_sec = float(cooldown_sec)

    def _transition(
        self,
        new_state: DetectorState,
        reason: str,
        now: float,
        confidence: float = 0.0,
    ) -> Optional[StateTransition]:
        if new_state == self._state:
            return None
        prev = self._state
        self._state = new_state
        transition = StateTransition(prev, new_state, reason, now, confidence, self._consecutive_confirmations)
        self._logger.info(
            "State %s -> %s (%s, conf=%.2f, confirmations=%d)",
            prev.value, new_state.value, reason, confidence, self._consecutive_confirmations,
        )
        if self._event_bus is not None:
            self._event_bus.publish(
                "state.changed",
                payload={
                    "previous_state": prev.value,
                    "current_state": new_state.value,
                    "reason": reason,
                    "confidence": confidence,
                    "confirmations": self._consecutive_confirmations,
                },
                source="state_machine",
            )
        return transition

    def _finish_playing(self, reason: str, now: float) -> StateTransition:
        self._consecutive_confirmations = 0
        self._last_seen_at = None
        if self._cooldown_sec > 0:
            self._cooldown_started_at = now
            transition = self._transition(DetectorState.COOLDOWN, reason=reason, now=now)
        else:
            self._cooldown_started_at = None
            transition = self._transition(DetectorState.IDLE, reason=reason, now=now)
        assert transition is not None
        return transition

    def _check_timers(self, now: float) -> Optional[StateTransition]:
        if self._state == DetectorState.COOLDOWN:
            if self._cooldown_started_at is not None and (now - self._cooldown_started_at) >= self._cooldown_sec:
                self._cooldown_started_at = None
                return self._transition(DetectorState.IDLE, reason="cooldown_expired", now=now)
        elif self._state == DetectorState.PLAYING:
            if self._last_seen_at is not None and (now - self._last_seen_at) >= self._absence_timeout_sec:
                return self._finish_playing(reason="phone_absent_timeout", now=now)
        return None

    def update(self, result: DetectionResult, now: Optional[float] = None) -> Optional[StateTransition]:
        """Advance the state machine using ``result`` and current monotonic timestamp ``now``."""
        current_time = self._clock() if now is None else float(now)
        with self._lock:
            if self._state in {DetectorState.PAUSED, DetectorState.FOCUS_LOCKED}:
                return None

            fresh_unseen = result.is_fresh and result.frame_id > self._last_fresh_frame_id
            if fresh_unseen:
                self._last_fresh_frame_id = result.frame_id

            if self._state == DetectorState.PLAYING and fresh_unseen and result.pickup_candidate:
                self._last_seen_at = current_time
                return None

            if self._state in {DetectorState.COOLDOWN, DetectorState.PLAYING}:
                return self._check_timers(current_time)

            if not fresh_unseen:
                return None

            if result.pickup_candidate:
                self._consecutive_confirmations += 1
                self._last_seen_at = current_time
                if self._consecutive_confirmations >= self._confirm_frames:
                    return self._transition(DetectorState.PLAYING, "phone_pickup_confirmed", current_time, result.confidence)
                if self._state == DetectorState.IDLE:
                    return self._transition(DetectorState.DETECTING, "phone_candidate_seen", current_time, result.confidence)
                return None

            self._consecutive_confirmations = 0
            self._last_seen_at = None
            if self._state == DetectorState.DETECTING:
                return self._transition(DetectorState.IDLE, "detection_flicker_reset", current_time)
            return None

    def tick(self, now: Optional[float] = None) -> Optional[StateTransition]:
        """Advance time-driven transitions even when no fresh camera frame is arriving."""
        current_time = self._clock() if now is None else float(now)
        with self._lock:
            return self._check_timers(current_time)

    def notify_playback_finished(self, now: Optional[float] = None) -> Optional[StateTransition]:
        current_time = self._clock() if now is None else float(now)
        with self._lock:
            if self._state != DetectorState.PLAYING:
                return None
            return self._finish_playing(reason="playback_finished", now=current_time)

    def pause(self, reason: str = "paused", now: Optional[float] = None) -> Optional[StateTransition]:
        current_time = self._clock() if now is None else float(now)
        with self._lock:
            self._consecutive_confirmations = 0
            self._last_seen_at = None
            self._cooldown_started_at = None
            return self._transition(DetectorState.PAUSED, reason=reason, now=current_time)

    def resume(self, reason: str = "resumed", now: Optional[float] = None) -> Optional[StateTransition]:
        current_time = self._clock() if now is None else float(now)
        with self._lock:
            if self._state != DetectorState.PAUSED:
                return None
            return self._transition(DetectorState.FOCUS_LOCKED if self._focus_locked else DetectorState.IDLE, reason=reason, now=current_time)

    def lock_focus(self, reason: str = "focus_locked", now: Optional[float] = None) -> Optional[StateTransition]:
        current_time = self._clock() if now is None else float(now)
        with self._lock:
            self._focus_locked = True
            self._consecutive_confirmations = 0
            self._last_seen_at = None
            self._cooldown_started_at = None
            return self._transition(DetectorState.FOCUS_LOCKED, reason=reason, now=current_time)

    def unlock_focus(self, reason: str = "focus_unlocked", now: Optional[float] = None) -> Optional[StateTransition]:
        current_time = self._clock() if now is None else float(now)
        with self._lock:
            self._focus_locked = False
            if self._state != DetectorState.FOCUS_LOCKED:
                return None
            return self._transition(DetectorState.IDLE, reason=reason, now=current_time)
