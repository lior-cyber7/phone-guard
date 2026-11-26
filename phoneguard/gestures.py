"""Optional MediaPipe Hands gesture recognition and hold/cooldown state tracking (Phase 4)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
import math
import threading
import time
from typing import Any, Callable, Optional, Sequence

from phoneguard.camera import FrameSnapshot, HoldLatchTracker, bgr_to_rgb
from phoneguard.config import GesturesConfig
from phoneguard.event_bus import EventBus


class GestureType(str, Enum):
    NONE = "NONE"
    OPEN_PALM = "OPEN_PALM"
    PEACE_SIGN = "PEACE_SIGN"
    FIST = "FIST"
    THUMBS_UP = "THUMBS_UP"


@dataclass(frozen=True)
class GestureObservation:
    frame_id: int
    timestamp: float
    is_fresh: bool
    gesture: GestureType
    confidence: float
    hold_progress: float = 0.0
    triggered: bool = False
    reason: str = ""


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _is_finger_extended(pts: Sequence[tuple[float, float]], tip: int, pip: int, mcp: int) -> bool:
    wrist = pts[0]
    return _dist(pts[tip], wrist) > _dist(pts[pip], wrist) * 1.12 and _dist(pts[tip], pts[mcp]) > _dist(pts[pip], pts[mcp]) * 1.05


def _is_finger_curled(pts: Sequence[tuple[float, float]], tip: int, pip: int) -> bool:
    wrist = pts[0]
    return _dist(pts[tip], wrist) < _dist(pts[pip], wrist) * 1.02


def classify_hand_landmarks(
    landmarks: Sequence[Any],
    handedness_score: float = 1.0,
    min_confidence: float = 0.65,
) -> tuple[GestureType, float]:
    """Classify 21 hand landmarks into OPEN_PALM, PEACE_SIGN, FIST, THUMBS_UP, or NONE."""
    if handedness_score < min_confidence:
        return GestureType.NONE, float(handedness_score)

    pts = [(float(lm.x), float(lm.y)) if hasattr(lm, "x") and hasattr(lm, "y") else (float(lm[0]), float(lm[1])) for lm in landmarks]
    if len(pts) < 21:
        return GestureType.NONE, 0.0

    ext = {idx: _is_finger_extended(pts, idx, idx - 2, idx - 3) for idx in (8, 12, 16, 20)}
    curled = {idx: _is_finger_curled(pts, idx, idx - 2) for idx in (8, 12, 16, 20)}
    thumb_spread = _dist(pts[4], pts[17]) > _dist(pts[3], pts[17]) * 1.15
    thumb_upward = pts[4][1] < pts[3][1] - 0.03 and pts[3][1] < pts[2][1] and pts[4][1] < pts[5][1]

    if all(ext.values()) and thumb_spread:
        return GestureType.OPEN_PALM, float(handedness_score)
    if ext[8] and ext[12] and curled[16] and curled[20]:
        return GestureType.PEACE_SIGN, float(handedness_score)
    if all(curled.values()):
        return (GestureType.THUMBS_UP if thumb_upward else GestureType.FIST), float(handedness_score)
    return GestureType.NONE, float(handedness_score)


class GestureTracker:
    """Tracks stability frames, hold duration, per-gesture cooldowns, and release latching."""

    def __init__(
        self,
        config: GesturesConfig,
        event_bus: Optional[EventBus] = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._event_bus = event_bus
        self._clock = clock_fn
        self._logger = logging.getLogger("phoneguard.gestures")
        self._lock = threading.RLock()
        self._state = HoldLatchTracker()

    def reset(self) -> None:
        with self._lock:
            self._state.reset()

    def apply_config(self, config: GesturesConfig) -> None:
        with self._lock:
            self._config = config
            if not config.enabled:
                self._state.reset()

    def _publish(self, event_name: str, payload: dict[str, Any]) -> None:
        if self._event_bus is not None:
            self._event_bus.publish(event_name, payload=payload, source="gestures")

    def update(
        self,
        gesture: GestureType,
        confidence: float,
        frame_id: int,
        is_fresh: bool = True,
        now: Optional[float] = None,
    ) -> GestureObservation:
        current_time = self._clock() if now is None else float(now)
        with self._lock:
            if not self._config.enabled:
                self._state.reset()
                return GestureObservation(frame_id, current_time, is_fresh, GestureType.NONE, 0.0, reason="gestures_disabled")

            if not self._state.mark_fresh(frame_id, is_fresh):
                cand = self._state.candidate if isinstance(self._state.candidate, GestureType) else GestureType.NONE
                return GestureObservation(frame_id, current_time, False, cand, confidence, reason="stale_or_skipped")

            if gesture != GestureType.NONE and gesture.value not in self._config.enabled_gestures:
                gesture = GestureType.NONE
            if self._state.latched is not None and gesture != self._state.latched:
                self._state.latched = None

            if gesture == GestureType.NONE:
                had_candidate = self._state.candidate not in (None, GestureType.NONE)
                self._state.reset()
                self._state.candidate = GestureType.NONE
                if had_candidate:
                    self._publish("gesture.indicator", {"gesture": GestureType.NONE.value, "hold_progress": 0.0, "active": False})
                return GestureObservation(frame_id, current_time, True, GestureType.NONE, confidence, reason="no_gesture")

            if self._state.latched == gesture:
                return GestureObservation(frame_id, current_time, True, gesture, confidence, 1.0, False, "latched_until_released")

            if current_time < self._state.cooldown_until.get(gesture, 0.0):
                return GestureObservation(frame_id, current_time, True, gesture, confidence, 0.0, False, "cooldown_active")

            self._state.step_candidate(gesture, current_time)
            assert self._state.hold_started_at is not None
            held_sec = max(0.0, current_time - self._state.hold_started_at)
            hold_req = self._config.hold_duration_sec
            hold_progress = 1.0 if hold_req <= 0 else min(1.0, held_sec / hold_req)

            self._publish(
                "gesture.indicator",
                {
                    "gesture": gesture.value,
                    "confidence": round(confidence, 3),
                    "hold_progress": round(hold_progress, 3),
                    "stability": self._state.stability_count,
                    "active": True,
                },
            )

            if self._state.stability_count >= self._config.stability_frames and held_sec >= hold_req:
                self._state.latched = gesture
                self._state.cooldown_until[gesture] = current_time + self._config.cooldown_sec
                self._state.stability_count = 0
                self._state.hold_started_at = None
                self._logger.info("Gesture recognized: %s (conf=%.2f, held=%.2fs)", gesture.value, confidence, held_sec)
                self._publish(
                    "gesture.recognized",
                    {"gesture": gesture.value, "confidence": round(confidence, 3), "held_sec": round(held_sec, 3), "frame_id": frame_id},
                )
                return GestureObservation(frame_id, current_time, True, gesture, confidence, 1.0, True, "recognized")

            return GestureObservation(frame_id, current_time, True, gesture, confidence, hold_progress, False, "holding")


def _create_mediapipe_hands(config: GesturesConfig) -> Any:
    try:
        import mediapipe as mp  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("MediaPipe is not installed. Install 'mediapipe>=0.10.14' to enable hand gestures.") from exc
    return mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=config.min_detection_confidence,
        min_tracking_confidence=config.min_tracking_confidence,
    )


class GestureRecognizer:
    """Runs MediaPipe Hands on shared camera frames without blocking capture or playback."""

    def __init__(
        self,
        config: GesturesConfig,
        event_bus: Optional[EventBus] = None,
        hands_factory: Optional[Callable[[GesturesConfig], Any]] = None,
        cv2_module: Any = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._hands_factory = hands_factory or _create_mediapipe_hands
        self._cv2 = cv2_module
        self._clock = clock_fn
        self._logger = logging.getLogger("phoneguard.gestures")
        self.tracker = GestureTracker(config, event_bus=event_bus, clock_fn=clock_fn)
        self._hands: Any = None
        self._unavailable = False
        self._seen_frames = 0
        self._lock = threading.RLock()

    @property
    def is_enabled(self) -> bool:
        with self._lock:
            return self._config.enabled and not self._unavailable

    def apply_config(self, config: GesturesConfig) -> None:
        with self._lock:
            self._config = config
        self.tracker.apply_config(config)
        if not config.enabled:
            self.close()

    def _ensure_hands(self) -> bool:
        if not self._config.enabled or self._unavailable:
            return False
        if self._hands is not None:
            return True
        try:
            self._hands = self._hands_factory(self._config)
            return True
        except Exception as exc:
            self._unavailable = True
            self._logger.warning("Hand gesture recognition disabled (%s).", exc)
            return False

    def analyze(self, snapshot: FrameSnapshot, now: Optional[float] = None) -> GestureObservation:
        current_time = self._clock() if now is None else float(now)
        if not self._config.enabled:
            return self.tracker.update(GestureType.NONE, 0.0, snapshot.frame_id, is_fresh=True, now=current_time)

        with self._lock:
            self._seen_frames += 1
            interval = self._config.process_every_n_frames
            if interval > 1 and ((self._seen_frames - 1) % interval) != 0:
                return self.tracker.update(GestureType.NONE, 0.0, snapshot.frame_id, is_fresh=False, now=current_time)
            if not self._ensure_hands():
                return GestureObservation(snapshot.frame_id, current_time, False, GestureType.NONE, 0.0, reason="mediapipe_unavailable")
            rgb, self._cv2 = bgr_to_rgb(snapshot.frame, self._cv2)
            output = self._hands.process(rgb)

        multi_landmarks = getattr(output, "multi_hand_landmarks", None)
        if not multi_landmarks:
            return self.tracker.update(GestureType.NONE, 0.0, snapshot.frame_id, is_fresh=True, now=current_time)

        first_hand = multi_landmarks[0]
        landmarks = getattr(first_hand, "landmark", first_hand)
        score = 1.0
        handedness = getattr(output, "multi_handedness", None)
        if handedness:
            cls_list = getattr(handedness[0], "classification", None)
            if cls_list:
                score = float(getattr(cls_list[0], "score", 1.0))

        gesture, conf = classify_hand_landmarks(landmarks, handedness_score=score, min_confidence=self._config.min_detection_confidence)
        return self.tracker.update(gesture, conf, snapshot.frame_id, is_fresh=True, now=current_time)

    def close(self) -> None:
        with self._lock:
            hands, self._hands = self._hands, None
        if hands is not None and hasattr(hands, "close"):
            try:
                hands.close()
            except Exception:
                pass
