"""Opt-in head-pose estimation (MediaPipe FaceMesh + OpenCV solvePnP) and event rules (Phase 5)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
import math
import threading
import time
from typing import Any, Callable, Optional, Sequence

from phoneguard.camera import FrameSnapshot, HoldLatchTracker, bgr_to_rgb
from phoneguard.config import HeadPoseConfig
from phoneguard.event_bus import EventBus


class HeadDirection(str, Enum):
    LOOKING_LEFT = "LOOKING_LEFT"
    LOOKING_RIGHT = "LOOKING_RIGHT"
    LOOKING_UP = "LOOKING_UP"
    LOOKING_DOWN = "LOOKING_DOWN"
    LOOKING_FORWARD = "LOOKING_FORWARD"


_FACE_MODEL_3D = (
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0),
)
FACEMESH_PNP_INDICES = (1, 152, 33, 263, 61, 291)


@dataclass(frozen=True)
class HeadPoseObservation:
    frame_id: int
    timestamp: float
    is_fresh: bool
    face_detected: bool
    direction: HeadDirection
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    confidence: float
    triggered_events: tuple[str, ...] = ()
    reason: str = ""


def classify_head_pose(
    yaw_deg: float,
    pitch_deg: float,
    yaw_threshold_deg: float = 20.0,
    pitch_up_threshold_deg: float = 15.0,
    pitch_down_threshold_deg: float = -15.0,
) -> HeadDirection:
    """Classify yaw/pitch degrees into one of the five HeadDirection states."""
    if abs(yaw_deg) >= yaw_threshold_deg:
        return HeadDirection.LOOKING_LEFT if yaw_deg < 0 else HeadDirection.LOOKING_RIGHT
    if pitch_deg >= pitch_up_threshold_deg:
        return HeadDirection.LOOKING_UP
    if pitch_deg <= pitch_down_threshold_deg:
        return HeadDirection.LOOKING_DOWN
    return HeadDirection.LOOKING_FORWARD


def _rotation_matrix_to_euler_deg(rmat: Any) -> tuple[float, float, float]:
    sy = math.sqrt(float(rmat[0][0]) ** 2 + float(rmat[1][0]) ** 2)
    yaw = math.atan2(-float(rmat[2][0]), sy)
    if sy >= 1e-6:
        pitch = math.atan2(float(rmat[2][1]), float(rmat[2][2]))
        roll = math.atan2(float(rmat[1][0]), float(rmat[0][0]))
    else:
        pitch = math.atan2(-float(rmat[1][2]), float(rmat[1][1]))
        roll = 0.0
    return (math.degrees(yaw), math.degrees(pitch), math.degrees(roll))


def estimate_head_angles_solvepnp(
    face_landmarks: Sequence[Any],
    image_width: int,
    image_height: int,
    cv2_module: Any = None,
    numpy_module: Any = None,
) -> tuple[float, float, float]:
    """Estimate approximate (yaw_deg, pitch_deg, roll_deg) via OpenCV solvePnP."""
    if cv2_module is None:
        import cv2 as cv2_module  # type: ignore
    if numpy_module is None:
        import numpy as numpy_module  # type: ignore

    image_points_list = [
        [
            float(lm.x if hasattr(lm, "x") else lm[0]) * image_width,
            float(lm.y if hasattr(lm, "y") else lm[1]) * image_height,
        ]
        for idx in FACEMESH_PNP_INDICES
        for lm in (face_landmarks[idx],)
    ]
    image_points = numpy_module.array(image_points_list, dtype=numpy_module.float64)
    model_points = numpy_module.array(_FACE_MODEL_3D, dtype=numpy_module.float64)
    focal = float(max(1, image_width))
    camera_matrix = numpy_module.array(
        [[focal, 0.0, image_width / 2.0], [0.0, focal, image_height / 2.0], [0.0, 0.0, 1.0]],
        dtype=numpy_module.float64,
    )
    dist_coeffs = numpy_module.zeros((4, 1), dtype=numpy_module.float64)
    ok, rotation_vec, _ = cv2_module.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs,
        flags=getattr(cv2_module, "SOLVEPNP_ITERATIVE", 0),
    )
    if not ok:
        raise RuntimeError("solvePnP could not converge on face landmarks.")
    rmat, _ = cv2_module.Rodrigues(rotation_vec)
    return _rotation_matrix_to_euler_deg(rmat)


class HeadPoseTracker:
    """Applies stability frames, hold duration, per-rule cooldowns, and latching to head poses."""

    def __init__(
        self,
        config: HeadPoseConfig,
        event_bus: Optional[EventBus] = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._event_bus = event_bus
        self._clock = clock_fn
        self._logger = logging.getLogger("phoneguard.head_pose")
        self._lock = threading.RLock()
        self._state = HoldLatchTracker()

    def apply_config(self, config: HeadPoseConfig) -> None:
        with self._lock:
            self._config = config
            if not (config.enabled and config.explicit_opt_in):
                self._state.reset()

    def _rule_for_direction(self, direction: HeadDirection) -> Optional[str]:
        if direction == HeadDirection.LOOKING_DOWN and self._config.emit_looking_down:
            return "head_pose.looking_down"
        if direction in {HeadDirection.LOOKING_LEFT, HeadDirection.LOOKING_RIGHT, HeadDirection.LOOKING_UP} and self._config.emit_looking_away:
            return "head_pose.looking_away"
        if direction == HeadDirection.LOOKING_FORWARD and self._config.emit_looking_forward:
            return "head_pose.looking_forward"
        return None

    def _publish(self, event_name: str, payload: dict[str, Any]) -> None:
        if self._event_bus is not None:
            self._event_bus.publish(event_name, payload=payload, source="head_pose")

    def update(
        self,
        yaw_deg: float,
        pitch_deg: float,
        roll_deg: float,
        confidence: float,
        frame_id: int,
        face_detected: bool = True,
        is_fresh: bool = True,
        now: Optional[float] = None,
    ) -> HeadPoseObservation:
        current_time = self._clock() if now is None else float(now)
        with self._lock:
            if not (self._config.enabled and self._config.explicit_opt_in):
                return HeadPoseObservation(frame_id, current_time, is_fresh, False, HeadDirection.LOOKING_FORWARD, 0.0, 0.0, 0.0, 0.0, reason="head_pose_disabled")

            if not self._state.mark_fresh(frame_id, is_fresh):
                cand = self._state.candidate if isinstance(self._state.candidate, HeadDirection) else HeadDirection.LOOKING_FORWARD
                return HeadPoseObservation(frame_id, current_time, False, face_detected, cand, yaw_deg, pitch_deg, roll_deg, confidence, reason="stale_or_skipped")

            if not face_detected or confidence < self._config.min_detection_confidence:
                self._state.reset()
                return HeadPoseObservation(frame_id, current_time, True, False, HeadDirection.LOOKING_FORWARD, 0.0, 0.0, 0.0, confidence, reason="no_confident_face")

            direction = classify_head_pose(
                yaw_deg, pitch_deg,
                self._config.yaw_threshold_deg, self._config.pitch_up_threshold_deg, self._config.pitch_down_threshold_deg,
            )
            self._publish(
                "head_pose.updated",
                {"direction": direction.value, "yaw_deg": round(yaw_deg, 2), "pitch_deg": round(pitch_deg, 2), "roll_deg": round(roll_deg, 2), "confidence": round(confidence, 3)},
            )

            rule_event = self._rule_for_direction(direction)
            if self._state.latched is not None and rule_event != self._state.latched:
                self._state.latched = None
            self._state.step_candidate(direction, current_time)

            if rule_event is None:
                return HeadPoseObservation(frame_id, current_time, True, True, direction, yaw_deg, pitch_deg, roll_deg, confidence, reason="no_rule_enabled")
            if self._state.latched == rule_event:
                return HeadPoseObservation(frame_id, current_time, True, True, direction, yaw_deg, pitch_deg, roll_deg, confidence, reason="latched_until_changed")
            if current_time < self._state.cooldown_until.get(rule_event, 0.0):
                return HeadPoseObservation(frame_id, current_time, True, True, direction, yaw_deg, pitch_deg, roll_deg, confidence, reason="cooldown_active")

            assert self._state.hold_started_at is not None
            held_sec = max(0.0, current_time - self._state.hold_started_at)
            if self._state.stability_count >= self._config.stability_frames and held_sec >= self._config.hold_duration_sec:
                self._state.latched = rule_event
                self._state.cooldown_until[rule_event] = current_time + self._config.cooldown_sec
                payload: dict[str, Any] = {
                    "direction": direction.value,
                    "yaw_deg": round(yaw_deg, 2),
                    "pitch_deg": round(pitch_deg, 2),
                    "held_sec": round(held_sec, 3),
                    "mapped_tag": self._config.mapped_tag,
                }
                if self._config.rarity_boost_tier is not None:
                    payload["rarity_boost_tier"] = self._config.rarity_boost_tier
                    payload["rarity_boost_multiplier"] = self._config.rarity_boost_multiplier

                self._logger.info("Head-pose event '%s' triggered (%s, yaw=%.1f, pitch=%.1f)", rule_event, direction.value, yaw_deg, pitch_deg)
                self._publish(rule_event, payload)
                return HeadPoseObservation(frame_id, current_time, True, True, direction, yaw_deg, pitch_deg, roll_deg, confidence, (rule_event,), "event_triggered")

            return HeadPoseObservation(frame_id, current_time, True, True, direction, yaw_deg, pitch_deg, roll_deg, confidence, reason="holding")


def _create_mediapipe_facemesh(config: HeadPoseConfig) -> Any:
    try:
        import mediapipe as mp  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("MediaPipe is not installed. Install 'mediapipe>=0.10.14' to enable head pose estimation.") from exc
    return mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=config.min_detection_confidence,
        min_tracking_confidence=config.min_tracking_confidence,
    )


class HeadPoseEstimator:
    """Opt-in MediaPipe FaceMesh + OpenCV solvePnP head-pose estimator."""

    def __init__(
        self,
        config: HeadPoseConfig,
        event_bus: Optional[EventBus] = None,
        facemesh_factory: Optional[Callable[[HeadPoseConfig], Any]] = None,
        solvepnp_fn: Optional[Callable[[Sequence[Any], int, int], tuple[float, float, float]]] = None,
        cv2_module: Any = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._facemesh_factory = facemesh_factory or _create_mediapipe_facemesh
        self._solvepnp_fn = solvepnp_fn
        self._cv2 = cv2_module
        self._clock = clock_fn
        self._logger = logging.getLogger("phoneguard.head_pose")
        self.tracker = HeadPoseTracker(config, event_bus=event_bus, clock_fn=clock_fn)
        self._facemesh: Any = None
        self._unavailable = False
        self._seen_frames = 0
        self._lock = threading.RLock()

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._config.enabled and self._config.explicit_opt_in and not self._unavailable

    def apply_config(self, config: HeadPoseConfig) -> None:
        with self._lock:
            self._config = config
            mesh = self._facemesh if not (config.enabled and config.explicit_opt_in) else None
            if mesh is not None:
                self._facemesh = None
        self.tracker.apply_config(config)
        if mesh is not None and hasattr(mesh, "close"):
            try:
                mesh.close()
            except Exception:
                pass

    def _ensure_facemesh(self) -> bool:
        if not self.is_active:
            return False
        if self._facemesh is not None:
            return True
        try:
            self._facemesh = self._facemesh_factory(self._config)
            return True
        except Exception as exc:
            self._unavailable = True
            self._logger.warning("Head-pose estimator disabled (%s).", exc)
            return False

    def analyze(self, snapshot: FrameSnapshot, now: Optional[float] = None) -> HeadPoseObservation:
        current_time = self._clock() if now is None else float(now)
        if not (self._config.enabled and self._config.explicit_opt_in):
            return self.tracker.update(0.0, 0.0, 0.0, 0.0, snapshot.frame_id, face_detected=False, is_fresh=True, now=current_time)

        with self._lock:
            self._seen_frames += 1
            interval = self._config.process_every_n_frames
            if interval > 1 and ((self._seen_frames - 1) % interval) != 0:
                return self.tracker.update(0.0, 0.0, 0.0, 0.0, snapshot.frame_id, face_detected=False, is_fresh=False, now=current_time)
            if not self._ensure_facemesh():
                return HeadPoseObservation(snapshot.frame_id, current_time, False, False, HeadDirection.LOOKING_FORWARD, 0.0, 0.0, 0.0, 0.0, reason="facemesh_unavailable")
            rgb, self._cv2 = bgr_to_rgb(snapshot.frame, self._cv2)
            output = self._facemesh.process(rgb)

        faces = getattr(output, "multi_face_landmarks", None)
        if not faces:
            return self.tracker.update(0.0, 0.0, 0.0, 0.0, snapshot.frame_id, face_detected=False, is_fresh=True, now=current_time)

        landmarks = getattr(faces[0], "landmark", faces[0])
        shape = getattr(snapshot.frame, "shape", (480, 640))
        img_h, img_w = int(shape[0]), int(shape[1])
        try:
            yaw_deg, pitch_deg, roll_deg = (
                self._solvepnp_fn(landmarks, img_w, img_h)
                if self._solvepnp_fn is not None
                else estimate_head_angles_solvepnp(landmarks, img_w, img_h, cv2_module=self._cv2)
            )
        except Exception as exc:
            self._logger.debug("Head pose solvePnP skipped frame %d: %s", snapshot.frame_id, exc)
            return self.tracker.update(0.0, 0.0, 0.0, 0.0, snapshot.frame_id, face_detected=False, is_fresh=True, now=current_time)

        return self.tracker.update(yaw_deg, pitch_deg, roll_deg, 1.0, snapshot.frame_id, face_detected=True, is_fresh=True, now=current_time)

    def close(self) -> None:
        with self._lock:
            mesh, self._facemesh = self._facemesh, None
        if mesh is not None and hasattr(mesh, "close"):
            try:
                mesh.close()
            except Exception:
                pass
