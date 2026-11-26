"""Non-blocking vision pipeline connecting CameraCapture, PhoneDetector, and DetectionStateMachine."""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional

from phoneguard.camera import CameraCapture
from phoneguard.config import AppConfig
from phoneguard.database import EventLogRepository
from phoneguard.detector import DetectionResult, PhoneDetector
from phoneguard.event_bus import EventBus
from phoneguard.gestures import GestureRecognizer
from phoneguard.head_pose import HeadPoseEstimator
from phoneguard.state_machine import DetectionStateMachine, DetectorState, StateTransition


class DetectionPipeline:
    """Runs single-flight YOLO inference, gestures, and opt-in head pose on shared frames."""

    def __init__(
        self,
        config: AppConfig,
        event_bus: EventBus,
        camera: Optional[CameraCapture] = None,
        detector: Optional[PhoneDetector] = None,
        state_machine: Optional[DetectionStateMachine] = None,
        gesture_recognizer: Optional[GestureRecognizer] = None,
        head_pose_estimator: Optional[HeadPoseEstimator] = None,
        event_logs: Optional[EventLogRepository] = None,
        session_id: Optional[int] = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._event_bus = event_bus
        self.camera = camera or CameraCapture(config.camera, event_bus=event_bus)
        self.detector = detector or PhoneDetector(config.detection)

        initial_state = DetectorState.PAUSED if config.camera.start_paused else DetectorState.IDLE
        self.state_machine = state_machine or DetectionStateMachine(
            confirm_frames=config.detection.confirm_frames,
            absence_timeout_sec=config.detection.absence_timeout_sec,
            cooldown_sec=config.playback.cooldown_sec,
            event_bus=event_bus,
            initial_state=initial_state,
            clock_fn=clock_fn,
        )
        self.gesture_recognizer = gesture_recognizer or (
            GestureRecognizer(config.gestures, event_bus=event_bus, clock_fn=clock_fn) if config.gestures.enabled else None
        )
        self.head_pose_estimator = head_pose_estimator or (
            HeadPoseEstimator(config.head_pose, event_bus=event_bus, clock_fn=clock_fn)
            if (config.head_pose.enabled and config.head_pose.explicit_opt_in)
            else None
        )
        self._event_logs = event_logs
        self._session_id = session_id
        self._clock = clock_fn
        self._logger = logging.getLogger("phoneguard.pipeline")

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._last_frame_id = 0
        self._last_result: Optional[DetectionResult] = None
        self._latest_frame: object = None
        self._processed_frames = 0
        self._fps = 0.0
        self._fps_window_start = self._clock()
        self._fps_window_frames = 0

    @property
    def last_result(self) -> Optional[DetectionResult]:
        with self._lock:
            return self._last_result

    @property
    def processed_frames(self) -> int:
        with self._lock:
            return self._processed_frames

    @property
    def fps(self) -> float:
        with self._lock:
            return round(self._fps, 1)

    @property
    def latest_frame(self) -> object:
        with self._lock:
            return self._latest_frame

    def start(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stop_event.clear()
            self.camera.start()
            self._worker = threading.Thread(target=self._run_loop, name="VisionWorker", daemon=True)
            self._worker.start()
            self._logger.info("Detection pipeline started (state=%s).", self.state_machine.state.value)

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        self.camera.buffer.clear()
        worker = self._worker
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=timeout)
        self.camera.stop(timeout=timeout)
        for comp in (self.gesture_recognizer, self.head_pose_estimator):
            if comp is not None:
                comp.close()
        with self._lock:
            self._worker = None
        self._logger.info("Detection pipeline stopped.")

    def pause(self, reason: str = "user_paused") -> Optional[StateTransition]:
        self.camera.pause()
        if self.gesture_recognizer is not None:
            self.gesture_recognizer.tracker.reset()
        transition = self.state_machine.pause(reason=reason)
        self._record_transition(transition)
        return transition

    def resume(self, reason: str = "user_resumed") -> Optional[StateTransition]:
        transition = self.state_machine.resume(reason=reason)
        self.camera.resume()
        self._record_transition(transition)
        return transition

    def set_consent(self, granted: bool) -> Optional[StateTransition]:
        self.camera.set_consent(granted)
        transition = self.state_machine.resume(reason="consent_granted") if granted else self.state_machine.pause(reason="consent_revoked")
        self._record_transition(transition)
        return transition

    def apply_config(self, config: AppConfig) -> None:
        with self._lock:
            self._config = config
            gest_inst, head_inst = self.gesture_recognizer, self.head_pose_estimator

        self.camera.apply_config(config.camera)
        self.detector.apply_config(config.detection)
        self.state_machine.apply_config(
            confirm_frames=config.detection.confirm_frames,
            absence_timeout_sec=config.detection.absence_timeout_sec,
            cooldown_sec=config.playback.cooldown_sec,
        )

        if config.gestures.enabled and gest_inst is None:
            with self._lock:
                self.gesture_recognizer = GestureRecognizer(config.gestures, event_bus=self._event_bus, clock_fn=self._clock)
        elif gest_inst is not None:
            gest_inst.apply_config(config.gestures)

        head_allowed = config.head_pose.enabled and config.head_pose.explicit_opt_in
        if head_allowed and head_inst is None:
            with self._lock:
                self.head_pose_estimator = HeadPoseEstimator(config.head_pose, event_bus=self._event_bus, clock_fn=self._clock)
        elif head_inst is not None:
            head_inst.apply_config(config.head_pose)

    def _record_transition(self, transition: Optional[StateTransition]) -> None:
        if transition is None or self._event_logs is None or self._session_id is None:
            return
        try:
            self._event_logs.record_event(
                session_id=self._session_id,
                event_type=f"state.{transition.current_state.value.lower()}",
                state=transition.current_state.value,
                confidence=transition.confidence,
                details={
                    "previous_state": transition.previous_state.value,
                    "reason": transition.reason,
                    "confirmations": transition.confirmations,
                },
            )
        except Exception:
            self._logger.exception("Failed to record state transition in SQLite.")

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            snapshot = self.camera.read_latest(last_frame_id=self._last_frame_id, timeout=0.15)
            now = self._clock()
            if snapshot is None:
                self._record_transition(self.state_machine.tick(now=now))
                continue

            self._last_frame_id = snapshot.frame_id
            if self.state_machine.state in {DetectorState.PAUSED, DetectorState.FOCUS_LOCKED}:
                continue

            try:
                result = self.detector.analyze(snapshot)
            except Exception as exc:
                self._logger.exception("Detection inference error: %s", exc)
                self._event_bus.publish("detection.error", payload={"frame_id": snapshot.frame_id, "message": str(exc)}, source="detector")
                continue

            with self._lock:
                self._last_result = result
                self._latest_frame = snapshot.frame
                self._processed_frames += 1
                self._fps_window_frames += 1
                elapsed_fps = now - self._fps_window_start
                if elapsed_fps >= 1.0:
                    self._fps = self._fps_window_frames / elapsed_fps
                    self._fps_window_frames = 0
                    self._fps_window_start = now

            if result.is_fresh:
                self._event_bus.publish(
                    "detection.analyzed",
                    payload={
                        "frame_id": result.frame_id, "phone_detected": result.phone_detected,
                        "pickup_candidate": result.pickup_candidate, "confidence": result.confidence,
                        "device": result.device, "inference_ms": round(result.inference_ms, 2), "reason": result.reason,
                    },
                    source="detector",
                )

            transition = self.state_machine.update(result, now=now)
            self._record_transition(transition)
            if transition is not None and transition.current_state == DetectorState.PLAYING:
                self._event_bus.publish(
                    "detection.phone_confirmed",
                    payload={"frame_id": result.frame_id, "confidence": result.confidence, "strategy": result.strategy},
                    source="pipeline",
                )
            elif transition is not None and transition.previous_state == DetectorState.PLAYING:
                self._event_bus.publish("detection.phone_cleared", payload={"reason": transition.reason}, source="pipeline")

            with self._lock:
                gest_rec, head_est = self.gesture_recognizer, self.head_pose_estimator

            if gest_rec is not None and gest_rec.is_enabled:
                try:
                    gest_rec.analyze(snapshot, now=now)
                except Exception as exc:
                    self._logger.exception("Gesture recognition error: %s", exc)

            if head_est is not None and head_est.is_active:
                try:
                    head_est.analyze(snapshot, now=now)
                except Exception as exc:
                    self._logger.exception("Head pose estimation error: %s", exc)
