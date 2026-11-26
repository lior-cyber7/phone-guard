"""YOLO-based mobile phone detection, device selection, ROI cropping, and pickup heuristics."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import threading
import time
from typing import Any, Callable, Optional, Sequence

from phoneguard.camera import FrameSnapshot
from phoneguard.config import DetectionConfig

PERSON_CLASS_ID = 0
CELL_PHONE_CLASS_ID = 67


@dataclass(frozen=True)
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    label: str = ""

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)


@dataclass(frozen=True)
class DetectionResult:
    frame_id: int
    timestamp: float
    is_fresh: bool
    phone_detected: bool
    pickup_candidate: bool
    confidence: float
    phone_boxes: tuple[BoundingBox, ...]
    person_boxes: tuple[BoundingBox, ...]
    strategy: str
    device: str
    inference_ms: float = 0.0
    reason: str = ""


def select_device(requested_device: str, torch_module: Any = None) -> tuple[str, Optional[str]]:
    """Resolve ``cpu``, ``cuda``, or ``auto`` with safe fallback to CPU."""
    choice = (requested_device or "auto").strip().lower()
    if choice not in {"auto", "cpu", "cuda"}:
        return "cpu", f"Unknown device '{requested_device}'; falling back to 'cpu'."
    if choice == "cpu":
        return "cpu", None

    if torch_module is None:
        try:
            import torch as torch_module  # type: ignore
        except ModuleNotFoundError:
            return "cpu", ("PyTorch is not installed; falling back to CPU." if choice == "cuda" else None)

    try:
        cuda = getattr(torch_module, "cuda", None)
        if cuda is not None and cuda.is_available() and cuda.device_count() > 0:
            if hasattr(cuda, "get_device_name"):
                cuda.get_device_name(0)
            return "cuda", None
    except Exception as exc:
        return "cpu", f"CUDA initialization failed ({exc}); falling back to CPU."

    if choice == "cuda":
        return "cpu", "CUDA was requested but no supported GPU is available; falling back to CPU."
    return "cpu", None


def crop_roi(frame: Any, roi: Optional[tuple[float, float, float, float]]) -> tuple[Any, int, int]:
    """Crop ``frame`` to normalized ``[x1, y1, x2, y2]`` ROI and return ``(crop, ox, oy)``."""
    shape = getattr(frame, "shape", None)
    if roi is None or not shape or len(shape) < 2:
        return frame, 0, 0
    height, width = int(shape[0]), int(shape[1])
    if width <= 1 or height <= 1:
        return frame, 0, 0

    rx1, ry1, rx2, ry2 = roi
    x1 = max(0, min(width - 1, int(round(rx1 * width))))
    y1 = max(0, min(height - 1, int(round(ry1 * height))))
    x2 = max(x1 + 1, min(width, int(round(rx2 * width))))
    y2 = max(y1 + 1, min(height, int(round(ry2 * height))))
    return frame[y1:y2, x1:x2], x1, y1


def is_phone_near_person(
    phone: BoundingBox,
    person: BoundingBox,
    proximity_margin_ratio: float = 0.25,
    person_upper_body_ratio: float = 0.75,
) -> bool:
    """Return True if ``phone`` overlaps/lies near a person's upper-body interaction zone."""
    pw, ph = max(1.0, person.width), max(1.0, person.height)
    mx, my = pw * proximity_margin_ratio, ph * proximity_margin_ratio
    zx1, zy1 = person.x1 - mx, person.y1 - my
    zx2, zy2 = person.x2 + mx, person.y1 + (ph * person_upper_body_ratio) + my
    cx, cy = phone.center
    if zx1 <= cx <= zx2 and zy1 <= cy <= zy2:
        return True
    return not (phone.x2 < zx1 or phone.x1 > zx2 or phone.y2 < zy1 or phone.y1 > zy2)


def evaluate_pickup_heuristic(
    phone_boxes: Sequence[BoundingBox],
    person_boxes: Sequence[BoundingBox],
    strategy: str,
    confidence_threshold: float,
    high_confidence_threshold: float,
    person_confidence_threshold: float = 0.35,
    proximity_margin_ratio: float = 0.25,
    person_upper_body_ratio: float = 0.75,
) -> tuple[bool, float, str]:
    """Evaluate whether detected phones count as an active pickup candidate."""
    valid_phones = [b for b in phone_boxes if b.confidence >= confidence_threshold]
    if not valid_phones:
        return False, 0.0, "no_phone"

    best_conf = max(b.confidence for b in valid_phones)
    if strategy == "sustained":
        return True, best_conf, "sustained_phone"

    valid_persons = [b for b in person_boxes if b.confidence >= person_confidence_threshold]
    near_person = any(
        is_phone_near_person(phone, person, proximity_margin_ratio=proximity_margin_ratio, person_upper_body_ratio=person_upper_body_ratio)
        for phone in valid_phones
        for person in valid_persons
    )
    if near_person:
        return True, best_conf, "person_proximity" if strategy == "proximity" else "hybrid_proximity"
    if strategy == "proximity":
        return False, best_conf, "phone_outside_person_zone"

    high_conf = [b for b in valid_phones if b.confidence >= high_confidence_threshold]
    if high_conf:
        return True, max(b.confidence for b in high_conf), "hybrid_high_confidence"
    return False, best_conf, "hybrid_rejected_low_conf_no_person"


def _load_ultralytics_model(model_path: str) -> Any:
    try:
        from ultralytics import YOLO  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("Ultralytics is not installed. Run 'pip install -r requirements.txt' to enable YOLO detection.") from exc
    return YOLO(model_path)


def _extract_boxes(prediction: Any, offset_x: int = 0, offset_y: int = 0) -> tuple[tuple[BoundingBox, ...], tuple[BoundingBox, ...]]:
    phones: list[BoundingBox] = []
    persons: list[BoundingBox] = []
    for box in getattr(prediction, "boxes", None) or ():
        if isinstance(box, dict):
            cls_id, conf = int(box["class_id"]), float(box["confidence"])
            x1, y1, x2, y2 = (float(v) for v in box["xyxy"])
        else:
            cls_val = box.cls[0] if hasattr(box.cls, "__len__") else box.cls
            conf_val = box.conf[0] if hasattr(box.conf, "__len__") else box.conf
            xyxy_raw = box.xyxy[0] if hasattr(box.xyxy[0], "__len__") else box.xyxy
            cls_id = int(cls_val.item() if hasattr(cls_val, "item") else cls_val)
            conf = float(conf_val.item() if hasattr(conf_val, "item") else conf_val)
            coords = xyxy_raw.tolist() if hasattr(xyxy_raw, "tolist") else list(xyxy_raw)
            x1, y1, x2, y2 = (float(coords[i]) for i in range(4))

        label = "cell phone" if cls_id == CELL_PHONE_CLASS_ID else "person" if cls_id == PERSON_CLASS_ID else str(cls_id)
        bbox = BoundingBox(x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y, conf, cls_id, label)
        if cls_id == CELL_PHONE_CLASS_ID:
            phones.append(bbox)
        elif cls_id == PERSON_CLASS_ID:
            persons.append(bbox)
    return tuple(phones), tuple(persons)


class PhoneDetector:
    """Runs Ultralytics YOLO inference and applies configurable pickup heuristics."""

    def __init__(
        self,
        config: DetectionConfig,
        model_factory: Optional[Callable[[str], Any]] = None,
        torch_module: Any = None,
        clock_fn: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._config = config
        self._model_factory = model_factory or _load_ultralytics_model
        self._torch_module = torch_module
        self._clock = clock_fn
        self._logger = logging.getLogger("phoneguard.detector")
        self._device, warning = select_device(config.device, torch_module=torch_module)
        if warning:
            self._logger.warning(warning)
        else:
            self._logger.info("PhoneDetector configured on device='%s'.", self._device)
        self._model: Any = None
        self._seen_frames = 0
        self._lock = threading.RLock()

    @property
    def device(self) -> str:
        with self._lock:
            return self._device

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None

    def apply_config(self, config: DetectionConfig) -> None:
        with self._lock:
            model_changed = config.model_path != self._config.model_path
            device_changed = config.device.lower() != self._config.device.lower()
            self._config = config
            if model_changed:
                self._model = None
                self._logger.info("Detection model updated to '%s'; will reload.", config.model_path)
            if device_changed:
                self._device, warning = select_device(config.device, torch_module=self._torch_module)
                if warning:
                    self._logger.warning(warning)
                else:
                    self._logger.info("PhoneDetector device updated to '%s'.", self._device)

    def load_model(self) -> None:
        with self._lock:
            if self._model is None:
                self._logger.info("Loading YOLO model '%s' on device '%s'...", self._config.model_path, self._device)
                self._model = self._model_factory(self._config.model_path)

    def _run_inference(self, cropped_frame: Any) -> Any:
        conf_floor = min(self._config.confidence_threshold, self._config.person_confidence_threshold)
        kwargs = {
            "conf": conf_floor,
            "imgsz": self._config.input_size,
            "classes": [PERSON_CLASS_ID, CELL_PHONE_CLASS_ID],
            "device": self._device,
            "verbose": False,
        }
        try:
            return self._model.predict(cropped_frame, **kwargs)
        except Exception as exc:
            if self._device == "cuda":
                self._logger.warning("CUDA inference failed (%s); falling back to CPU.", exc)
                self._device = kwargs["device"] = "cpu"
                return self._model.predict(cropped_frame, **kwargs)
            raise

    def analyze(self, snapshot: FrameSnapshot) -> DetectionResult:
        with self._lock:
            cfg = self._config
            self._seen_frames += 1
            seen, dev = self._seen_frames, self._device

        if cfg.process_every_n_frames > 1 and ((seen - 1) % cfg.process_every_n_frames) != 0:
            return DetectionResult(snapshot.frame_id, snapshot.timestamp, False, False, False, 0.0, (), (), cfg.strategy, dev, 0.0, "skipped_interval")

        with self._lock:
            self.load_model()
            cropped, offset_x, offset_y = crop_roi(snapshot.frame, cfg.roi)
            started = self._clock()
            predictions = self._run_inference(cropped)
            elapsed_ms = (self._clock() - started) * 1000.0
            dev = self._device

        first_pred = predictions[0] if isinstance(predictions, (list, tuple)) and predictions else predictions
        phone_boxes, person_boxes = _extract_boxes(first_pred, offset_x=offset_x, offset_y=offset_y)
        valid_phones = tuple(b for b in phone_boxes if b.confidence >= cfg.confidence_threshold)
        pickup_candidate, best_conf, reason = evaluate_pickup_heuristic(
            phone_boxes, person_boxes, cfg.strategy, cfg.confidence_threshold, cfg.high_confidence_threshold,
            cfg.person_confidence_threshold, cfg.proximity_margin_ratio, cfg.person_upper_body_ratio,
        )
        return DetectionResult(
            snapshot.frame_id, snapshot.timestamp, True, bool(valid_phones), pickup_candidate, best_conf,
            valid_phones, person_boxes, cfg.strategy, dev, elapsed_ms, reason,
        )
