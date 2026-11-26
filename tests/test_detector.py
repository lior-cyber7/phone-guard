"""Unit tests for YOLO phone detection, CPU/CUDA fallback, ROI cropping, and pickup heuristics."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

from phoneguard.camera import FrameSnapshot
from phoneguard.config import DetectionConfig
from phoneguard.detector import (
    BoundingBox,
    CELL_PHONE_CLASS_ID,
    PERSON_CLASS_ID,
    PhoneDetector,
    crop_roi,
    evaluate_pickup_heuristic,
    select_device,
)


class _FakeFrame:
    """Minimal 2D sliceable frame substitute so detector tests do not require numpy."""

    def __init__(self, height: int, width: int) -> None:
        self.height = height
        self.width = width
        self.shape = (height, width, 3)

    def __getitem__(self, slices):
        y_slice, x_slice = slices
        h = (y_slice.stop - y_slice.start)
        w = (x_slice.stop - x_slice.start)
        return _FakeFrame(h, w)


class _FakeModel:
    """Mock Ultralytics YOLO model returning scripted predictions and optional CUDA failure."""

    def __init__(self, boxes, fail_on_cuda: bool = False) -> None:
        self._boxes = boxes
        self._fail_on_cuda = fail_on_cuda
        self.calls: list[dict] = []

    def predict(self, frame, **kwargs):
        self.calls.append({"shape": getattr(frame, "shape", None), **kwargs})
        if self._fail_on_cuda and kwargs.get("device") == "cuda":
            raise RuntimeError("CUDA out of memory")
        return [SimpleNamespace(boxes=self._boxes)]


class TestPhoneDetector(unittest.TestCase):
    """Tests for device selection, ROI coordinate mapping, heuristics, and frame intervals."""

    def test_cpu_and_cuda_device_selection_and_fallback(self) -> None:
        fake_torch_gpu = SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: 1,
                get_device_name=lambda _idx: "NVIDIA RTX",
            )
        )
        fake_torch_cpu_only = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
        )
        fake_torch_broken_cuda = SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: 1,
                get_device_name=lambda _idx: (_ for _ in ()).throw(RuntimeError("driver mismatch")),
            )
        )

        self.assertEqual(select_device("cpu", fake_torch_gpu), ("cpu", None))
        self.assertEqual(select_device("auto", fake_torch_gpu), ("cuda", None))
        self.assertEqual(select_device("auto", fake_torch_cpu_only), ("cpu", None))

        dev, warn = select_device("cuda", fake_torch_cpu_only)
        self.assertEqual(dev, "cpu")
        self.assertIsNotNone(warn)

        dev_broken, warn_broken = select_device("auto", fake_torch_broken_cuda)
        self.assertEqual(dev_broken, "cpu")
        self.assertIn("CUDA initialization failed", warn_broken or "")

    def test_roi_cropping_and_full_frame_coordinate_mapping(self) -> None:
        frame = _FakeFrame(height=100, width=200)
        cropped, ox, oy = crop_roi(frame, (0.25, 0.2, 0.75, 0.8))
        self.assertEqual((ox, oy), (50, 20))
        self.assertEqual(cropped.shape, (60, 100, 3))

        fake_model = _FakeModel(
            boxes=[
                {
                    "class_id": CELL_PHONE_CLASS_ID,
                    "confidence": 0.85,
                    "xyxy": [10.0, 15.0, 40.0, 55.0],
                },
                {
                    "class_id": PERSON_CLASS_ID,
                    "confidence": 0.90,
                    "xyxy": [0.0, 0.0, 90.0, 58.0],
                },
            ]
        )
        cfg = DetectionConfig(device="cpu", roi=(0.25, 0.2, 0.75, 0.8), strategy="hybrid")
        detector = PhoneDetector(cfg, model_factory=lambda _p: fake_model)
        result = detector.analyze(FrameSnapshot(frame_id=1, timestamp=1.0, frame=frame, source=0))

        self.assertTrue(result.is_fresh)
        self.assertTrue(result.phone_detected)
        self.assertTrue(result.pickup_candidate)
        self.assertEqual(len(result.phone_boxes), 1)
        self.assertEqual(
            (result.phone_boxes[0].x1, result.phone_boxes[0].y1, result.phone_boxes[0].x2, result.phone_boxes[0].y2),
            (60.0, 35.0, 90.0, 75.0),
        )

    def test_pickup_heuristics_avoid_unrelated_table_phone_in_proximity_mode(self) -> None:
        person = BoundingBox(100, 50, 300, 450, confidence=0.92, class_id=PERSON_CLASS_ID)
        # Phone held near chest/face:
        phone_near = BoundingBox(160, 150, 220, 240, confidence=0.60, class_id=CELL_PHONE_CLASS_ID)
        # Phone sitting far to the right on a background table:
        phone_far = BoundingBox(600, 380, 660, 430, confidence=0.60, class_id=CELL_PHONE_CLASS_ID)

        self.assertTrue(
            evaluate_pickup_heuristic([phone_near], [person], "proximity", 0.45, 0.72)[0]
        )
        self.assertFalse(
            evaluate_pickup_heuristic([phone_far], [person], "proximity", 0.45, 0.72)[0]
        )
        # Hybrid rejects a far, medium-confidence phone, but accepts high-confidence close-up phone.
        self.assertFalse(
            evaluate_pickup_heuristic([phone_far], [person], "hybrid", 0.45, 0.72)[0]
        )
        phone_closeup = BoundingBox(600, 380, 720, 520, confidence=0.82, class_id=CELL_PHONE_CLASS_ID)
        self.assertTrue(
            evaluate_pickup_heuristic([phone_closeup], [person], "hybrid", 0.45, 0.72)[0]
        )
        # Sustained accepts any phone above confidence_threshold.
        self.assertTrue(
            evaluate_pickup_heuristic([phone_far], [], "sustained", 0.45, 0.72)[0]
        )

    def test_process_every_n_frames_marks_skipped_frames_not_fresh(self) -> None:
        fake_model = _FakeModel(
            boxes=[{"class_id": CELL_PHONE_CLASS_ID, "confidence": 0.90, "xyxy": [10, 10, 40, 60]}]
        )
        cfg = DetectionConfig(device="cpu", strategy="sustained", process_every_n_frames=3)
        detector = PhoneDetector(cfg, model_factory=lambda _p: fake_model)
        frame = _FakeFrame(100, 100)

        r1 = detector.analyze(FrameSnapshot(frame_id=1, timestamp=1.0, frame=frame, source=0))
        r2 = detector.analyze(FrameSnapshot(frame_id=2, timestamp=1.1, frame=frame, source=0))
        r3 = detector.analyze(FrameSnapshot(frame_id=3, timestamp=1.2, frame=frame, source=0))
        r4 = detector.analyze(FrameSnapshot(frame_id=4, timestamp=1.3, frame=frame, source=0))

        self.assertTrue(r1.is_fresh)
        self.assertTrue(r1.pickup_candidate)
        self.assertFalse(r2.is_fresh)
        self.assertFalse(r2.pickup_candidate)
        self.assertFalse(r3.is_fresh)
        self.assertTrue(r4.is_fresh)
        self.assertEqual(len(fake_model.calls), 2)

    def test_cuda_runtime_error_falls_back_to_cpu_during_inference(self) -> None:
        fake_torch_gpu = SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: 1,
                get_device_name=lambda _idx: "NVIDIA GPU",
            )
        )
        fake_model = _FakeModel(
            boxes=[{"class_id": CELL_PHONE_CLASS_ID, "confidence": 0.88, "xyxy": [10, 10, 50, 70]}],
            fail_on_cuda=True,
        )
        cfg = DetectionConfig(device="auto", strategy="sustained")
        detector = PhoneDetector(cfg, model_factory=lambda _p: fake_model, torch_module=fake_torch_gpu)
        self.assertEqual(detector.device, "cuda")

        result = detector.analyze(FrameSnapshot(frame_id=1, timestamp=1.0, frame=_FakeFrame(100, 100), source=0))
        self.assertEqual(detector.device, "cpu")
        self.assertEqual(result.device, "cpu")
        self.assertTrue(result.pickup_candidate)


if __name__ == "__main__":
    unittest.main()
