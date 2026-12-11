"""Object detection behind a swappable interface.

Coordinate convention, used everywhere downstream: pixel `xyxy`, origin at the
top-left of the source frame, x growing right, y growing down. The source frame
is never resized before the box is stored; the detector's internal letterboxing
is undone here so stored numbers refer to the real image.

A detector is never imported at API startup. `load()` is explicit and called by
the worker, so a missing model file cannot make the API fail to boot.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)

# Reference only: the class ids the stock COCO baseline uses. Real class names are
# always read from the loaded checkpoint, never assumed here.
COCO_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass(frozen=True)
class DetectionResult:
    """One detected object in one frame."""

    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    bbox_format: str = "pixel_xyxy_topleft"

    @property
    def centroid(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)


@dataclass(frozen=True)
class FrameDetections:
    frame_index: int
    pts_s: float
    image_width: int
    image_height: int
    detections: list[DetectionResult] = field(default_factory=list)
    inference_ms: float = 0.0

    @property
    def is_empty(self) -> bool:
        return not self.detections

    def by_class(self, class_name: str) -> list[DetectionResult]:
        return [d for d in self.detections if d.class_name == class_name]


@dataclass(frozen=True)
class DetectorInfo:
    """Recorded with every detection so a result is always attributable."""

    backend: str
    model_name: str
    model_version: str
    weights_sha256: str | None
    imgsz: int
    conf_threshold: float
    iou_threshold: float
    max_detections: int
    device: str
    class_filter: tuple[int, ...] | None
    license_note: str
    model_source: str | None = None

    def config_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "weights_sha256": self.weights_sha256,
            "imgsz": self.imgsz,
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
            "max_detections": self.max_detections,
            "device": self.device,
            "class_filter": list(self.class_filter) if self.class_filter else None,
            "license_note": self.license_note,
            "model_source": self.model_source,
        }

    def config_hash(self) -> str:
        payload = json.dumps(self.config_dict(), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()


class Detector(Protocol):
    """Anything that turns one frame into typed detections."""

    info: DetectorInfo

    def load(self) -> None: ...

    def detect(self, image: np.ndarray, frame_index: int, pts_s: float) -> FrameDetections: ...


def _file_sha256(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


class YoloDetector:
    """Ultralytics YOLO weights behind the common interface.

    Whether these weights are acceptable for a given deployment is a licensing
    question, not a technical one: `license_note` records the assumption and the
    interface lets another backend be dropped in without touching the pipeline.
    """

    def __init__(
        self,
        weights: str,
        *,
        imgsz: int = 1280,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.70,
        max_detections: int = 300,
        device: str = "cpu",
        class_filter: tuple[int, ...] | None = None,
        model_source: str | None = None,
        license_note: str | None = None,
    ) -> None:
        self._weights = weights
        self._imgsz = imgsz
        self._conf = conf_threshold
        self._iou = iou_threshold
        self._max_det = max_detections
        self._device = device
        self._class_filter = class_filter
        self._model = None

        name = Path(weights).stem
        local = Path(weights)
        self.info = DetectorInfo(
            backend="yolo",
            model_name=name,
            model_version=f"{name}@{time.strftime('%Y-%m-%d', time.gmtime())}",
            weights_sha256=_file_sha256(local) if local.exists() else None,
            imgsz=imgsz,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
            device=device,
            class_filter=class_filter,
            license_note=license_note
            or (
                "Ultralytics YOLO weights are distributed under AGPL-3.0 by default; "
                "commercial deployment requires an Ultralytics licence or an alternative "
                "checkpoint. This prototype does not assert commercial rights."
            ),
            model_source=model_source,
        )

    def load(self) -> None:
        if self._model is not None:
            return
        from ultralytics import YOLO

        logger.info("Loading detector %s (imgsz=%d, device=%s)", self._weights, self._imgsz, self._device)
        self._model = YOLO(self._weights)
        # Warm up so the first timed frame is not dominated by lazy init.
        self._model.predict(
            np.zeros((self._imgsz, self._imgsz, 3), dtype=np.uint8),
            imgsz=self._imgsz,
            device=self._device,
            verbose=False,
        )

    def detect(self, image: np.ndarray, frame_index: int, pts_s: float) -> FrameDetections:
        if self._model is None:
            self.load()
        height, width = image.shape[:2]
        started = time.perf_counter()
        results = self._model.predict(
            image,
            imgsz=self._imgsz,
            conf=self._conf,
            iou=self._iou,
            max_det=self._max_det,
            classes=list(self._class_filter) if self._class_filter else None,
            device=self._device,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        detections: list[DetectionResult] = []
        if results:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.detach().cpu().numpy()
                confs = boxes.conf.detach().cpu().numpy()
                classes = boxes.cls.detach().cpu().numpy().astype(int)
                for box, conf, class_id in zip(xyxy, confs, classes):
                    name = self._model.names.get(int(class_id), f"class_{class_id}")
                    detections.append(
                        DetectionResult(
                            class_id=int(class_id),
                            class_name=name,
                            confidence=float(conf),
                            x1=float(box[0]),
                            y1=float(box[1]),
                            x2=float(box[2]),
                            y2=float(box[3]),
                        )
                    )
        detections.sort(key=lambda d: (d.class_id, d.x1, d.y1))
        return FrameDetections(
            frame_index=frame_index,
            pts_s=pts_s,
            image_width=width,
            image_height=height,
            detections=detections,
            inference_ms=round(elapsed_ms, 2),
        )


class MockDetector:
    """Deterministic fake detections for unit tests.

    Never used to produce demonstration results. `info.backend == "mock"` is
    recorded on every row it writes, so mock output cannot be mistaken for real
    inference.
    """

    def __init__(
        self,
        *,
        class_name: str = "car",
        class_id: int = 2,
        box: tuple[float, float, float, float] = (10.0, 10.0, 50.0, 40.0),
        confidence: float = 0.9,
        appear_on: frozenset[int] | None = None,
    ) -> None:
        self._class_name = class_name
        self._class_id = class_id
        self._box = box
        self._confidence = confidence
        self._appear_on = appear_on
        self.info = DetectorInfo(
            backend="mock",
            model_name="mock",
            model_version="mock-1",
            weights_sha256=None,
            imgsz=0,
            conf_threshold=0.0,
            iou_threshold=0.0,
            max_detections=1,
            device="cpu",
            class_filter=None,
            license_note="Synthetic test double. Not a real model.",
        )

    def load(self) -> None:
        return None

    def detect(self, image: np.ndarray, frame_index: int, pts_s: float) -> FrameDetections:
        height, width = image.shape[:2]
        present = self._appear_on is None or frame_index in self._appear_on
        detections = (
            [
                DetectionResult(
                    class_id=self._class_id,
                    class_name=self._class_name,
                    confidence=self._confidence,
                    x1=self._box[0],
                    y1=self._box[1],
                    x2=self._box[2],
                    y2=self._box[3],
                )
            ]
            if present
            else []
        )
        return FrameDetections(
            frame_index=frame_index,
            pts_s=pts_s,
            image_width=width,
            image_height=height,
            detections=detections,
            inference_ms=0.0,
        )


def build_detector(settings) -> Detector:
    """Factory used by the worker. Mock is only reachable by explicit config."""
    if settings.detector_backend == "mock":
        logger.warning("Mock detector selected: output is synthetic and not a real result.")
        return MockDetector()
    return YoloDetector(
        str(settings.model_weights_path),
        imgsz=settings.imgsz,
        conf_threshold=settings.conf_threshold,
        iou_threshold=settings.iou_threshold,
        max_detections=settings.max_detections,
        device=settings.resolve_device(),
        class_filter=settings.detection_classes,
        model_source=settings.model_source,
        license_note=settings.model_license_note,
    )
