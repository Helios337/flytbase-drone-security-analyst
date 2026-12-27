"""Multi-object tracking with ByteTrack.

Scope rules that the rest of the system must respect:

* A tracker serial is scoped to one video and one continuous tracker session.
  It is an association artefact, never a real-world identity.
* The tracker is reset between videos, so serials are never reused across assets.
* `track_buffer` counts PROCESSED frames, not source frames. At an inference rate
  of 5 fps a buffer of 15 processed frames equals about 3 seconds of wall time.
  That conversion is recorded in the config hash so two runs cannot be compared
  as if they used the same setting.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from app.perception.detector import FrameDetections

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrackerConfig:
    track_high_thresh: float = 0.5
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.6
    track_buffer: int = 15
    match_thresh: float = 0.8
    fuse_score: bool = True
    inference_fps: float = 5.0

    def as_dict(self) -> dict[str, object]:
        return {
            "tracker": "bytetrack",
            "track_high_thresh": self.track_high_thresh,
            "track_low_thresh": self.track_low_thresh,
            "new_track_thresh": self.new_track_thresh,
            "track_buffer_processed_frames": self.track_buffer,
            "track_buffer_seconds": round(self.track_buffer / self.inference_fps, 3)
            if self.inference_fps
            else None,
            "match_thresh": self.match_thresh,
            "fuse_score": self.fuse_score,
            "inference_fps": self.inference_fps,
        }

    def config_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.as_dict(), sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class TrackedObject:
    """A detection with a tracker serial attached."""

    track_serial: int
    detection_ordinal: int
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    frame_index: int
    pts_s: float

    @property
    def centroid(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


class ByteTrackTracker:
    """Thin adapter over Ultralytics' ByteTrack so the pipeline owns its state."""

    name = "bytetrack"

    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        self._tracker = None
        self._class_names: dict[int, str] = {}
        self.reset()

    def reset(self) -> None:
        """Drop all track state. Called between videos and at job start."""
        from ultralytics.trackers.byte_tracker import BYTETracker

        args = SimpleNamespace(
            track_high_thresh=self.config.track_high_thresh,
            track_low_thresh=self.config.track_low_thresh,
            new_track_thresh=self.config.new_track_thresh,
            track_buffer=self.config.track_buffer,
            match_thresh=self.config.match_thresh,
            fuse_score=self.config.fuse_score,
        )
        self._tracker = BYTETracker(args)
        self._class_names = {}
        logger.info("Tracker reset: %s", self.config.as_dict())

    @property
    def config_hash(self) -> str:
        return self.config.config_hash()

    def update(self, frame: FrameDetections) -> list[TrackedObject]:
        """Associate this frame's detections with existing tracks."""
        detections = frame.detections
        if not detections:
            # An analysed frame with nothing in it still advances tracker time.
            self._tracker.update(_empty_boxes(frame.image_height, frame.image_width), img=None)
            return []

        for index, detection in enumerate(detections):
            self._class_names[index] = detection.class_name

        boxes = _to_boxes(detections, frame.image_height, frame.image_width)
        rows = self._tracker.update(boxes, img=None)

        tracked: list[TrackedObject] = []
        for row in np.atleast_2d(rows):
            if len(row) < 7:
                continue
            x1, y1, x2, y2, serial, score, class_id = row[:7]
            ordinal = int(row[7]) if len(row) > 7 else -1
            name = self._class_names.get(ordinal, "")
            if not name and ordinal >= 0 and ordinal < len(detections):
                name = detections[ordinal].class_name
            if not name:
                name = f"class_{int(class_id)}"
            tracked.append(
                TrackedObject(
                    track_serial=int(serial),
                    detection_ordinal=ordinal,
                    class_id=int(class_id),
                    class_name=name,
                    confidence=float(score),
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    frame_index=frame.frame_index,
                    pts_s=frame.pts_s,
                )
            )
        tracked.sort(key=lambda t: t.track_serial)
        return tracked


def _to_boxes(detections, height: int, width: int):
    # Imported here so the API, which only needs TrackerConfig, runs without PyTorch.
    import torch
    from ultralytics.engine.results import Boxes

    count = len(detections)
    data = torch.zeros((count, 6), dtype=torch.float32)
    for index, detection in enumerate(detections):
        data[index, 0] = detection.x1
        data[index, 1] = detection.y1
        data[index, 2] = detection.x2
        data[index, 3] = detection.y2
        data[index, 4] = detection.confidence
        data[index, 5] = detection.class_id
    return Boxes(data, orig_shape=(height, width))


def _empty_boxes(height: int, width: int):
    import torch
    from ultralytics.engine.results import Boxes

    return Boxes(torch.zeros((0, 6), dtype=torch.float32), orig_shape=(height, width))
