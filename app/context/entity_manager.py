"""Fusion: turn one analysed frame plus its aligned telemetry into one record.

Nothing here invents data. A frame with no telemetry row produces a context whose
`telemetry` and geo fixes are `None`, and `inference_status` distinguishes "I ran a
detector and found nothing" from "I never ran a detector on this frame".
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.ingestion.synchronizer import FrameAlignment
from app.ingestion.telemetry_reader import Provenance, TelemetrySample
from app.perception.detector import DetectionResult, FrameDetections
from app.perception.tracker import TrackedObject

INFERENCE_PROCESSED = "processed"
INFERENCE_EMPTY = "no_objects_detected"
INFERENCE_SKIPPED = "not_processed"
INFERENCE_DECODE_FAILED = "decode_failed"


@dataclass(frozen=True)
class GeoFix:
    """A position that came from real telemetry, with provenance carried through."""

    lon: float
    lat: float
    altitude_m: float | None
    provenance: str
    is_exact: bool

    @property
    def label(self) -> str:
        return "exact" if self.is_exact else self.provenance


@dataclass(frozen=True)
class FrameContext:
    video_id: str
    frame_index: int
    pts_s: float
    image_width: int
    image_height: int
    detections: tuple[DetectionResult, ...] = ()
    tracks: tuple[TrackedObject, ...] = ()
    inference_status: str = INFERENCE_EMPTY
    sync_status: str | None = None
    telemetry: TelemetrySample | None = None
    drone_fix: GeoFix | None = None
    target_fix: GeoFix | None = None

    def count_by_class(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for detection in self.detections:
            counts[detection.class_name] = counts.get(detection.class_name, 0) + 1
        return counts

    def count_classes_in(self, names: set[str]) -> int:
        return sum(1 for d in self.detections if d.class_name in names)

    def track_serials(self) -> tuple[int, ...]:
        return tuple(sorted({t.track_serial for t in self.tracks}))


def _fix(longitude: float | None, latitude: float | None, altitude: float | None, provenance: str) -> GeoFix | None:
    if longitude is None or latitude is None:
        return None
    return GeoFix(
        lon=float(longitude),
        lat=float(latitude),
        altitude_m=None if altitude is None else float(altitude),
        provenance=provenance,
        is_exact=provenance == Provenance.SOURCE.value,
    )


def build_frame_context(
    *,
    video_id: str,
    frame: FrameDetections,
    tracked: list[TrackedObject] | None = None,
    alignment: FrameAlignment | None = None,
    sample: TelemetrySample | None = None,
) -> FrameContext:
    """Assemble the record the rules and the database both consume."""
    telemetry = sample
    drone_fix = (
        _fix(telemetry.drone_lon, telemetry.drone_lat, telemetry.drone_altitude_m, telemetry.drone_provenance.value)
        if telemetry is not None
        else None
    )
    target_fix = (
        _fix(
            telemetry.vehicle_lon,
            telemetry.vehicle_lat,
            telemetry.vehicle_altitude_m,
            telemetry.vehicle_provenance.value,
        )
        if telemetry is not None
        else None
    )
    return FrameContext(
        video_id=video_id,
        frame_index=frame.frame_index,
        pts_s=frame.pts_s,
        image_width=frame.image_width,
        image_height=frame.image_height,
        detections=tuple(frame.detections),
        tracks=tuple(tracked or ()),
        inference_status=INFERENCE_EMPTY if frame.is_empty else INFERENCE_PROCESSED,
        sync_status=alignment.status.value if alignment is not None else None,
        telemetry=telemetry,
        drone_fix=drone_fix,
        target_fix=target_fix,
    )
