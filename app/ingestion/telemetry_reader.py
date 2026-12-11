"""Telemetry ingestion for the AirLock+ time-synchronized CSV.

The synchronized CSV is documented by the dataset as one row per UAV telemetry
sample, with `video_time_s` already aligned to the matching MP4 and vehicle
values linearly interpolated onto that same axis. We preserve that provenance
instead of pretending every number is equally measured.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class Provenance(StrEnum):
    """Where a numeric value came from. Never conflate these."""

    SOURCE = "source"
    INTERPOLATED = "interpolated"
    UNAVAILABLE = "unavailable"
    UNKNOWN = "unknown"


class TelemetrySchemaError(ValueError):
    """The CSV does not match the documented schema."""


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    unit: str
    provenance: Provenance
    minimum: float | None = None
    maximum: float | None = None
    nullable: bool = True


#: Documented in telemetry/synchronized/README.md of the AirLock+ release.
SYNCHRONIZED_SCHEMA: tuple[ColumnSpec, ...] = (
    ColumnSpec("frame_index", "index", Provenance.SOURCE, 0, None, nullable=False),
    ColumnSpec("video_time_s", "s", Provenance.SOURCE, 0.0, None, nullable=False),
    ColumnSpec("drone_lat", "deg", Provenance.SOURCE, -90.0, 90.0, nullable=False),
    ColumnSpec("drone_lon", "deg", Provenance.SOURCE, -180.0, 180.0, nullable=False),
    ColumnSpec("drone_altitude_m", "m", Provenance.SOURCE, -500.0, 10000.0, nullable=False),
    ColumnSpec("vehicle_lat", "deg", Provenance.INTERPOLATED, -90.0, 90.0),
    ColumnSpec("vehicle_lon", "deg", Provenance.INTERPOLATED, -180.0, 180.0),
    ColumnSpec("vehicle_altitude_m", "m", Provenance.INTERPOLATED, -500.0, 10000.0),
    ColumnSpec("vehicle_altitude_wgs84_m", "m", Provenance.INTERPOLATED, -500.0, 10000.0),
    ColumnSpec("vehicle_speed", "m/s", Provenance.INTERPOLATED, 0.0, 100.0),
)

OPTIONAL_COLUMNS: tuple[str, ...] = ("timestamp", "vehicle_data_status")

_STATUS_TO_PROVENANCE: dict[str, Provenance] = {
    "exact": Provenance.SOURCE,
    "interpolated": Provenance.INTERPOLATED,
    "unavailable": Provenance.UNAVAILABLE,
}


@dataclass(frozen=True)
class TelemetrySample:
    """One synchronized telemetry row, with values still in source form."""

    sample_index: int
    video_time_s: float
    timestamp_local: datetime | None
    drone_lat: float | None
    drone_lon: float | None
    drone_altitude_m: float | None
    vehicle_lat: float | None
    vehicle_lon: float | None
    vehicle_altitude_m: float | None
    vehicle_altitude_wgs84_m: float | None
    vehicle_speed: float | None
    drone_provenance: Provenance
    vehicle_provenance: Provenance
    source_row: int
    source_file: str

    @property
    def has_drone_position(self) -> bool:
        return self.drone_lat is not None and self.drone_lon is not None

    @property
    def has_vehicle_position(self) -> bool:
        return self.vehicle_lat is not None and self.vehicle_lon is not None


@dataclass
class TelemetryAudit:
    """Measured facts about the telemetry file. Reported, never invented."""

    source_file: str
    checksum_sha256: str
    row_count: int
    columns: list[str]
    missing_required_columns: list[str]
    extra_columns: list[str]
    null_counts: dict[str, int]
    ranges: dict[str, tuple[float, float]]
    duplicate_sample_indices: int
    sample_index_monotonic: bool
    video_time_monotonic: bool
    timestamp_parse_failures: int
    vehicle_status_counts: dict[str, int]
    frame_index_span: tuple[int, int] | None
    video_time_span: tuple[float, float] | None
    warnings: list[str] = field(default_factory=list)

    @property
    def is_usable(self) -> bool:
        return not self.missing_required_columns and self.row_count > 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clean_float(value: object) -> float | None:
    """Return None for genuinely missing values; never zero-fill."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(number) or np.isinf(number):
        return None
    return number


def _parse_timestamp(value: object) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        return datetime.fromisoformat(str(value).strip())
    except ValueError:
        return None


def read_synchronized_telemetry(
    path: Path,
    *,
    compute_checksum: bool = True,
    validate_ranges: bool = True,
) -> tuple[list[TelemetrySample], TelemetryAudit]:
    """Parse the synchronized CSV into typed samples plus an audit report.

    Raises `TelemetrySchemaError` when a documented required column is absent,
    because guessing a substitute would fabricate data.
    """
    if not path.exists():
        raise FileNotFoundError(f"Telemetry not found: {path}")

    frame = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    required = {spec.name for spec in SYNCHRONIZED_SCHEMA if not spec.nullable}
    missing = sorted(required - set(frame.columns))
    warnings: list[str] = []
    if missing:
        raise TelemetrySchemaError(f"{path.name} is missing required columns: {missing}")

    spec_by_name = {spec.name: spec for spec in SYNCHRONIZED_SCHEMA}
    extra = sorted(set(frame.columns) - set(spec_by_name) - set(OPTIONAL_COLUMNS))

    null_counts: dict[str, int] = {}
    ranges: dict[str, tuple[float, float]] = {}
    numeric: dict[str, list[float | None]] = {}

    for spec in SYNCHRONIZED_SCHEMA:
        if spec.name not in frame.columns:
            null_counts[spec.name] = len(frame)
            numeric[spec.name] = [None] * len(frame)
            continue
        raw = frame[spec.name]
        values = [_clean_float(v) for v in raw]
        numeric[spec.name] = values
        present = [v for v in values if v is not None]
        null_counts[spec.name] = len(values) - len(present)
        if present:
            low, high = float(min(present)), float(max(present))
            ranges[spec.name] = (low, high)
            if validate_ranges:
                if spec.minimum is not None and low < spec.minimum:
                    warnings.append(f"{spec.name} below documented minimum: {low} < {spec.minimum}")
                if spec.maximum is not None and high > spec.maximum:
                    warnings.append(f"{spec.name} above documented maximum: {high} > {spec.maximum}")
        elif not spec.nullable:
            warnings.append(f"Required column {spec.name} is entirely null")

    statuses = [str(v).strip().lower() for v in frame["vehicle_data_status"]] if "vehicle_data_status" in frame.columns else []
    status_counts: dict[str, int] = {}
    for status in statuses:
        status_counts[status] = status_counts.get(status, 0) + 1
    unknown_statuses = set(status_counts) - set(_STATUS_TO_PROVENANCE)
    if unknown_statuses:
        warnings.append(f"Unmapped vehicle_data_status values: {sorted(unknown_statuses)}")

    timestamp_parse_failures = 0
    samples: list[TelemetrySample] = []
    indices = [int(v) for v in numeric["frame_index"] if v is not None]

    for position in range(len(frame)):
        row_index = int(numeric["frame_index"][position]) if numeric["frame_index"][position] is not None else -1
        stamp = _parse_timestamp(frame["timestamp"].iloc[position]) if "timestamp" in frame.columns else None
        if "timestamp" in frame.columns and stamp is None and str(frame["timestamp"].iloc[position]).strip():
            timestamp_parse_failures += 1

        vehicle_status = statuses[position] if position < len(statuses) else "unknown"
        vehicle_provenance = _STATUS_TO_PROVENANCE.get(vehicle_status, Provenance.UNKNOWN)

        vehicle_lat = numeric["vehicle_lat"][position] if "vehicle_lat" in numeric else None
        if vehicle_provenance is Provenance.UNAVAILABLE:
            # Source says unavailable; drop any stray value rather than trust it.
            vehicle_lat = None

        samples.append(
            TelemetrySample(
                sample_index=row_index,
                video_time_s=float(numeric["video_time_s"][position] or 0.0),
                timestamp_local=stamp,
                drone_lat=numeric["drone_lat"][position],
                drone_lon=numeric["drone_lon"][position],
                drone_altitude_m=numeric["drone_altitude_m"][position],
                vehicle_lat=vehicle_lat,
                vehicle_lon=numeric["vehicle_lon"][position] if vehicle_provenance is not Provenance.UNAVAILABLE else None,
                vehicle_altitude_m=numeric["vehicle_altitude_m"][position],
                vehicle_altitude_wgs84_m=numeric["vehicle_altitude_wgs84_m"][position],
                vehicle_speed=numeric["vehicle_speed"][position],
                drone_provenance=Provenance.SOURCE,
                vehicle_provenance=vehicle_provenance,
                source_row=position + 2,  # +1 for zero-based, +1 for header row
                source_file=str(path),
            )
        )

    audit = TelemetryAudit(
        source_file=str(path),
        checksum_sha256=_sha256(path) if compute_checksum else "",
        row_count=len(frame),
        columns=list(frame.columns),
        missing_required_columns=missing,
        extra_columns=extra,
        null_counts=null_counts,
        ranges=ranges,
        duplicate_sample_indices=len(indices) - len(set(indices)),
        sample_index_monotonic=all(b > a for a, b in zip(indices, indices[1:])) if len(indices) > 1 else True,
        video_time_monotonic=all(
            b > a for a, b in zip(numeric["video_time_s"], numeric["video_time_s"][1:]) if a is not None and b is not None
        )
        if len(numeric["video_time_s"]) > 1
        else True,
        timestamp_parse_failures=timestamp_parse_failures,
        vehicle_status_counts=status_counts,
        frame_index_span=(indices[0], indices[-1]) if indices else None,
        video_time_span=ranges.get("video_time_s"),
        warnings=warnings,
    )
    if extra:
        logger.info("Extra telemetry columns preserved but unused: %s", extra)
    return samples, audit
