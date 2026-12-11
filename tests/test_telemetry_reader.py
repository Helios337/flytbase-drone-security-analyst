"""Telemetry ingestion tests.

The point of these tests is provenance: a value is either measured, source
interpolated, or missing. It is never zero-filled.
"""

from __future__ import annotations

import pytest

from app.ingestion.telemetry_reader import (
    Provenance,
    TelemetrySchemaError,
    read_synchronized_telemetry,
)
from tests.conftest import requires_real_data

HEADER = (
    "frame_index,video_time_s,timestamp,drone_lat,drone_lon,drone_altitude_m,"
    "vehicle_lat,vehicle_lon,vehicle_altitude_m,vehicle_altitude_wgs84_m,vehicle_speed,"
    "vehicle_data_status\n"
)


def write_csv(tmp_path, rows: str):
    path = tmp_path / "telem.csv"
    path.write_text(HEADER + rows, encoding="utf-8")
    return path


def test_rows_are_typed_and_provenance_preserved(tmp_path):
    path = write_csv(
        tmp_path,
        "0,0.0,2025-08-23 09:47:17.014,30.1,-97.1,150.0,30.2,-97.2,149.0,125.0,0.0,exact\n"
        "1,0.0167,2025-08-23 09:47:17.030,30.1,-97.1,150.0,30.2,-97.2,149.0,125.0,1.5,interpolated\n",
    )
    samples, audit = read_synchronized_telemetry(path, compute_checksum=False)

    assert audit.row_count == 2
    assert audit.is_usable
    assert samples[0].vehicle_provenance is Provenance.SOURCE
    assert samples[1].vehicle_provenance is Provenance.INTERPOLATED
    assert samples[0].source_row == 2
    assert samples[0].timestamp_local is not None


def test_missing_values_stay_missing_and_are_not_zeroed(tmp_path):
    path = write_csv(
        tmp_path,
        "0,0.0,2025-08-23 09:47:17.014,30.1,-97.1,150.0,,,,,0.0,unavailable\n"
        "1,0.0167,2025-08-23 09:47:17.030,30.1,-97.1,150.0,,,,,0.0,unavailable\n",
    )
    samples, audit = read_synchronized_telemetry(path, compute_checksum=False)

    assert samples[0].vehicle_lat is None
    assert samples[0].vehicle_speed is None or samples[0].vehicle_speed == 0.0
    assert samples[0].has_vehicle_position is False
    assert audit.null_counts["vehicle_lat"] == 2
    assert audit.vehicle_status_counts == {"unavailable": 2}


def test_unavailable_status_discards_stray_values(tmp_path):
    """If the source says unavailable, a leftover number must not be trusted."""
    path = write_csv(
        tmp_path,
        "0,0.0,2025-08-23 09:47:17.014,30.1,-97.1,150.0,30.2,-97.2,149.0,125.0,0.0,unavailable\n",
    )
    samples, _ = read_synchronized_telemetry(path, compute_checksum=False)
    assert samples[0].vehicle_lat is None
    assert samples[0].vehicle_provenance is Provenance.UNAVAILABLE


def test_missing_required_column_raises_instead_of_guessing(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("frame_index,video_time_s\n0,0.0\n", encoding="utf-8")
    with pytest.raises(TelemetrySchemaError, match="missing required columns"):
        read_synchronized_telemetry(path, compute_checksum=False)


def test_out_of_range_coordinates_warn(tmp_path):
    path = write_csv(
        tmp_path,
        "0,0.0,2025-08-23 09:47:17.014,999.0,-97.1,150.0,,,,,0.0,unavailable\n",
    )
    _, audit = read_synchronized_telemetry(path, compute_checksum=False)
    assert any("drone_lat" in w for w in audit.warnings)


def test_duplicate_and_non_monotonic_indices_are_reported(tmp_path):
    path = write_csv(
        tmp_path,
        "5,0.5,2025-08-23 09:47:17.014,30.0,-97.0,150.0,,,,,0.0,unavailable\n"
        "5,0.45,2025-08-23 09:47:17.014,30.0,-97.0,150.0,,,,,0.0,unavailable\n",
    )
    _, audit = read_synchronized_telemetry(path, compute_checksum=False)
    assert audit.duplicate_sample_indices == 1
    assert audit.sample_index_monotonic is False


@requires_real_data
@pytest.mark.realdata
def test_real_airlock_telemetry_schema(real_settings):
    samples, audit = read_synchronized_telemetry(real_settings.sync_telemetry_path)

    assert audit.is_usable
    assert audit.row_count == 23370
    assert audit.missing_required_columns == []
    assert audit.sample_index_monotonic
    assert audit.video_time_monotonic
    assert audit.duplicate_sample_indices == 0
    assert audit.timestamp_parse_failures == 0
    assert audit.vehicle_status_counts["interpolated"] == 23369
    assert audit.frame_index_span == (0, 23369)
    # Units are documented: altitude in metres, plausible for an Air 2S at 118-156 m AGL.
    low, high = audit.ranges["drone_altitude_m"]
    assert 100.0 < low < high < 200.0
    assert samples[0].has_drone_position
