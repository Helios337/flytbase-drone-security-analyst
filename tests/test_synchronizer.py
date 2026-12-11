"""Synchronization tests.

Synchronization is where fabricated data most easily creeps in: a missing
telemetry row silently becomes a zero, or a nearest-timestamp match invents a
correspondence. These tests pin both behaviours down.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from app.ingestion.synchronizer import SyncStatus, Synchronizer
from app.ingestion.telemetry_reader import Provenance, TelemetrySample
from app.ingestion.video_reader import VideoMetadata, probe_video
from tests.conftest import requires_real_data


def make_metadata(frame_count: int, fps: float = 10.0) -> VideoMetadata:
    rate = Fraction(fps).limit_denominator(1001)
    return VideoMetadata(
        path=Path("synthetic.mp4"),
        codec="h264",
        width=320,
        height=240,
        fps_num=rate.numerator,
        fps_den=rate.denominator,
        frame_count=frame_count,
        duration_s=frame_count / fps,
        size_bytes=1,
        checksum_sha256="0" * 64,
        r_frame_rate=rate,
        avg_frame_rate=rate,
        container="mov",
    )


def make_sample(index: int, time_s: float, *, vehicle: Provenance = Provenance.INTERPOLATED) -> TelemetrySample:
    return TelemetrySample(
        sample_index=index,
        video_time_s=time_s,
        timestamp_local=None,
        drone_lat=30.0,
        drone_lon=-97.0,
        drone_altitude_m=150.0,
        vehicle_lat=30.1,
        vehicle_lon=-97.1,
        vehicle_altitude_m=149.0,
        vehicle_altitude_wgs84_m=125.0,
        vehicle_speed=0.0,
        drone_provenance=Provenance.SOURCE,
        vehicle_provenance=vehicle,
        source_row=index + 2,
        source_file="synthetic.csv",
    )


def test_exact_index_join_is_used_when_timestamps_agree():
    metadata = make_metadata(frame_count=10)
    samples = [make_sample(i, i / 10.0) for i in range(10)]

    report = Synchronizer(metadata, samples, "vid_test").align()

    assert report.matched_count == 10
    assert report.exact_count == 10
    assert report.drift_count == 0
    assert report.coverage == pytest.approx(1.0)
    assert report.unmatched_video_frames == []
    assert report.aligned[3].status is SyncStatus.EXACT
    assert report.aligned[3].telemetry_sample_index == 3


def test_frames_without_telemetry_are_unmatched_never_zeroed():
    metadata = make_metadata(frame_count=12)
    samples = [make_sample(i, i / 10.0) for i in range(10)]  # 2 frames have no row

    report = Synchronizer(metadata, samples, "vid_test").align()

    assert report.matched_count == 10
    assert report.unmatched_video_frames == [10, 11]
    assert report.coverage == pytest.approx(10 / 12)
    trailing = report.aligned[11]
    assert trailing.status is SyncStatus.UNMATCHED
    assert trailing.telemetry_sample_index is None
    assert trailing.telemetry_time_s is None
    assert trailing.deviation_s is None
    assert any("MISSING, not zero" in w for w in report.warnings)


def test_documented_index_is_kept_when_clocks_drift_but_is_flagged():
    """Same index, but timestamps disagree beyond half a frame."""
    metadata = make_metadata(frame_count=10)
    samples = [make_sample(i, i / 10.0 + 0.06) for i in range(10)]  # 60 ms drift

    report = Synchronizer(metadata, samples, "vid_test").align()

    assert report.matched_count == 10
    assert report.drift_count == 10
    assert report.exact_count == 0
    assert report.aligned[0].status is SyncStatus.INDEX_DRIFT
    assert report.max_abs_deviation_s == pytest.approx(0.06, abs=1e-9)
    assert any("documented index" in w for w in report.warnings)


def test_tolerance_is_half_a_frame_by_default():
    metadata = make_metadata(frame_count=10, fps=10.0)
    synchronizer = Synchronizer(metadata, [], "vid_test")
    assert synchronizer.tolerance_s == pytest.approx(0.05, abs=1e-9)


def test_telemetry_rows_beyond_video_end_are_reported():
    metadata = make_metadata(frame_count=5)
    samples = [make_sample(i, i / 10.0) for i in range(8)]

    report = Synchronizer(metadata, samples, "vid_test").align()

    assert report.unmatched_telemetry_rows == [5, 6, 7]


def test_duplicate_telemetry_indices_are_reported_not_silently_dropped():
    metadata = make_metadata(frame_count=3)
    samples = [make_sample(0, 0.0), make_sample(1, 0.1), make_sample(1, 0.1), make_sample(2, 0.2)]

    report = Synchronizer(metadata, samples, "vid_test").align()

    assert report.matched_count == 3
    assert any("duplicate telemetry sample indices" in w for w in report.warnings)


def test_variable_frame_rate_is_refused():
    metadata = make_metadata(frame_count=10)
    vfr = VideoMetadata(
        **{**metadata.__dict__, "avg_frame_rate": Fraction(9, 1)}
    )
    with pytest.raises(ValueError, match="CFR"):
        Synchronizer(vfr, [], "vid_test")


def test_report_serializes_for_the_audit_document():
    metadata = make_metadata(frame_count=4)
    samples = [make_sample(i, i / 10.0) for i in range(4)]
    payload = Synchronizer(metadata, samples, "vid_test").align().as_dict()
    assert payload["matched_count"] == 4
    assert payload["video_id"] == "vid_test"
    assert "unmatched_video_frames" in payload
    assert "clock_skew_ppm" in payload


@requires_real_data
@pytest.mark.realdata
def test_real_synchronization_report(real_settings):
    from app.ingestion.telemetry_reader import read_synchronized_telemetry

    metadata = probe_video(real_settings.video_path)
    samples, _ = read_synchronized_telemetry(real_settings.sync_telemetry_path)
    report = Synchronizer(metadata, samples, "vid_real").align()

    # Frame count exceeds telemetry rows by two, so exactly two trailing frames are unmatched.
    assert report.matched_count == 23370
    assert report.unmatched_video_frames == [23370, 23371]
    assert report.coverage > 0.9999
    # Index join is retained for every frame, with sub-frame clock drift.
    assert report.max_abs_deviation_s < metadata.frame_interval_s
    assert report.clock_skew_ppm is not None and abs(report.clock_skew_ppm) < 100
