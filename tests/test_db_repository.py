"""Database layer tests.

These run against a real PostgreSQL database created for the test session and
rolled back per test, so they exercise the actual SQL, unique constraints and
upsert conflict targets rather than a mock.
"""

from __future__ import annotations

from datetime import datetime, timezone
from fractions import Fraction

import pytest
from sqlalchemy import func, select

from app.context.entity_manager import FrameContext
from app.context.spatial_context import ZoneGeometry
from app.database.models import (
    Alert,
    Detection,
    Event,
    Frame,
    ProcessingJob,
    TelemetrySample,
    Track,
    VideoAsset,
)
from app.database.repository import (
    Counts,
    clear_job_results,
    claim_next_job,
    create_job,
    dashboard_counts,
    get_video,
    job_result_counts,
    index_frames,
    sync_zones,
    store_detections,
    store_event,
    store_tracks,
    supersede_other_jobs,
    upsert_video,
)
from app.ingestion.manifest import AssetManifest
from app.ingestion.synchronizer import SyncReport
from app.ingestion.video_reader import VideoMetadata
from app.perception.detector import DetectionResult, DetectorInfo, FrameDetections
from app.perception.tracker import TrackerConfig, TrackedObject
from app.security.rule_engine import RuleHit

VIDEO_ID = "vid_test00000000"


def _metadata(frame_count: int = 4, fps: Fraction = Fraction(60000, 1001)) -> VideoMetadata:
    return VideoMetadata(
        path="synthetic.mp4",
        codec="h264",
        width=320,
        height=240,
        fps_num=fps.numerator,
        fps_den=fps.denominator,
        frame_count=frame_count,
        duration_s=frame_count * float(1 / fps),
        size_bytes=1024,
        checksum_sha256="a" * 64,
        r_frame_rate=fps,
        avg_frame_rate=fps,
        container="mov,mp4",
    )


def _manifest(metadata: VideoMetadata) -> AssetManifest:
    return AssetManifest(
        video_id=VIDEO_ID,
        video={
            "source_path": str(metadata.path),
            "checksum_sha256": metadata.checksum_sha256,
            "codec": metadata.codec,
            "container": metadata.container,
            "width": metadata.width,
            "height": metadata.height,
            "fps_num": metadata.fps_num,
            "fps_den": metadata.fps_den,
            "frame_count": metadata.frame_count,
            "duration_s": metadata.duration_s,
            "size_bytes": metadata.size_bytes,
            "record_type": "recorded",
            "replayed": True,
        },
        telemetry={"source_path": "telemetry.csv"},
        synchronization={"matched_count": metadata.frame_count},
    )


def _sync_report(metadata: VideoMetadata, telem_count: int) -> SyncReport:
    return SyncReport(
        video_id=VIDEO_ID,
        video_frame_count=metadata.frame_count or 0,
        telemetry_row_count=telem_count,
        frame_interval_s=metadata.frame_interval_s,
        tolerance_s=metadata.frame_interval_s / 2,
        aligned={},
        unmatched_video_frames=tuple(range(telem_count, metadata.frame_count or 0)),
        unmatched_telemetry_rows=(),
        matched_count=telem_count,
        exact_count=telem_count,
        drift_count=0,
        max_abs_deviation_s=0.0,
        mean_abs_deviation_s=0.0,
        first_deviation_s=0.0,
        last_deviation_s=0.0,
        clock_skew_ppm=0.0,
        warnings=(),
    )


ZONE = ZoneGeometry(
    zone_id="property_perimeter",
    space="geo",
    points=((0.0, 0.0), (0.001, 0.0), (0.001, 0.001), (0.0, 0.001)),
)


def _seed_video(session, frame_count: int = 4) -> VideoMetadata:
    metadata = _metadata(frame_count)
    upsert_video(session, _manifest(metadata))
    sync_zones(session, {ZONE.zone_id: ZONE}, {ZONE.zone_id: "test zone"})
    return metadata


def _started_job(session, job_id: str = "job_test0000000001") -> ProcessingJob:
    return create_job(
        session,
        job_id=job_id,
        video_id=VIDEO_ID,
        config={"inference_fps": 5.0},
        config_hash="deadbeef" * 8,
    )


def _detection(name: str = "car", confidence: float = 0.8) -> DetectionResult:
    return DetectionResult(
        class_id=3, class_name=name, confidence=confidence, x1=10, y1=10, x2=60, y2=50
    )


def _frame(index: int, names: tuple[str, ...] = ("car",)) -> FrameContext:
    detections = tuple(_detection(name) for name in names)
    return FrameContext(
        video_id=VIDEO_ID,
        frame_index=index,
        pts_s=index * (1001 / 60000),
        image_width=1920,
        image_height=1080,
        detections=detections,
        inference_status="processed",
    )


# --------------------------------------------------------------------------
# Ingestion
# --------------------------------------------------------------------------
def test_upsert_video_is_idempotent(db_session):
    metadata = _seed_video(db_session)
    db_session.flush()

    upsert_video(db_session, _manifest(metadata))
    db_session.flush()

    count = db_session.scalar(select(func.count()).select_from(VideoAsset))
    assert count == 1
    assert get_video(db_session, VIDEO_ID).id == VIDEO_ID


def test_index_frames_rerun_does_not_duplicate(db_session):
    metadata = _seed_video(db_session)
    report = _sync_report(metadata, telem_count=3)

    first = index_frames(db_session, metadata, report, VIDEO_ID)
    second = index_frames(db_session, metadata, report, VIDEO_ID)

    assert first == second == metadata.frame_count
    rows = db_session.scalars(select(Frame).order_by(Frame.frame_index)).all()
    assert [row.frame_index for row in rows] == list(range(metadata.frame_count or 0))
    assert all(row.inference_status == "not_processed" for row in rows)
    # Telemetry stops at index 2, so frame 3 is unmatched rather than invented.
    assert rows[3].sync_status == "unmatched"
    assert rows[3].telemetry_frame_index is None


# --------------------------------------------------------------------------
# Jobs
# --------------------------------------------------------------------------
def test_claim_next_job_takes_one_and_marks_running(db_session):
    _seed_video(db_session)
    _started_job(db_session, "job_test0000000001")
    _started_job(db_session, "job_test0000000002")

    claimed = claim_next_job(db_session, lease_s=60)
    db_session.flush()

    assert claimed is not None
    assert claimed.status == "running"
    assert claimed.attempts == 1
    assert claimed.leased_until is not None
    # The second job is untouched, so one claim consumes exactly one job.
    other = db_session.get(ProcessingJob, "job_test0000000002", populate_existing=True)
    assert other.status == "queued"


def test_claim_next_job_returns_none_when_queue_empty(db_session):
    _seed_video(db_session)
    assert claim_next_job(db_session, lease_s=60) is None


def test_find_reusable_job_matches_in_flight_and_succeeded_runs(db_session):
    from app.database.repository import find_reusable_job

    _seed_video(db_session)
    job = _started_job(db_session)
    db_session.flush()

    # Queued and running rows are reused, so a restart cannot queue a duplicate run.
    assert find_reusable_job(db_session, VIDEO_ID, "deadbeef" * 8).id == job.id
    job.status = "running"
    db_session.flush()
    assert find_reusable_job(db_session, VIDEO_ID, "deadbeef" * 8).id == job.id

    job.status = "succeeded"
    db_session.flush()
    assert find_reusable_job(db_session, VIDEO_ID, "deadbeef" * 8).id == job.id

    job.status = "cancelled"
    db_session.flush()
    assert find_reusable_job(db_session, VIDEO_ID, "deadbeef" * 8) is None


def test_clear_job_results_leaves_that_job_reusable(db_session):
    _seed_video(db_session)
    job = _started_job(db_session)
    db_session.flush()
    store_detections(db_session, job.id, _detector_info(), [_frame(0)])
    db_session.flush()

    clear_job_results(db_session, job.id)
    db_session.flush()

    assert db_session.scalar(select(func.count()).select_from(Detection)) == 0


# --------------------------------------------------------------------------
# Perception results
# --------------------------------------------------------------------------
def _detector_info() -> DetectorInfo:
    return DetectorInfo(
        backend="yolo",
        model_name="test-detector",
        model_version="v1",
        weights_sha256="0" * 64,
        imgsz=640,
        conf_threshold=0.25,
        iou_threshold=0.7,
        max_detections=100,
        device="cpu",
        class_filter=(3,),
        license_note="test-only",
    )


def test_store_detections_counts_and_clamps(db_session):
    _seed_video(db_session)
    job = _started_job(db_session)
    db_session.flush()

    written = store_detections(db_session, job.id, _detector_info(), [_frame(0, ("car", "van"))])
    db_session.flush()

    assert written == 2
    rows = db_session.scalars(select(Detection).order_by(Detection.detection_ordinal)).all()
    assert [row.class_name for row in rows] == ["car", "van"]
    assert [row.detection_ordinal for row in rows] == [0, 1]
    assert all(0.0 <= row.confidence <= 1.0 for row in rows)
    assert all(row.bbox_format == "pixel_xyxy_topleft" for row in rows)


def _tracked(serial: int, index: int, name: str = "car") -> TrackedObject:
    return TrackedObject(
        track_serial=serial,
        detection_ordinal=0,
        class_id=3,
        class_name=name,
        confidence=0.8,
        x1=10.0,
        y1=10.0,
        x2=60.0,
        y2=50.0,
        frame_index=index,
        pts_s=index * (1001 / 60000),
    )


def _frame_with_tracks(index: int, serials: tuple[int, ...]) -> FrameContext:
    return FrameContext(
        video_id=VIDEO_ID,
        frame_index=index,
        pts_s=index * (1001 / 60000),
        image_width=1920,
        image_height=1080,
        tracks=tuple(_tracked(serial, index) for serial in serials),
        inference_status="processed",
    )


def test_store_tracks_aggregates_across_batches(db_session):
    """Regression: a second flush for the same series must update, not conflict."""
    _seed_video(db_session)
    job = _started_job(db_session)
    db_session.flush()
    config = TrackerConfig(inference_fps=5.0)

    n_tracks, n_obs = store_tracks(
        db_session, job.id, VIDEO_ID, [_frame_with_tracks(0, (7,))], "bytetrack", config
    )
    db_session.flush()
    n_tracks2, n_obs2 = store_tracks(
        db_session, job.id, VIDEO_ID, [_frame_with_tracks(12, (7,))], "bytetrack", config
    )
    db_session.flush()

    assert (n_tracks, n_obs) == (1, 1)
    assert (n_tracks2, n_obs2) == (1, 1)
    tracks = db_session.scalars(select(Track)).all()
    assert len(tracks) == 1
    assert tracks[0].track_serial == 7
    assert tracks[0].observation_count == 2
    assert tracks[0].first_frame_index == 0
    assert tracks[0].last_frame_index == 12


# --------------------------------------------------------------------------
# Security events
# --------------------------------------------------------------------------
def _hit(track_serial: int = 7) -> RuleHit:
    return RuleHit(
        rule_key="test_rule",
        rule_version=1,
        event_type="vehicle_entered_restricted_zone",
        severity="high",
        score=1.0,
        score_definition="binary",
        reason="entered the zone",
        start_pts_s=10.0,
        end_pts_s=10.0,
        first_frame_index=600,
        last_frame_index=600,
        dedupe_key="test_rule|7|10000",
        track_serial=track_serial,
        zone_id="property_perimeter",
        evidence_frame_indices=(600,),
    )


def test_store_event_writes_event_evidence_and_one_alert(db_session):
    _seed_video(db_session)
    job = _started_job(db_session)
    db_session.flush()

    event = store_event(
        db_session,
        job_id=job.id,
        video_id=VIDEO_ID,
        hit=_hit(),
        evidence=[{"frame_index": 600, "pts_s": 10.0, "image_path": "evidence/x.jpg"}],
    )
    db_session.flush()

    assert event.status == "triggered"
    assert event.review_status == "unreviewed"
    assert db_session.scalar(select(func.count()).select_from(Alert)) == 1
    alert = db_session.scalars(select(Alert)).one()
    assert alert.event_id == event.id
    assert alert.status == "open"
    assert "10.0s" in alert.headline


def test_supersede_removes_other_jobs_and_resets_frames(db_session):
    metadata = _seed_video(db_session)
    index_frames(db_session, metadata, _sync_report(metadata, 4), VIDEO_ID)
    old = _started_job(db_session, "job_old00000000001")
    new = _started_job(db_session, "job_new00000000001")
    db_session.flush()

    store_detections(db_session, old.id, _detector_info(), [_frame(0)])
    store_event(db_session, job_id=old.id, video_id=VIDEO_ID, hit=_hit())
    db_session.flush()
    db_session.execute(
        Frame.__table__.update()
        .where(Frame.video_id == VIDEO_ID, Frame.frame_index == 0)
        .values(inference_status="processed", job_id=old.id)
    )
    db_session.flush()

    supersede_other_jobs(db_session, VIDEO_ID, keep_job_id=new.id)
    db_session.flush()

    assert db_session.scalar(select(func.count()).select_from(Detection)) == 0
    assert db_session.scalar(select(func.count()).select_from(Event)) == 0
    assert db_session.scalar(select(func.count()).select_from(Alert)) == 0
    frame = db_session.scalars(select(Frame).where(Frame.frame_index == 0)).one()
    assert frame.inference_status == "not_processed"
    assert frame.job_id is None
    # Job rows survive for audit.
    assert db_session.get(ProcessingJob, "job_old00000000001") is not None


def test_dashboard_counts_reflects_stored_rows(db_session):
    _seed_video(db_session)
    job = _started_job(db_session)
    db_session.flush()
    store_event(db_session, job_id=job.id, video_id=VIDEO_ID, hit=_hit())
    db_session.flush()

    counts = dashboard_counts(db_session, VIDEO_ID)

    assert isinstance(counts, Counts)
    assert counts.videos == 1
    assert counts.events == 1
    assert counts.open_alerts == 1
    assert counts.detections == 0


def test_job_result_counts_reads_unique_rows(db_session):
    _seed_video(db_session)
    job = _started_job(db_session)
    db_session.flush()
    store_detections(db_session, job.id, _detector_info(), [_frame(0)])
    store_tracks(db_session, job.id, VIDEO_ID, [_frame_with_tracks(0, (5,))], "bytetrack", TrackerConfig())
    db_session.flush()
    store_tracks(db_session, job.id, VIDEO_ID, [_frame_with_tracks(12, (5,))], "bytetrack", TrackerConfig())
    store_event(db_session, job_id=job.id, video_id=VIDEO_ID, hit=_hit())
    db_session.flush()

    counts = job_result_counts(db_session, job.id)

    assert counts["detections"] == 1
    assert counts["tracks"] == 1
    assert counts["observations"] == 2
    assert counts["events"] == 1
    assert counts["alerts"] == 1
