"""Database access. One place where SQL lives; no ORM objects leak into the API.

Idempotency rules enforced here:

* a video is keyed by its content checksum, so registering the same file twice
  returns the same row;
* frame and telemetry indexing are upserts, so re-indexing cannot duplicate rows;
* detections, tracks, events and evidence carry `job_id`. A job's results are
  cleared before it runs, so a retry rewrites rather than appends;
* asking to process a video with the same config twice returns the existing
  successful job instead of creating a duplicate.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Sequence

from sqlalchemy import delete, func, insert, or_, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.context.entity_manager import FrameContext
from app.context.spatial_context import ZoneGeometry
from app.database.models import (
    Alert,
    Detection,
    Event,
    EventEvidence,
    Frame,
    ProcessingJob,
    Rule,
    TelemetrySample,
    Track,
    TrackObservation,
    VideoAsset,
    Zone,
    utcnow,
)
from app.ingestion.manifest import AssetManifest
from app.ingestion.synchronizer import SyncReport
from app.ingestion.telemetry_reader import TelemetryAudit, TelemetrySample as IngestionSample
from app.ingestion.video_reader import VideoMetadata
from app.perception.detector import DetectorInfo
from app.perception.tracker import TrackerConfig
from app.security.rule_engine import RuleDefinition, RuleHit, RuleResolution

logger = logging.getLogger(__name__)

BATCH_SIZE = 2000


# --------------------------------------------------------------------------
# Ingestion
# --------------------------------------------------------------------------
def upsert_video(session: Session, manifest: AssetManifest) -> VideoAsset:
    video = manifest.video
    values = {
        "id": manifest.video_id,
        "source_path": video["source_path"],
        "relative_source_path": video.get("relative_source_path", ""),
        "checksum_sha256": video["checksum_sha256"],
        "codec": video["codec"],
        "container": video.get("container", ""),
        "width": video["width"],
        "height": video["height"],
        "fps_num": video["fps_num"],
        "fps_den": video["fps_den"],
        "frame_count": video.get("frame_count"),
        "duration_s": video.get("duration_s"),
        "size_bytes": video.get("size_bytes", 0),
        "record_type": video.get("record_type", "recorded"),
        "replayed": video.get("replayed", True),
        "dataset_name": manifest.dataset.get("name", ""),
        "dataset_license": manifest.dataset.get("license", ""),
        "dataset_url": manifest.dataset.get("url", ""),
    }
    existing = session.get(VideoAsset, manifest.video_id)
    if existing is None:
        session.add(VideoAsset(**values))
        session.flush()
        logger.info("Registered video %s", manifest.video_id)
        return session.get(VideoAsset, manifest.video_id)
    for key, value in values.items():
        setattr(existing, key, value)
    session.flush()
    return existing


def upsert_manifest_path(session: Session, video_id: str, manifest_path: str) -> None:
    session.execute(update(VideoAsset).where(VideoAsset.id == video_id).values(manifest_path=manifest_path))


def index_frames(session: Session, metadata: VideoMetadata, sync: SyncReport, video_id: str) -> int:
    """One row per source frame, with the telemetry join status recorded per frame."""
    total = metadata.frame_count or 0
    if total <= 0:
        raise ValueError("cannot index frames without a known frame count")
    rows: list[dict[str, Any]] = []
    for index in range(total):
        alignment = sync.aligned.get(index)
        rows.append(
            {
                "video_id": video_id,
                "frame_index": index,
                "pts_s": metadata.pts_for_index(index),
                "telemetry_frame_index": alignment.telemetry_sample_index if alignment else None,
                "sync_status": alignment.status.value if alignment else "unmatched",
                "inference_status": "not_processed",
            }
        )
    for start in range(0, len(rows), BATCH_SIZE):
        chunk = rows[start : start + BATCH_SIZE]
        statement = pg_insert(Frame).values(chunk)
        statement = statement.on_conflict_do_update(
            index_elements=["video_id", "frame_index"],
            set_={
                "pts_s": statement.excluded.pts_s,
                "telemetry_frame_index": statement.excluded.telemetry_frame_index,
                "sync_status": statement.excluded.sync_status,
            },
        )
        session.execute(statement)
    logger.info("Indexed %d frames for %s", len(rows), video_id)
    return len(rows)


def index_telemetry(
    session: Session, video_id: str, samples: Sequence[IngestionSample], audit: TelemetryAudit
) -> int:
    rows = [
        {
            "video_id": video_id,
            "frame_index": sample.sample_index,
            "video_time_s": sample.video_time_s,
            "timestamp_local": sample.timestamp_local,
            "drone_lat": sample.drone_lat,
            "drone_lon": sample.drone_lon,
            "drone_altitude_m": sample.drone_altitude_m,
            "drone_provenance": sample.drone_provenance.value,
            "vehicle_lat": sample.vehicle_lat,
            "vehicle_lon": sample.vehicle_lon,
            "vehicle_altitude_m": sample.vehicle_altitude_m,
            "vehicle_altitude_wgs84_m": sample.vehicle_altitude_wgs84_m,
            "vehicle_speed": sample.vehicle_speed,
            "vehicle_provenance": sample.vehicle_provenance.value,
            "source_row": sample.source_row,
            "source_file": audit.source_file,
        }
        for sample in samples
    ]
    for start in range(0, len(rows), BATCH_SIZE):
        chunk = rows[start : start + BATCH_SIZE]
        statement = pg_insert(TelemetrySample).values(chunk)
        statement = statement.on_conflict_do_update(
            index_elements=["video_id", "frame_index"],
            set_={
                "video_time_s": statement.excluded.video_time_s,
                "timestamp_local": statement.excluded.timestamp_local,
                "drone_lat": statement.excluded.drone_lat,
                "drone_lon": statement.excluded.drone_lon,
                "drone_altitude_m": statement.excluded.drone_altitude_m,
                "drone_provenance": statement.excluded.drone_provenance,
                "vehicle_lat": statement.excluded.vehicle_lat,
                "vehicle_lon": statement.excluded.vehicle_lon,
                "vehicle_altitude_m": statement.excluded.vehicle_altitude_m,
                "vehicle_altitude_wgs84_m": statement.excluded.vehicle_altitude_wgs84_m,
                "vehicle_speed": statement.excluded.vehicle_speed,
                "vehicle_provenance": statement.excluded.vehicle_provenance,
            },
        )
        session.execute(statement)
    logger.info("Indexed %d telemetry samples for %s", len(rows), video_id)
    return len(rows)


def sync_zones(
    session: Session, zones: dict[str, ZoneGeometry], descriptions: dict[str, str]
) -> None:
    for zone_id, geometry in zones.items():
        values = {
            "id": zone_id,
            "video_id": None,
            "name": zone_id.replace("_", " ").title(),
            "kind": "polygon",
            "space": geometry.space,
            "polygon": {"points": [list(p) for p in geometry.points]},
            "description": descriptions.get(zone_id, ""),
            "is_assumption": True,
        }
        statement = pg_insert(Zone).values(**values)
        statement = statement.on_conflict_do_update(
            index_elements=["id"],
            set_={
                "space": statement.excluded.space,
                "polygon": statement.excluded.polygon,
                "description": statement.excluded.description,
            },
        )
        session.execute(statement)


def sync_rules(session: Session, rules: Iterable[RuleDefinition]) -> None:
    for rule in rules:
        values = {
            "rule_key": rule.key,
            "version": rule.version,
            "name": rule.name,
            "rule_type": rule.rule_type,
            "enabled": rule.enabled,
            "severity": rule.severity,
            "description": rule.description,
            "params": rule.params,
        }
        statement = pg_insert(Rule).values(**values)
        statement = statement.on_conflict_do_update(
            index_elements=["rule_key", "version"],
            set_={
                "name": statement.excluded.name,
                "enabled": statement.excluded.enabled,
                "severity": statement.excluded.severity,
                "description": statement.excluded.description,
                "params": statement.excluded.params,
            },
        )
        session.execute(statement)


# --------------------------------------------------------------------------
# Jobs
# --------------------------------------------------------------------------
def find_reusable_job(session: Session, video_id: str, config_hash: str) -> ProcessingJob | None:
    """Match a finished or in-flight job for the same config.

    In-flight rows matter: a container restart must not queue a duplicate full
    run while the previous attempt is still executing.
    """
    return session.scalar(
        select(ProcessingJob)
        .where(
            ProcessingJob.video_id == video_id,
            ProcessingJob.config_hash == config_hash,
            ProcessingJob.status.in_(("queued", "running", "succeeded")),
        )
        .order_by(ProcessingJob.created_at.desc())
    )


def create_job(
    session: Session,
    *,
    job_id: str,
    video_id: str,
    config: dict[str, Any],
    config_hash: str,
    job_type: str = "video_analysis",
    max_attempts: int = 2,
) -> ProcessingJob:
    job = ProcessingJob(
        id=job_id,
        video_id=video_id,
        job_type=job_type,
        config=config,
        config_hash=config_hash,
        status="queued",
        stage="queued",
        max_attempts=max_attempts,
    )
    session.add(job)
    session.flush()
    return job


CLAIM_SQL = text(
    """
    WITH candidate AS (
        SELECT id FROM processing_jobs
        WHERE status = 'queued'
           OR (status = 'running' AND (leased_until IS NULL OR leased_until < now()))
        ORDER BY created_at
        FOR UPDATE SKIP LOCKED
        LIMIT 1
    )
    UPDATE processing_jobs job
    SET status = 'running',
        attempts = job.attempts + 1,
        leased_until = now() + make_interval(secs => :lease),
        started_at = COALESCE(job.started_at, now()),
        stage = 'starting',
        error = NULL
    FROM candidate
    WHERE job.id = candidate.id
    RETURNING job.id
    """
)


def claim_next_job(session: Session, lease_s: int) -> ProcessingJob | None:
    job_id = session.scalar(CLAIM_SQL, {"lease": float(lease_s)})
    if job_id is None:
        return None
    return session.get(ProcessingJob, job_id, populate_existing=True)


def update_job(
    session: Session,
    job_id: str,
    *,
    status: str | None = None,
    stage: str | None = None,
    progress: float | None = None,
    error: str | None = None,
    metrics: dict[str, Any] | None = None,
    leased_until: datetime | None = None,
    finished: bool = False,
) -> None:
    values: dict[str, Any] = {}
    if status is not None:
        values["status"] = status
    if stage is not None:
        values["stage"] = stage
    if progress is not None:
        values["progress"] = max(0.0, min(1.0, progress))
    if error is not None:
        values["error"] = error
    if metrics is not None:
        values["metrics"] = metrics
    if leased_until is not None:
        values["leased_until"] = leased_until
    if finished:
        values["finished_at"] = utcnow()
        values["leased_until"] = None
    if values:
        session.execute(update(ProcessingJob).where(ProcessingJob.id == job_id).values(**values))


def heartbeat(session: Session, job_id: str, lease_s: int) -> None:
    update_job(session, job_id, leased_until=utcnow() + timedelta(seconds=lease_s))


def clear_job_results(session: Session, job_id: str) -> None:
    """Remove anything a previous attempt of this job wrote."""
    session.execute(delete(Detection).where(Detection.job_id == job_id))
    session.execute(delete(Track).where(Track.job_id == job_id))
    session.execute(delete(Event).where(Event.job_id == job_id))


def supersede_other_jobs(session: Session, video_id: str, keep_job_id: str) -> None:
    """A succeeded job becomes the current result set for its video.

    Rows from earlier jobs for the same video are removed so queries cannot
    double-count two runs, and frames those runs marked are returned to
    'not_processed'. Metrics stay on the old job rows for audit.
    """
    stale = select(ProcessingJob.id).where(
        ProcessingJob.video_id == video_id, ProcessingJob.id != keep_job_id
    )
    stale_ids = list(session.scalars(stale))
    if not stale_ids:
        return
    session.execute(delete(Detection).where(Detection.job_id.in_(stale_ids)))
    session.execute(delete(Track).where(Track.job_id.in_(stale_ids)))
    session.execute(delete(Event).where(Event.job_id.in_(stale_ids)))
    session.execute(
        update(Frame)
        .where(Frame.video_id == video_id, Frame.job_id.in_(stale_ids))
        .values(inference_status="not_processed", job_id=None)
    )



# --------------------------------------------------------------------------
# Perception results
# --------------------------------------------------------------------------
@dataclass
class StorageStats:
    detections: int = 0
    tracks: int = 0
    observations: int = 0
    frames_processed: int = 0
    frames_empty: int = 0
    frames_failed: int = 0
    events: int = 0
    alerts: int = 0
    evidence: int = 0


def store_detections(
    session: Session, job_id: str, info: DetectorInfo, contexts: Sequence[FrameContext]
) -> int:
    rows: list[dict[str, Any]] = []
    for ctxobj in contexts:
        for ordinal, detection in enumerate(ctxobj.detections):
            rows.append(
                {
                    "job_id": job_id,
                    "video_id": ctxobj.video_id,
                    "frame_index": ctxobj.frame_index,
                    "pts_s": ctxobj.pts_s,
                    "detection_ordinal": ordinal,
                    "class_id": detection.class_id,
                    "class_name": detection.class_name,
                    "confidence": min(1.0, max(0.0, detection.confidence)),
                    "x1": detection.x1,
                    "y1": detection.y1,
                    "x2": detection.x2,
                    "y2": detection.y2,
                    "bbox_format": detection.bbox_format,
                    "image_width": ctxobj.image_width,
                    "image_height": ctxobj.image_height,
                    "model_name": info.model_name,
                    "model_version": info.model_version,
                    "inference_config_hash": info.config_hash(),
                }
            )
    for start in range(0, len(rows), BATCH_SIZE):
        session.execute(insert(Detection), rows[start : start + BATCH_SIZE])
    return len(rows)


def store_tracks(
    session: Session,
    job_id: str,
    video_id: str,
    contexts: Sequence[FrameContext],
    tracker_name: str,
    tracker_config: TrackerConfig,
) -> tuple[int, int]:
    """Aggregate tracker serials into tracks, then write observations."""
    config_hash = tracker_config.config_hash()
    summary: dict[int, dict[str, Any]] = {}
    for ctxobj in contexts:
        for obj in ctxobj.tracks:
            entry = summary.setdefault(
                obj.track_serial,
                {
                    "job_id": job_id,
                    "video_id": video_id,
                    "track_serial": obj.track_serial,
                    "class_name": obj.class_name,
                    "first_frame_index": obj.frame_index,
                    "last_frame_index": obj.frame_index,
                    "first_pts_s": obj.pts_s,
                    "last_pts_s": obj.pts_s,
                    "observation_count": 0,
                    "status": "terminated",
                    "tracker_name": tracker_name,
                    "tracker_config_hash": config_hash,
                },
            )
            entry["last_frame_index"] = max(entry["last_frame_index"], obj.frame_index)
            entry["last_pts_s"] = max(entry["last_pts_s"], obj.pts_s)
            entry["observation_count"] += 1
            if obj.class_name:
                entry["class_name"] = obj.class_name

    if not summary:
        return 0, 0

    statement = pg_insert(Track).values(list(summary.values()))
    session.execute(
        statement.on_conflict_do_update(
            index_elements=["job_id", "video_id", "track_serial"],
            set_={
                "last_frame_index": func.greatest(
                    Track.last_frame_index, statement.excluded.last_frame_index
                ),
                "last_pts_s": func.greatest(Track.last_pts_s, statement.excluded.last_pts_s),
                "observation_count": Track.observation_count + statement.excluded.observation_count,
                "class_name": statement.excluded.class_name,
                "status": statement.excluded.status,
            },
        )
    )
    serial_to_id = {
        serial: track_id
        for track_id, serial in session.execute(
            select(Track.id, Track.track_serial).where(Track.job_id == job_id)
        )
    }

    rows: list[dict[str, Any]] = []
    for ctxobj in contexts:
        drone = ctxobj.drone_fix
        for obj in ctxobj.tracks:
            track_id = serial_to_id.get(obj.track_serial)
            if track_id is None:
                continue
            rows.append(
                {
                    "track_id": track_id,
                    "video_id": video_id,
                    "frame_index": obj.frame_index,
                    "pts_s": obj.pts_s,
                    "class_name": obj.class_name,
                    "confidence": min(1.0, max(0.0, obj.confidence)),
                    "x1": obj.x1,
                    "y1": obj.y1,
                    "x2": obj.x2,
                    "y2": obj.y2,
                    "drone_lat": drone.lat if drone else None,
                    "drone_lon": drone.lon if drone else None,
                    "drone_altitude_m": drone.altitude_m if drone else None,
                }
            )
    for start in range(0, len(rows), BATCH_SIZE):
        session.execute(insert(TrackObservation), rows[start : start + BATCH_SIZE])
    return len(summary), len(rows)


def mark_frames_analysed(
    session: Session,
    video_id: str,
    job_id: str,
    processed: Sequence[int],
    empty: Sequence[int],
    failed: Sequence[int],
) -> None:
    def _apply(indices: Sequence[int], status: str) -> None:
        if not indices:
            return
        session.execute(
            update(Frame)
            .where(Frame.video_id == video_id, Frame.frame_index.in_(list(indices)))
            .values(inference_status=status, job_id=job_id)
        )

    _apply(processed, "processed")
    _apply(empty, "no_objects_detected")
    _apply(failed, "decode_failed")


# --------------------------------------------------------------------------
# Security events
# --------------------------------------------------------------------------
def store_event(
    session: Session,
    *,
    job_id: str,
    video_id: str,
    hit: RuleHit,
    evidence: Sequence[dict[str, Any]] = (),
) -> Event:
    event = Event(
        job_id=job_id,
        video_id=video_id,
        rule_key=hit.rule_key,
        rule_version=hit.rule_version,
        event_type=hit.event_type,
        track_id=None,
        zone_id=hit.zone_id,
        start_pts_s=hit.start_pts_s,
        end_pts_s=hit.end_pts_s,
        first_frame_index=hit.first_frame_index,
        last_frame_index=hit.last_frame_index,
        severity=hit.severity,
        score=hit.score,
        score_definition=hit.score_definition,
        reason=hit.reason,
        status="triggered",
        review_status="unreviewed",
        dedupe_key=hit.dedupe_key,
    )
    session.add(event)
    session.flush()
    for kind_payload in evidence:
        session.add(
            EventEvidence(
                event_id=event.id,
                frame_index=kind_payload["frame_index"],
                pts_s=kind_payload["pts_s"],
                kind=kind_payload.get("kind", "frame"),
                image_path=kind_payload.get("image_path", ""),
                bbox=kind_payload.get("bbox") or {},
            )
        )
    session.add(
        Alert(
            event_id=event.id,
            video_id=video_id,
            severity=hit.severity,
            headline=_headline(hit),
            status="open",
        )
    )
    return event


def _headline(hit: RuleHit) -> str:
    mapping = {
        "vehicle_entered_restricted_zone": "Vehicle entered a restricted geofence",
        "vehicle_dwelled_in_restricted_zone": "Vehicle stopped inside a restricted geofence",
        "frame_occupancy_threshold_exceeded": "Unusually high vehicle count in view",
        "person_observed": "Person observed in view",
    }
    base = mapping.get(hit.event_type, hit.event_type.replace("_", " ").capitalize())
    return f"{base} at {hit.start_pts_s:.1f}s (frame {hit.first_frame_index})"


def apply_resolution(session: Session, job_id: str, resolution: RuleResolution) -> int:
    result = session.execute(
        update(Event)
        .where(Event.job_id == job_id, Event.dedupe_key == resolution.dedupe_key)
        .values(
            end_pts_s=resolution.end_pts_s,
            last_frame_index=resolution.last_frame_index,
            status="resolved",
            resolved_at=utcnow(),
        )
    )
    return result.rowcount or 0


# --------------------------------------------------------------------------
# Queries used by the API, the dashboard and the agent
# --------------------------------------------------------------------------
def job_result_counts(session: Session, job_id: str) -> dict[str, int]:
    """Authoritative row counts for one job, read after all writes are flushed."""

    def _count(statement) -> int:
        return int(session.scalar(statement) or 0)

    return {
        "detections": _count(select(func.count(Detection.id)).where(Detection.job_id == job_id)),
        "tracks": _count(select(func.count(Track.id)).where(Track.job_id == job_id)),
        "observations": _count(
            select(func.count(TrackObservation.id))
            .join(Track, Track.id == TrackObservation.track_id)
            .where(Track.job_id == job_id)
        ),
        "events": _count(select(func.count(Event.id)).where(Event.job_id == job_id)),
        "alerts": _count(
            select(func.count(Alert.id))
            .join(Event, Event.id == Alert.event_id)
            .where(Event.job_id == job_id)
        ),
    }


def get_video(session: Session, video_id: str) -> VideoAsset | None:
    return session.get(VideoAsset, video_id)


def list_videos(session: Session) -> list[VideoAsset]:
    return list(session.scalars(select(VideoAsset).order_by(VideoAsset.created_at.desc())))


def get_job(session: Session, job_id: str) -> ProcessingJob | None:
    return session.get(ProcessingJob, job_id)


def latest_job(session: Session, video_id: str, *, status: str | None = None) -> ProcessingJob | None:
    statement = select(ProcessingJob).where(ProcessingJob.video_id == video_id)
    if status:
        statement = statement.where(ProcessingJob.status == status)
    return session.scalar(statement.order_by(ProcessingJob.created_at.desc()).limit(1))


def list_jobs(session: Session, *, video_id: str | None = None, limit: int = 50) -> list[ProcessingJob]:
    statement = select(ProcessingJob)
    if video_id:
        statement = statement.where(ProcessingJob.video_id == video_id)
    return list(session.scalars(statement.order_by(ProcessingJob.created_at.desc()).limit(limit)))


@dataclass
class FrameRow:
    frame_index: int
    pts_s: float
    sync_status: str
    inference_status: str
    telemetry_frame_index: int | None


def list_frames(
    session: Session,
    video_id: str,
    *,
    start_frame: int | None = None,
    end_frame: int | None = None,
    start_pts: float | None = None,
    end_pts: float | None = None,
    inference_status: str | None = None,
    limit: int = 500,
    offset: int = 0,
) -> list[FrameRow]:
    statement = select(
        Frame.frame_index, Frame.pts_s, Frame.sync_status, Frame.inference_status, Frame.telemetry_frame_index
    ).where(Frame.video_id == video_id)
    if start_frame is not None:
        statement = statement.where(Frame.frame_index >= start_frame)
    if end_frame is not None:
        statement = statement.where(Frame.frame_index <= end_frame)
    if start_pts is not None:
        statement = statement.where(Frame.pts_s >= start_pts)
    if end_pts is not None:
        statement = statement.where(Frame.pts_s <= end_pts)
    if inference_status:
        statement = statement.where(Frame.inference_status == inference_status)
    statement = statement.order_by(Frame.frame_index).limit(min(limit, 5000)).offset(offset)
    return [FrameRow(*row) for row in session.execute(statement)]


def get_frame(session: Session, video_id: str, frame_index: int) -> Frame | None:
    return session.scalar(
        select(Frame).where(Frame.video_id == video_id, Frame.frame_index == frame_index)
    )


def frame_at_time(session: Session, video_id: str, pts_s: float) -> Frame | None:
    """The frame covering a presentation timestamp, by frame interval not guessing."""
    video = session.get(VideoAsset, video_id)
    if video is None or video.fps_den == 0:
        return None
    index = int(pts_s * video.fps_num / video.fps_den)
    return session.scalar(
        select(Frame).where(Frame.video_id == video_id, Frame.frame_index == index)
    )


def list_telemetry(
    session: Session,
    video_id: str,
    *,
    start_frame: int | None = None,
    end_frame: int | None = None,
    stride: int = 1,
    limit: int = 500,
    offset: int = 0,
) -> list[TelemetrySample]:
    statement = select(TelemetrySample).where(TelemetrySample.video_id == video_id)
    if start_frame is not None:
        statement = statement.where(TelemetrySample.frame_index >= start_frame)
    if end_frame is not None:
        statement = statement.where(TelemetrySample.frame_index <= end_frame)
    if stride > 1:
        statement = statement.where(TelemetrySample.frame_index % stride == 0)
    statement = statement.order_by(TelemetrySample.frame_index).limit(min(limit, 20000)).offset(offset)
    return list(session.scalars(statement))


def telemetry_stats(session: Session, video_id: str) -> dict[str, Any] | None:
    """Aggregate telemetry facts without shipping every row to a caller."""
    row = session.execute(
        select(
            func.count(TelemetrySample.id),
            func.min(TelemetrySample.video_time_s),
            func.max(TelemetrySample.video_time_s),
            func.min(TelemetrySample.drone_altitude_m),
            func.max(TelemetrySample.drone_altitude_m),
            func.min(TelemetrySample.vehicle_speed),
            func.max(TelemetrySample.vehicle_speed),
        ).where(TelemetrySample.video_id == video_id)
    ).one()
    count, first_t, last_t, alt_min, alt_max, speed_min, speed_max = row
    if not count:
        return None
    provenance = dict(
        session.execute(
            select(TelemetrySample.vehicle_provenance, func.count(TelemetrySample.id))
            .where(TelemetrySample.video_id == video_id)
            .group_by(TelemetrySample.vehicle_provenance)
        ).all()
    )
    return {
        "samples": int(count),
        "first_video_time_s": float(first_t),
        "last_video_time_s": float(last_t),
        "drone_altitude_min_m": float(alt_min) if alt_min is not None else None,
        "drone_altitude_max_m": float(alt_max) if alt_max is not None else None,
        "vehicle_speed_min_mps": float(speed_min) if speed_min is not None else None,
        "vehicle_speed_max_mps": float(speed_max) if speed_max is not None else None,
        "vehicle_provenance_counts": {k: int(v) for k, v in provenance.items()},
    }


def telemetry_at(session: Session, video_id: str, frame_index: int) -> TelemetrySample | None:    return session.scalar(
        select(TelemetrySample).where(
            TelemetrySample.video_id == video_id, TelemetrySample.frame_index == frame_index
        )
    )


def telemetry_window(
    session: Session, video_id: str, start_pts: float, end_pts: float, limit: int = 5000
) -> list[TelemetrySample]:
    return list(
        session.scalars(
            select(TelemetrySample)
            .where(
                TelemetrySample.video_id == video_id,
                TelemetrySample.video_time_s >= start_pts,
                TelemetrySample.video_time_s <= end_pts,
            )
            .order_by(TelemetrySample.video_time_s)
            .limit(limit)
        )
    )


def get_track(session: Session, track_id: int) -> Track | None:
    return session.get(Track, track_id)


def track_observations(session: Session, track_id: int, limit: int = 2000) -> list[TrackObservation]:
    return list(
        session.scalars(
            select(TrackObservation)
            .where(TrackObservation.track_id == track_id)
            .order_by(TrackObservation.frame_index)
            .limit(limit)
        )
    )


def observations_in_frame(
    session: Session, video_id: str, frame_index: int
) -> list[TrackObservation]:
    """Tracker state at one frame, for the dashboard overlay."""
    return list(
        session.scalars(
            select(TrackObservation)
            .where(
                TrackObservation.video_id == video_id,
                TrackObservation.frame_index == frame_index,
            )
            .order_by(TrackObservation.id)
        )
    )


def list_tracks(
    session: Session,
    video_id: str,
    *,
    job_id: str | None = None,
    class_name: str | None = None,
    min_observations: int = 1,
    limit: int = 200,
) -> list[Track]:
    statement = select(Track).where(Track.video_id == video_id)
    if job_id:
        statement = statement.where(Track.job_id == job_id)
    if class_name:
        statement = statement.where(Track.class_name == class_name)
    statement = statement.where(Track.observation_count >= min_observations)
    return list(session.scalars(statement.order_by(Track.first_pts_s).limit(limit)))


def detections_in_frame(
    session: Session, video_id: str, frame_index: int, *, job_id: str | None = None
) -> list[Detection]:
    statement = select(Detection).where(
        Detection.video_id == video_id, Detection.frame_index == frame_index
    )
    if job_id:
        statement = statement.where(Detection.job_id == job_id)
    return list(session.scalars(statement.order_by(Detection.detection_ordinal)))


def detections_in_video(
    session: Session, video_id: str, *, job_id: str | None = None, limit: int = 50000
) -> list[Detection]:
    statement = select(Detection).where(Detection.video_id == video_id)
    if job_id:
        statement = statement.where(Detection.job_id == job_id)
    return list(session.scalars(statement.order_by(Detection.frame_index).limit(limit)))


def detection_class_counts(
    session: Session,
    video_id: str,
    *,
    start_pts: float | None = None,
    end_pts: float | None = None,
) -> list[dict[str, Any]]:
    """Detector observation counts per class, optionally within a time window.

    Counts are observations of boxes across processed frames, not unique
    physical objects.
    """
    statement = (
        select(
            Detection.class_name,
            func.count(Detection.id),
            func.avg(Detection.confidence),
            func.min(Detection.frame_index),
            func.max(Detection.frame_index),
        )
        .where(Detection.video_id == video_id)
        .group_by(Detection.class_name)
        .order_by(func.count(Detection.id).desc())
    )
    if start_pts is not None:
        statement = statement.where(Detection.pts_s >= start_pts)
    if end_pts is not None:
        statement = statement.where(Detection.pts_s <= end_pts)
    return [
        {
            "class_name": name,
            "detections": int(count),
            "mean_confidence": round(float(avg), 4),
            "first_frame_index": int(first),
            "last_frame_index": int(last),
        }
        for name, count, avg, first, last in session.execute(statement)
    ]


@dataclass
class EventFilter:
    video_id: str | None = None
    event_type: str | None = None
    severity: str | None = None
    status: str | None = None
    start_after_pts: float | None = None
    end_before_pts: float | None = None
    limit: int = 100
    offset: int = 0


def list_events(session: Session, filters: EventFilter) -> list[Event]:
    statement = select(Event)
    if filters.video_id:
        statement = statement.where(Event.video_id == filters.video_id)
    if filters.event_type:
        statement = statement.where(Event.event_type == filters.event_type)
    if filters.severity:
        statement = statement.where(Event.severity == filters.severity)
    if filters.status:
        statement = statement.where(Event.status == filters.status)
    if filters.start_after_pts is not None:
        statement = statement.where(Event.start_pts_s >= filters.start_after_pts)
    if filters.end_before_pts is not None:
        statement = statement.where(Event.end_pts_s <= filters.end_before_pts)
    statement = statement.order_by(Event.start_pts_s).limit(min(filters.limit, 1000)).offset(filters.offset)
    return list(session.scalars(statement))


def get_event(session: Session, event_id: int) -> Event | None:
    return session.get(Event, event_id)


def event_evidence(session: Session, event_id: int) -> list[EventEvidence]:
    return list(
        session.scalars(
            select(EventEvidence)
            .where(EventEvidence.event_id == event_id)
            .order_by(EventEvidence.frame_index)
        )
    )


def list_alerts(
    session: Session,
    *,
    video_id: str | None = None,
    status: str | None = None,
    severity: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[Alert]:
    statement = select(Alert)
    if video_id:
        statement = statement.where(Alert.video_id == video_id)
    if status:
        statement = statement.where(Alert.status == status)
    if severity:
        statement = statement.where(Alert.severity == severity)
    return list(
        session.scalars(
            statement.order_by(Alert.created_at.desc()).limit(min(limit, 1000)).offset(offset)
        )
    )


def get_alert(session: Session, alert_id: int) -> Alert | None:
    return session.get(Alert, alert_id)


def list_rules(session: Session) -> list[Rule]:
    return list(session.scalars(select(Rule).order_by(Rule.rule_key, Rule.version)))


def get_rule(session: Session, rule_key: str, version: int) -> Rule | None:
    return session.scalar(
        select(Rule).where(Rule.rule_key == rule_key, Rule.version == version)
    )


def get_zone(session: Session, zone_id: str) -> Zone | None:
    return session.get(Zone, zone_id)


def alert_for_event(session: Session, event_id: int) -> Alert | None:
    return session.scalar(select(Alert).where(Alert.event_id == event_id))


def list_zones(session: Session) -> list[Zone]:
    return list(session.scalars(select(Zone).order_by(Zone.id)))


def acknowledge_alert(session: Session, alert_id: int) -> Alert | None:
    alert = session.get(Alert, alert_id)
    if alert is None:
        return None
    if alert.status in ("resolved", "dismissed"):
        return alert
    alert.status = "acknowledged"
    # Stamp the first acknowledgement only; a repeat ack must not rewrite history.
    if alert.acknowledged_at is None:
        alert.acknowledged_at = utcnow()
    session.flush()
    return alert


@dataclass
class Counts:
    videos: int
    frames_indexed: int
    frames_analysed: int
    detections: int
    tracks: int
    events: int
    open_alerts: int


def dashboard_counts(session: Session, video_id: str | None = None) -> Counts:
    def _count(entity, *extra) -> int:
        statement = select(func.count(entity.id))
        conditions = list(extra)
        if video_id is not None:
            conditions.append(entity.video_id == video_id)
        if conditions:
            statement = statement.where(*conditions)
        return int(session.scalar(statement) or 0)

    videos = int(
        session.scalar(
            select(func.count(VideoAsset.id))
            if video_id is None
            else select(func.count(VideoAsset.id)).where(VideoAsset.id == video_id)
        )
        or 0
    )
    return Counts(
        videos=videos,
        frames_indexed=_count(Frame),
        frames_analysed=_count(
            Frame, Frame.inference_status.in_(["processed", "no_objects_detected"])
        ),
        detections=_count(Detection),
        tracks=_count(Track),
        events=_count(Event),
        open_alerts=_count(Alert, Alert.status == "open"),
    )
