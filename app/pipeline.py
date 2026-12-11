"""Processing pipeline: real video + real telemetry -> detections, tracks, events.

This module is deliberately synchronous and free of API concerns. The worker
owns job claiming and status; the pipeline owns one job's actual work.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from sqlalchemy.orm import Session

from app.config import Settings
from app.context.entity_manager import (
    INFERENCE_EMPTY,
    INFERENCE_PROCESSED,
    FrameContext,
    build_frame_context,
)
from app.database import repository
from app.database.models import ProcessingJob
from app.ingestion.manifest import stable_video_id
from app.ingestion.replay_controller import plan_replay
from app.ingestion.synchronizer import Synchronizer
from app.ingestion.telemetry_reader import TelemetrySample, read_synchronized_telemetry
from app.ingestion.video_reader import VideoReader, probe_video
from app.perception.detector import build_detector
from app.perception.tracker import ByteTrackTracker, TrackerConfig
from app.security.evidence import write_frame_evidence
from app.security.rule_engine import RuleEngine, build_engine

logger = logging.getLogger(__name__)

FLUSH_EVERY_FRAMES = 40


@dataclass(frozen=True)
class ProcessingConfig:
    start_frame: int = 0
    max_frames: int | None = None
    inference_fps: float = 5.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "ProcessingConfig":
        payload = payload or {}
        return cls(
            start_frame=int(payload.get("start_frame", 0)),
            max_frames=(
                int(payload["max_frames"]) if payload.get("max_frames") is not None else None
            ),
            inference_fps=float(payload.get("inference_fps", 5.0)),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "start_frame": self.start_frame,
            "max_frames": self.max_frames,
            "inference_fps": self.inference_fps,
        }

    def __post_init__(self) -> None:
        if self.start_frame < 0:
            raise ValueError("start_frame must be >= 0")
        if self.max_frames is not None and self.max_frames <= 0:
            raise ValueError("max_frames must be positive when given")
        if not 0 < self.inference_fps <= 60:
            raise ValueError("inference_fps must be within (0, 60]")

    def config_hash(self) -> str:
        encoded = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


def build_tracker(settings: Settings, inference_fps: float) -> ByteTrackTracker:
    return ByteTrackTracker(
        TrackerConfig(
            track_high_thresh=settings.track_high_thresh,
            track_low_thresh=settings.track_low_thresh,
            new_track_thresh=settings.new_track_thresh,
            track_buffer=settings.track_buffer,
            match_thresh=settings.match_thresh,
            fuse_score=settings.fuse_score,
            inference_fps=inference_fps,
        )
    )


def process_job(session: Session, job: ProcessingJob, settings: Settings) -> dict[str, Any]:
    """Run one processing job. Caller owns retry bookkeeping.

    Raises on unrecoverable errors; the worker marks the job failed. Result rows
    are written incrementally so a long run is observable while it is running.
    """
    config = ProcessingConfig.from_dict(job.config)
    video = repository.get_video(session, job.video_id)
    if video is None:
        raise ValueError(f"Video {job.video_id} is not registered; call /api/videos/register")

    video_path = Path(video.source_path)
    metadata = probe_video(video_path, compute_checksum=True)
    if stable_video_id(metadata.checksum_sha256) != job.video_id:
        raise ValueError(
            f"Video at {video_path} does not match registered id {job.video_id}; refusing to run"
        )
    if not metadata.is_constant_frame_rate:
        raise ValueError(f"Video {video_path} is not constant frame rate; not supported")

    samples, _audit = read_synchronized_telemetry(
        settings.sync_telemetry_path, compute_checksum=False
    )
    sync = Synchronizer(metadata, samples, job.video_id).align()
    sample_by_index: dict[int, TelemetrySample] = {s.sample_index: s for s in samples}

    plan = plan_replay(
        metadata.fps,
        config.inference_fps,
        metadata.frame_count or 0,
        max_frames=config.max_frames,
        start_frame=config.start_frame,
    )
    requested = list(plan.sampled_indices)
    if not requested:
        raise ValueError("Replay plan selected no frames; check start_frame/max_frames")

    logger.info(
        "Job %s: %d of %d source frames at %.3f fps (stride %d), video %s",
        job.id,
        len(requested),
        plan.frame_count,
        plan.effective_fps,
        plan.stride,
        job.video_id,
    )

    detector = build_detector(settings)
    detector.load()
    tracker = build_tracker(settings, plan.effective_fps)
    engine: RuleEngine = build_engine(settings.security_rules_file)

    repository.clear_job_results(session, job.id)
    repository.update_job(session, job.id, stage="perceiving", progress=0.0)
    session.commit()

    stats = repository.StorageStats()
    metrics: dict[str, Any] = {
        "requested_frames": len(requested),
        "stride": plan.stride,
        "effective_fps": round(plan.effective_fps, 6),
        "detector": detector.info.config_dict(),
        "tracker": tracker.config.as_dict(),
        "rules": [
            {"key": r.key, "version": r.version, "enabled": r.enabled} for r in engine.rules
        ],
    }
    inference_ms_total = 0.0
    inferred = 0
    batch: list[FrameContext] = []
    batch_processed: list[int] = []
    batch_empty: list[int] = []
    batch_failed: list[int] = []
    started = time.monotonic()

    def flush() -> None:
        nonlocal batch, batch_processed, batch_empty, batch_failed
        if batch:
            stats.detections += repository.store_detections(session, job.id, detector.info, batch)
            tracks, observations = repository.store_tracks(
                session, job.id, job.video_id, batch, tracker.name, tracker.config
            )
            stats.tracks += tracks
            stats.observations += observations
        repository.mark_frames_analysed(
            session, job.video_id, job.id, batch_processed, batch_empty, batch_failed
        )
        stats.frames_processed += len(batch_processed)
        stats.frames_empty += len(batch_empty)
        stats.frames_failed += len(batch_failed)
        batch = []
        batch_processed = []
        batch_empty = []
        batch_failed = []
        done = stats.frames_processed + stats.frames_empty + stats.frames_failed
        progress = done / len(requested)
        repository.update_job(session, job.id, progress=min(0.99, progress))
        repository.heartbeat(session, job.id, settings.worker_lease_s)
        session.commit()

    with VideoReader(metadata, job.video_id) as reader:
        for frame_index in requested:
            image = reader.read_frame(frame_index)
            if image is None:
                batch_failed.append(frame_index)
                if len(batch_failed) >= FLUSH_EVERY_FRAMES:
                    flush()
                continue
            height, width = image.shape[:2]
            detections = detector.detect(image, frame_index, metadata.pts_for_index(frame_index))
            inference_ms_total += detections.inference_ms
            inferred += 1
            tracked = tracker.update(detections)

            alignment = sync.alignment_for(frame_index)
            telemetry = None
            if alignment is not None and alignment.telemetry_sample_index is not None:
                telemetry = sample_by_index.get(alignment.telemetry_sample_index)

            context = build_frame_context(
                video_id=job.video_id,
                frame=detections,
                tracked=tracked,
                alignment=alignment,
                sample=telemetry,
            )
            batch.append(context)
            if detections.is_empty:
                batch_empty.append(frame_index)
            else:
                batch_processed.append(frame_index)

            result = engine.evaluate(context)
            for hit in result.hits:
                evidence = write_frame_evidence(
                    reader,
                    metadata,
                    root=settings.artifacts_root,
                    video_id=job.video_id,
                    dedupe_key=hit.dedupe_key,
                    frame_indices=hit.evidence_frame_indices,
                    quality=settings.evidence_jpeg_quality,
                )
                repository.store_event(
                    session,
                    job_id=job.id,
                    video_id=job.video_id,
                    hit=hit,
                    evidence=[ref.as_payload() for ref in evidence],
                )
                stats.events += 1
                stats.alerts += 1
                stats.evidence += len(evidence)
            for resolution in result.resolutions:
                repository.apply_resolution(session, job.id, resolution)

            if len(batch) >= FLUSH_EVERY_FRAMES:
                flush()

    flush()
    elapsed = time.monotonic() - started
    repository.update_job(session, job.id, stage="finalising", progress=0.99)
    session.commit()
    repository.supersede_other_jobs(session, job.video_id, job.id)

    stored = repository.job_result_counts(session, job.id)
    metrics.update(
        {
            "processed_frames": stats.frames_processed,
            "empty_frames": stats.frames_empty,
            "failed_frames": stats.frames_failed,
            # Read back from the database: per-batch sums would double-count a
            # track whose observations span two flush windows.
            "detections": stored["detections"],
            "tracks": stored["tracks"],
            "observations": stored["observations"],
            "events": stored["events"],
            "alerts": stored["alerts"],
            "evidence_images": stats.evidence,
            "elapsed_s": round(elapsed, 3),
            "processed_fps": round(
                (stats.frames_processed + stats.frames_empty) / elapsed, 4
            )
            if elapsed > 0
            else None,
            "mean_inference_ms": round(inference_ms_total / max(1, inferred), 3),
            "decode_errors": len(reader.decode_errors),
            "inference_status_counts": {
                INFERENCE_PROCESSED: stats.frames_processed,
                INFERENCE_EMPTY: stats.frames_empty,
                "decode_failed": stats.frames_failed,
                "not_processed": plan.skipped_count(),
            },
        }
    )
    return metrics


def iter_job_metrics(metrics: dict[str, Any]) -> Iterable[tuple[str, Any]]:
    """Small helper used by the CLI summary; keeps key order stable for humans."""
    for key in (
        "processed_frames",
        "empty_frames",
        "failed_frames",
        "detections",
        "tracks",
        "events",
        "alerts",
        "elapsed_s",
        "processed_fps",
        "mean_inference_ms",
    ):
        yield key, metrics.get(key)
