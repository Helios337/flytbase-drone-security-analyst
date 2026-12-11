"""Processing worker: claims jobs from PostgreSQL and runs the pipeline.

Run as a separate process from the API:

    python -m app.worker            # poll forever
    python -m app.worker --once     # process at most one job
    python -m app.worker --register # register the configured dataset, then exit
    python -m app.worker --submit --max-frames 600 --fps 5
"""

from __future__ import annotations

import argparse
import logging
import signal
import time
import uuid
from typing import Any

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.connection import session_scope
from app.database.repository import claim_next_job, create_job, find_reusable_job, update_job
from app.database.models import ProcessingJob
from app.ingestion.registration import register_dataset
from app.pipeline import ProcessingConfig, process_job

logger = logging.getLogger(__name__)


def enqueue_job(
    session: Session,
    settings: Settings,
    video_id: str,
    config: ProcessingConfig,
    *,
    reuse: bool = True,
) -> tuple[ProcessingJob, bool]:
    """Create a queued job, or return an existing succeeded job for the same config."""
    config_hash = config.config_hash()
    if reuse:
        existing = find_reusable_job(session, video_id, config_hash)
        if existing is not None:
            return existing, False
    job_id = "job_" + uuid.uuid4().hex[:16]
    job = create_job(
        session,
        job_id=job_id,
        video_id=video_id,
        config=config.as_dict(),
        config_hash=config_hash,
        job_type="process_video",
        max_attempts=settings.worker_max_attempts,
    )
    return job, True


def run_one(settings: Settings) -> bool:
    """Claim and process a single job. Returns False when the queue is empty."""
    with session_scope() as session:
        claimed = claim_next_job(session, settings.worker_lease_s)
        job_id = claimed.id if claimed is not None else None
    if job_id is None:
        return False

    logger.info("Claimed job %s", job_id)
    with session_scope() as session:
        job = session.get(ProcessingJob, job_id)
        if job is None:
            return True
        try:
            metrics = process_job(session, job, settings)
        except Exception as exc:  # noqa: BLE001 - worker boundary reports all failures
            session.rollback()
            fresh = session.get(ProcessingJob, job_id)
            attempts = fresh.attempts if fresh else settings.worker_max_attempts
            max_attempts = fresh.max_attempts if fresh else settings.worker_max_attempts
            retryable = attempts < max_attempts
            logger.exception("Job %s failed (attempt %s/%s)", job_id, attempts, max_attempts)
            update_job(
                session,
                job_id,
                status="queued" if retryable else "failed",
                stage="error",
                error=f"{type(exc).__name__}: {exc}"[:2000],
                finished=not retryable,
            )
            session.commit()
            return True
        update_job(
            session,
            job_id,
            status="succeeded",
            stage="done",
            progress=1.0,
            metrics=metrics,
            finished=True,
        )
        session.commit()
    logger.info(
        "Job %s succeeded: %s frames processed, %s detections, %s events",
        job_id,
        metrics.get("processed_frames"),
        metrics.get("detections"),
        metrics.get("events"),
    )
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Drone security analyst worker")
    parser.add_argument("--once", action="store_true", help="Process at most one job then exit")
    parser.add_argument("--register", action="store_true", help="Register dataset then exit")
    parser.add_argument("--submit", action="store_true", help="Queue a processing job")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    settings = get_settings()

    if args.register or args.submit:
        with session_scope() as session:
            result = register_dataset(session, settings)
            print(
                f"Registered {result.video_id}: {result.frame_count} frames, "
                f"{result.telemetry_rows} telemetry rows, coverage {result.coverage:.6f}, "
                f"{result.zones} zones, {result.rules} rules -> {result.manifest_path}"
            )
            if not args.submit:
                return 0
            config = ProcessingConfig(
                start_frame=args.start_frame,
                max_frames=args.max_frames,
                inference_fps=args.fps if args.fps is not None else settings.inference_fps,
            )
            job, created = enqueue_job(session, settings, result.video_id, config)
            print(
                f"{'Queued' if created else 'Reusing'} job {job.id} "
                f"(status {job.status}, config {job.config})"
            )
        if not (args.submit and args.once):
            return 0

    stopping = False

    def _stop(signum: int, _frame: Any) -> None:
        nonlocal stopping
        logger.info("Signal %s received; finishing gracefully", signum)
        stopping = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    while not stopping:
        worked = run_one(settings)
        if args.once:
            break
        if not worked:
            time.sleep(settings.worker_poll_interval_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
