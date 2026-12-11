"""Register the configured real video and its matching telemetry in the database.

Registration is idempotent: the video row is keyed by a checksum-derived id,
frames and telemetry rows upsert on (video_id, frame_index), and zones/rules
upsert on their natural keys.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.orm import Session

from app.config import Settings
from app.database import repository
from app.ingestion.manifest import build_manifest, stable_video_id, write_manifest
from app.ingestion.synchronizer import Synchronizer
from app.ingestion.telemetry_reader import read_synchronized_telemetry
from app.ingestion.video_reader import probe_video
from app.security.rule_engine import load_rules, load_zone_config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RegistrationResult:
    video_id: str
    video_path: Path
    frame_count: int
    telemetry_rows: int
    matched_frames: int
    unmatched_video_frames: int
    coverage: float
    zones: int
    rules: int
    manifest_path: Path


def register_dataset(session: Session, settings: Settings) -> RegistrationResult:
    video_path = settings.video_path
    telemetry_path = settings.sync_telemetry_path
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not telemetry_path.exists():
        raise FileNotFoundError(f"Synchronized telemetry not found: {telemetry_path}")

    metadata = probe_video(video_path, compute_checksum=True)
    video_id = stable_video_id(metadata.checksum_sha256)
    samples, audit = read_synchronized_telemetry(telemetry_path, compute_checksum=True)
    sync = Synchronizer(metadata, samples, video_id).align()

    manifest = build_manifest(metadata, audit, sync, video_id=video_id, record_type="recorded")
    manifest_path = write_manifest(manifest, settings.artifacts_root / "manifests")

    repository.upsert_video(session, manifest)
    repository.upsert_manifest_path(session, video_id, str(manifest_path))
    frames_indexed = repository.index_frames(session, metadata, sync, video_id)
    telemetry_rows = repository.index_telemetry(session, video_id, samples, audit)

    zones, descriptions = load_zone_config(settings.security_rules_file)
    repository.sync_zones(session, zones, descriptions)
    rules = load_rules(settings.security_rules_file)
    repository.sync_rules(session, rules)

    session.commit()
    logger.info(
        "Registered %s: %d frames, %d telemetry rows, coverage %.6f, %d zones, %d rules",
        video_id,
        frames_indexed,
        telemetry_rows,
        sync.coverage,
        len(zones),
        len(rules),
    )
    return RegistrationResult(
        video_id=video_id,
        video_path=video_path,
        frame_count=frames_indexed,
        telemetry_rows=telemetry_rows,
        matched_frames=sync.matched_count,
        unmatched_video_frames=len(sync.unmatched_video_frames),
        coverage=sync.coverage,
        zones=len(zones),
        rules=len(rules),
        manifest_path=manifest_path,
    )
