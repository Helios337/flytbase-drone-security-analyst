"""Asset manifest: stable identity and provenance for a registered video.

The video ID is derived from the source file checksum, so re-registering the
same file yields the same ID and reprocessing cannot fork identity.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from app.ingestion.synchronizer import SyncReport
from app.ingestion.telemetry_reader import TelemetryAudit
from app.ingestion.video_reader import VideoMetadata

logger = logging.getLogger(__name__)

DATASET_ATTRIBUTION = {
    "name": "AirLock+",
    "release": "WACV 2026",
    "dataset_id": "zhiyundeng/AirLock-WACV2026",
    "license": "CC BY 4.0",
    "authors": "Zhiyun Deng, Austin Case, Luis Sentis",
    "citation": (
        "AirLock+: Scaling UAV-to-Satellite Image Registration for Target Geolocalization "
        "and Geospatial Augmented Reality, WACV 2026, pp. 3340-3349."
    ),
    "url": "https://airlock-wacv2026.github.io/",
}


def stable_video_id(checksum_sha256: str, prefix: str = "vid") -> str:
    """Deterministic, content-derived ID so the same file always maps to one asset."""
    if not checksum_sha256:
        raise ValueError("Cannot derive a stable video ID without a source checksum")
    return f"{prefix}_{checksum_sha256[:12]}"


@dataclass
class AssetManifest:
    video_id: str
    video: dict[str, object]
    telemetry: dict[str, object]
    synchronization: dict[str, object]
    dataset: dict[str, object] = field(default_factory=lambda: dict(DATASET_ATTRIBUTION))
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)


def build_manifest(
    metadata: VideoMetadata,
    telemetry_audit: TelemetryAudit,
    sync_report: SyncReport,
    *,
    video_id: str,
    record_type: str = "recorded",
    replay_plan: dict[str, object] | None = None,
) -> AssetManifest:
    video = {
        "source_path": str(metadata.path),
        "relative_source_path": metadata.path.name,
        "checksum_sha256": metadata.checksum_sha256,
        "codec": metadata.codec,
        "container": metadata.container,
        "width": metadata.width,
        "height": metadata.height,
        "fps_num": metadata.fps_num,
        "fps_den": metadata.fps_den,
        "fps": round(metadata.fps, 6),
        "frame_count": metadata.frame_count,
        "duration_s": metadata.duration_s,
        "size_bytes": metadata.size_bytes,
        "constant_frame_rate": metadata.is_constant_frame_rate,
        # Provenance flags: this is recorded footage replayed through a live-style
        # pipeline. It is never presented as a live feed.
        "record_type": record_type,
        "replayed": True,
        "telemetry_source": "synchronized",
    }
    if replay_plan is not None:
        video["replay_plan"] = replay_plan

    return AssetManifest(
        video_id=video_id,
        video=video,
        telemetry=asdict(telemetry_audit),
        synchronization=sync_report.as_dict(),
    )


def write_manifest(manifest: AssetManifest, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{manifest.video_id}_manifest.json"
    path.write_text(manifest.to_json(), encoding="utf-8")
    logger.info("Wrote asset manifest to %s", path)
    return path
