"""Fetch the recorded dataset and detector weights into the runtime volume.

Run at container start. Everything is idempotent: existing files are kept, and
the video is re-checked against the checksum measured at registration so a
truncated download can never be fed to the pipeline as real footage.
"""

from __future__ import annotations

import hashlib
import logging
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

from app.config import get_settings

DATASET_REPO = "zhiyundeng/AirLock-WACV2026"
MODEL_REPO = "erbayat/yolov11s-visdrone"
VIDEO_FILE = "uav-video/1080p/DJI_1002_1080p.mp4"
VIDEO_SHA256_PREFIX = "86ecfd79e1cd"
EXPECTED_VIDEO_BYTES = 658_996_466

DATASET_FILES = (
    VIDEO_FILE,
    "uav-video/calibration/dji_air2s_1080p.yaml",
    "telemetry/synchronized/DJI_1002.csv",
    "telemetry/synchronized/manifest.csv",
    "telemetry/uav/DJI_1002.csv",
    "telemetry/vehicle/DJI_1002.csv",
    "telemetry/vehicle/manifest.csv",
    "telemetry/vehicle-video-aligned/DJI_1002.csv",
    "LICENSE",
    "README.md",
)

logger = logging.getLogger("bootstrap")


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(repo_id: str, filename: str, *, repo_type: str, local_dir: Path) -> Path:
    path = hf_hub_download(
        repo_id=repo_id, filename=filename, repo_type=repo_type, local_dir=str(local_dir)
    )
    return Path(path)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = get_settings()
    data_root = settings.data_root
    video_path = data_root / VIDEO_FILE
    weights = settings.model_weights_path

    missing = [
        name
        for name in DATASET_FILES
        if not (data_root / name).is_file() or (data_root / name).stat().st_size == 0
    ]
    if missing:
        logger.info("Downloading %d dataset files from %s", len(missing), DATASET_REPO)
        for name in missing:
            path = fetch(DATASET_REPO, name, repo_type="dataset", local_dir=data_root)
            logger.info("  %s (%d bytes)", name, path.stat().st_size)
    else:
        logger.info("Dataset files already present under %s", data_root)

    if not weights.is_file():
        logger.info("Downloading detector weights from %s", MODEL_REPO)
        path = fetch(MODEL_REPO, "yolo11s-visdrone.pt", repo_type="model", local_dir=weights.parent)
        logger.info("  weights %d bytes", path.stat().st_size)

    size = video_path.stat().st_size
    if size != EXPECTED_VIDEO_BYTES:
        logger.error(
            "Video is %d bytes, expected %d. Refusing to index a partial file.",
            size,
            EXPECTED_VIDEO_BYTES,
        )
        return 1
    digest = sha256_file(video_path)
    if not digest.startswith(VIDEO_SHA256_PREFIX):
        logger.error("Video checksum %s does not match the registered asset.", digest)
        return 1
    logger.info("Video verified: %s bytes, sha256 %s...", size, digest[:12])
    return 0


if __name__ == "__main__":
    sys.exit(main())
