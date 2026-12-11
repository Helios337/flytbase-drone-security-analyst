"""Download the recorded dataset and detector weights into the image at build time.

Railway's smallest volume is 500 MB, which cannot hold the 659 MB source video.
Baking the files into the image keeps the recording immutable and leaves the
volume for evidence artefacts only.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from bootstrap_dataset import (
    DATASET_FILES,
    DATASET_REPO,
    EXPECTED_VIDEO_BYTES,
    MODEL_REPO,
    VIDEO_FILE,
    VIDEO_SHA256_PREFIX,
    fetch,
    sha256_file,
)

DEFAULT_DEST = Path("/opt/assets")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DEST
    data_root = dest / "airlock"
    weights = dest / "models" / "visdrone-yolo11s" / "yolo11s-visdrone.pt"
    logging.info("Baking assets into %s", dest)

    for name in DATASET_FILES:
        path = fetch(DATASET_REPO, name, repo_type="dataset", local_dir=data_root)
        logging.info("  %s (%d bytes)", name, path.stat().st_size)
    if not weights.is_file():
        path = fetch(MODEL_REPO, "yolo11s-visdrone.pt", repo_type="model", local_dir=weights.parent)
        logging.info("  weights (%d bytes)", path.stat().st_size)

    video = data_root / VIDEO_FILE
    if video.stat().st_size != EXPECTED_VIDEO_BYTES:
        logging.error("Baked video is %d bytes, expected %d", video.stat().st_size, EXPECTED_VIDEO_BYTES)
        return 1
    digest = sha256_file(video)
    if not digest.startswith(VIDEO_SHA256_PREFIX):
        logging.error("Baked video checksum %s does not match the dataset", digest)
        return 1
    logging.info("Baked video verified: sha256 %s...", digest[:12])
    return 0


if __name__ == "__main__":
    sys.exit(main())
