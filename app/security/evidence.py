"""Evidence image writer.

Evidence files are pointers in the database and bytes on disk. They are never
stored as blobs in PostgreSQL. Paths are recorded relative to the artifacts
root so the database stays portable across machines.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2

from app.ingestion.video_reader import VideoMetadata, VideoReader

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvidenceRef:
    frame_index: int
    pts_s: float
    kind: str
    image_path: str
    bbox: dict[str, float] | None = None

    def as_payload(self) -> dict:
        return {
            "frame_index": self.frame_index,
            "pts_s": self.pts_s,
            "kind": self.kind,
            "image_path": self.image_path,
            "bbox": self.bbox or {},
        }


def evidence_folder(root: Path, video_id: str, dedupe_key: str) -> Path:
    """Deterministic per-event folder, so retries overwrite rather than duplicate."""
    token = hashlib.sha256(dedupe_key.encode("utf-8")).hexdigest()[:12]
    return root / "evidence" / video_id / token


def write_frame_evidence(
    reader: VideoReader,
    metadata: VideoMetadata,
    *,
    root: Path,
    video_id: str,
    dedupe_key: str,
    frame_indices: Sequence[int],
    quality: int = 88,
    bbox: dict[str, float] | None = None,
) -> list[EvidenceRef]:
    """Write one JPEG per unique frame index. Returns refs sorted by frame index.

    Frames are re-decoded from the source video on demand: keeping a pixel
    buffer of recent frames would cost hundreds of megabytes.
    """
    folder = evidence_folder(root, video_id, dedupe_key)
    folder.mkdir(parents=True, exist_ok=True)
    refs: list[EvidenceRef] = []
    for index in sorted(set(int(i) for i in frame_indices)):
        image = reader.read_frame(index)
        if image is None:
            logger.warning("No evidence image for frame %s of %s (decode failed)", index, video_id)
            continue
        path = folder / f"frame_{index:06d}.jpg"
        if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)]):
            logger.warning("Could not write evidence image %s", path)
            continue
        refs.append(
            EvidenceRef(
                frame_index=index,
                pts_s=metadata.pts_for_index(index),
                kind="crop" if bbox else "frame",
                image_path=path.relative_to(root).as_posix(),
                bbox=bbox,
            )
        )
    return refs
