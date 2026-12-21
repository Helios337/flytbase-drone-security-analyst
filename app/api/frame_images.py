"""Decode source frames on demand for clients that do not share the video volume.

The keyframe index and every count live in PostgreSQL; pixels stay in the
original file. Splitting API and dashboard into separate hosts means the
dashboard cannot open that file, so it asks the API for a JPEG instead.
"""

from __future__ import annotations

import logging
import threading
from functools import lru_cache
from pathlib import Path

import cv2

from app.ingestion.video_reader import VideoReader, probe_video

logger = logging.getLogger(__name__)


class FrameImageCache:
    """One open decoder per video, serialized because a capture is not thread-safe."""

    def __init__(self, quality: int = 90) -> None:
        self._quality = quality
        self._lock = threading.Lock()
        self._readers: dict[str, VideoReader] = {}

    def _reader(self, video_id: str, path: Path) -> VideoReader:
        reader = self._readers.get(video_id)
        if reader is None:
            reader = VideoReader(probe_video(path, compute_checksum=False), video_id)
            reader.open()
            self._readers[video_id] = reader
            logger.info("Opened frame decoder for %s at %s", video_id, path)
        return reader

    def frame_jpeg(
        self, video_id: str, path: Path, frame_index: int, width: int | None = None
    ) -> bytes | None:
        with self._lock:
            reader = self._reader(video_id, path)
            image = reader.read_frame(frame_index)
            if image is None:
                return None
            if width and width < image.shape[1]:
                height = int(image.shape[0] * width / image.shape[1])
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            ok, buffer = cv2.imencode(
                ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self._quality]
            )
            return buffer.tobytes() if ok else None


@lru_cache(maxsize=1)
def frame_image_cache() -> FrameImageCache:
    return FrameImageCache()
