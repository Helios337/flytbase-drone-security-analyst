"""Video ingestion.

Metadata is read from the file with ffprobe, never assumed. Frame indices and
presentation timestamps are preserved exactly as they occur in the source.
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class VideoProbeError(RuntimeError):
    """ffprobe could not read the file."""


class NonConstantFrameRateError(RuntimeError):
    """The file is VFR, so index-derived timestamps would be wrong."""


@dataclass(frozen=True)
class VideoMetadata:
    """Facts measured from the actual media file."""

    path: Path
    codec: str
    width: int
    height: int
    fps_num: int
    fps_den: int
    frame_count: int | None
    duration_s: float | None
    size_bytes: int
    checksum_sha256: str
    r_frame_rate: Fraction
    avg_frame_rate: Fraction
    container: str

    @property
    def fps(self) -> float:
        return self.fps_num / self.fps_den

    @property
    def frame_interval_s(self) -> float:
        return self.fps_den / self.fps_num

    @property
    def is_constant_frame_rate(self) -> bool:
        """True when every frame has the same nominal duration.

        Only then is `index * frame_interval` a valid timestamp, so we refuse to
        derive timestamps from indices for VFR media.
        """
        if self.avg_frame_rate == 0 or self.r_frame_rate == 0:
            return False
        return abs(float(self.avg_frame_rate) - float(self.r_frame_rate)) < 1e-6

    def pts_for_index(self, frame_index: int) -> float:
        """Presentation timestamp in seconds, relative to file start."""
        if not self.is_constant_frame_rate:
            raise NonConstantFrameRateError(
                f"{self.path.name} is not CFR (r={self.r_frame_rate}, avg={self.avg_frame_rate}); "
                "per-frame timestamps must be extracted with ffprobe instead of derived."
            )
        return frame_index * self.frame_interval_s


@dataclass(frozen=True)
class FrameRef:
    """A stable reference to one source frame. No image data, no derived text."""

    video_id: str
    frame_index: int
    pts_s: float


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_rate(value: str) -> Fraction:
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError):
        return Fraction(0, 1)


def probe_video(path: Path, *, compute_checksum: bool = True) -> VideoMetadata:
    """Read real stream metadata from `path` using ffprobe."""
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")

    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration",
            "-show_entries",
            "format=format_name,duration,size",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise VideoProbeError(f"ffprobe failed for {path}: {proc.stderr.strip()}")

    payload = json.loads(proc.stdout or "{}")
    streams = payload.get("streams") or []
    if not streams:
        raise VideoProbeError(f"No video stream in {path}")
    stream = streams[0]
    container = payload.get("format") or {}

    r_rate = _parse_rate(str(stream.get("r_frame_rate", "0/1")))
    avg_rate = _parse_rate(str(stream.get("avg_frame_rate", "0/1")))
    if r_rate == 0:
        raise VideoProbeError(f"Unreadable frame rate in {path}")

    nb_frames = stream.get("nb_frames")
    frame_count = int(nb_frames) if nb_frames not in (None, "N/A", "") else None
    duration = stream.get("duration") or container.get("duration")
    duration_s = float(duration) if duration not in (None, "N/A", "") else None
    size_bytes = int(container.get("size") or path.stat().st_size)

    return VideoMetadata(
        path=path,
        codec=str(stream.get("codec_name", "unknown")),
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps_num=r_rate.numerator,
        fps_den=r_rate.denominator,
        frame_count=frame_count,
        duration_s=duration_s,
        size_bytes=size_bytes,
        checksum_sha256=sha256_file(path) if compute_checksum else "",
        r_frame_rate=r_rate,
        avg_frame_rate=avg_rate,
        container=str(container.get("format_name", "unknown")),
    )


class VideoReader:
    """Sequential and random-access decoding of the original video.

    Decode failures are recorded rather than hidden, so that a missing frame
    can never be mistaken for a frame that was analysed and found empty.
    """

    def __init__(self, metadata: VideoMetadata, video_id: str) -> None:
        self.metadata = metadata
        self.video_id = video_id
        self._capture: cv2.VideoCapture | None = None
        self.decode_errors: list[int] = []
        self.skipped_frames: list[int] = []
        self.frames_read = 0

    # --- lifecycle ---
    def open(self) -> "VideoReader":
        if self._capture is not None:
            return self
        capture = cv2.VideoCapture(str(self.metadata.path))
        if not capture.isOpened():
            raise VideoProbeError(f"OpenCV could not open {self.metadata.path}")
        self._capture = capture
        return self

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> "VideoReader":
        return self.open()

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @property
    def capture(self) -> cv2.VideoCapture:
        if self._capture is None:
            self.open()
        assert self._capture is not None
        return self._capture

    # --- reading ---
    def iter_frames(
        self,
        indices: Iterator[int] | list[int] | range | None = None,
    ) -> Iterator[tuple[FrameRef, np.ndarray]]:
        """Yield decoded frames.

        With `indices` the reader seeks per index, which is what a sampled
        replay does. Without it, frames are read strictly sequentially, which
        is faster and is what a dense pass does.
        """
        if indices is None:
            yield from self._iter_sequential()
        else:
            for index in indices:
                frame = self.read_frame(index)
                if frame is not None:
                    yield FrameRef(self.video_id, index, self.metadata.pts_for_index(index)), frame

    def _iter_sequential(self) -> Iterator[tuple[FrameRef, np.ndarray]]:
        capture = self.capture
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                if self.metadata.frame_count is not None and index < self.metadata.frame_count:
                    self.decode_errors.append(index)
                    logger.warning("Decode error at frame %d of %s", index, self.video_id)
                    # Advance past the bad frame rather than stopping the pass.
                    capture.set(cv2.CAP_PROP_POS_FRAMES, index + 1)
                    index += 1
                    continue
                break
            self.frames_read += 1
            yield FrameRef(self.video_id, index, self.metadata.pts_for_index(index)), frame
            index += 1
            if self.metadata.frame_count is not None and index >= self.metadata.frame_count:
                break

    def read_frame(self, frame_index: int) -> np.ndarray | None:
        """Seek to and return one frame, or None if it could not be decoded."""
        if frame_index < 0:
            raise ValueError(f"Negative frame index: {frame_index}")
        if self.metadata.frame_count is not None and frame_index >= self.metadata.frame_count:
            return None
        capture = self.capture
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok or frame is None:
            self.decode_errors.append(frame_index)
            return None
        self.frames_read += 1
        return frame

    def read_at_time(self, seconds: float, *, tolerance_s: float | None = None) -> tuple[FrameRef, np.ndarray] | None:
        """Seek to the nearest source frame covering `seconds`."""
        if seconds < 0:
            raise ValueError(f"Negative time: {seconds}")
        target = int(round(seconds / self.metadata.frame_interval_s))
        if self.metadata.frame_count is not None:
            target = min(target, self.metadata.frame_count - 1)

        frame = self.read_frame(target)
        if frame is None:
            return None
        ref = FrameRef(self.video_id, target, self.metadata.pts_for_index(target))
        if tolerance_s is not None and abs(ref.pts_s - seconds) > tolerance_s:
            logger.warning(
                "Seek to %.3fs landed at frame %d (%.3fs), outside tolerance %.3fs",
                seconds,
                target,
                ref.pts_s,
                tolerance_s,
            )
        return ref, frame

    def frame_ref(self, frame_index: int) -> FrameRef:
        return FrameRef(self.video_id, frame_index, self.metadata.pts_for_index(frame_index))
