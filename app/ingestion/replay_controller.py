"""Replay control: which source frames get inference, and which are skipped.

A recorded video replayed through the processing pipeline keeps its original
timestamps. Sampling is an explicit, recorded experimental choice, and a skipped
frame is never treated as a frame in which nothing was present.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReplayPlan:
    """Deterministic mapping from source frames to processed frames."""

    source_fps: float
    target_fps: float
    stride: int
    frame_count: int | None
    sampled_indices: tuple[int, ...]
    max_frames: int | None = None

    @property
    def effective_fps(self) -> float:
        return self.source_fps / self.stride

    @property
    def sampled_count(self) -> int:
        return len(self.sampled_indices)

    def skipped_count(self) -> int:
        if self.frame_count is None:
            return -1
        return self.frame_count - self.sampled_count

    def describe(self) -> dict[str, object]:
        return {
            "source_fps": round(self.source_fps, 6),
            "requested_target_fps": self.target_fps,
            "stride_frames": self.stride,
            "effective_fps": round(self.effective_fps, 6),
            "frame_count_considered": self.frame_count,
            "sampled_frames": self.sampled_count,
            "skipped_frames": self.skipped_count(),
        }


def plan_replay(
    source_fps: float,
    target_fps: float,
    frame_count: int | None,
    *,
    max_frames: int | None = None,
    start_frame: int = 0,
) -> ReplayPlan:
    """Choose every `stride`-th frame so that sampled fps approximates `target_fps`.

    Sampling is phase-locked to frame 0, so the same config on the same file
    always selects the same frames. That is what makes reprocessing idempotent.
    """
    if source_fps <= 0:
        raise ValueError(f"source_fps must be positive, got {source_fps}")
    if target_fps <= 0:
        raise ValueError(f"target_fps must be positive, got {target_fps}")
    if frame_count is None and max_frames is None:
        raise ValueError("Need frame_count or max_frames to build a replay plan")
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive when set")

    stride = max(1, int(round(source_fps / target_fps)))
    effective = source_fps / stride

    if frame_count is None:
        horizon = (max_frames or 0) + start_frame
    else:
        horizon = frame_count
    if max_frames is not None:
        horizon = min(horizon, max_frames + start_frame)

    indices = tuple(range(start_frame, horizon, stride))
    if stride > 1:
        logger.info(
            "Replay samples every %dth frame: requested %.2f fps, effective %.3f fps (source %.3f fps)",
            stride,
            target_fps,
            effective,
            source_fps,
        )
    return ReplayPlan(
        source_fps=source_fps,
        target_fps=target_fps,
        stride=stride,
        frame_count=horizon,
        sampled_indices=indices,
        max_frames=max_frames,
    )


def contiguous_segments(indices: tuple[int, ...], stride: int) -> list[tuple[int, int]]:
    """Group sampled indices into [start, end) runs where spacing stays at `stride`.

    Used to describe real activity windows per track against the true frame axis.
    """
    if not indices:
        return []
    segments: list[tuple[int, int]] = []
    start = previous = indices[0]
    for index in indices[1:]:
        if index - previous == stride:
            previous = index
            continue
        segments.append((start, previous + stride))
        start = previous = index
    segments.append((start, previous + stride))
    return segments
