"""Frame-index synchronization between video and telemetry.

The AirLock+ release documents `frame_index` in the synchronized CSV as the
zero-based UAV telemetry sample index, with `video_time_s` already placed on the
matching MP4's timeline. We therefore join on that documented index, never on a
nearest-timestamp search, and we report every residual disagreement instead of
smoothing it away.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from app.ingestion.telemetry_reader import TelemetrySample
from app.ingestion.video_reader import VideoMetadata


class SyncStatus(StrEnum):
    """Outcome of aligning one source video frame to telemetry."""

    EXACT = "exact"
    """Same documented index, and the source timestamps agree to within half a frame."""

    INDEX_DRIFT = "index_mapped_drift"
    """Same documented index, but the source clocks disagree by more than half a frame."""

    UNMATCHED = "unmatched"
    """No telemetry row carries this frame index. Missing, not zero."""


@dataclass(frozen=True)
class FrameAlignment:
    frame_index: int
    pts_s: float
    telemetry_sample_index: int | None
    telemetry_time_s: float | None
    deviation_s: float | None
    status: SyncStatus


@dataclass
class SyncReport:
    video_id: str
    video_frame_count: int | None
    telemetry_row_count: int
    frame_interval_s: float
    tolerance_s: float

    aligned: dict[int, FrameAlignment] = field(default_factory=dict)
    unmatched_video_frames: list[int] = field(default_factory=list)
    unmatched_telemetry_rows: list[int] = field(default_factory=list)

    matched_count: int = 0
    exact_count: int = 0
    drift_count: int = 0
    max_abs_deviation_s: float | None = None
    mean_abs_deviation_s: float | None = None
    first_deviation_s: float | None = None
    last_deviation_s: float | None = None
    clock_skew_ppm: float | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def coverage(self) -> float:
        total = self.video_frame_count or max(len(self.aligned), 1)
        return self.matched_count / total if total else 0.0

    def alignment_for(self, frame_index: int) -> FrameAlignment | None:
        return self.aligned.get(frame_index)

    def as_dict(self) -> dict[str, object]:
        return {
            "video_id": self.video_id,
            "video_frame_count": self.video_frame_count,
            "telemetry_row_count": self.telemetry_row_count,
            "frame_interval_s": round(self.frame_interval_s, 9),
            "tolerance_s": round(self.tolerance_s, 9),
            "matched_count": self.matched_count,
            "exact_count": self.exact_count,
            "drift_count": self.drift_count,
            "coverage": round(self.coverage, 6),
            "unmatched_video_frame_count": len(self.unmatched_video_frames),
            "unmatched_video_frames": self.unmatched_video_frames[:50],
            "unmatched_telemetry_row_count": len(self.unmatched_telemetry_rows),
            "unmatched_telemetry_rows": self.unmatched_telemetry_rows[:50],
            "max_abs_deviation_s": self.max_abs_deviation_s,
            "mean_abs_deviation_s": self.mean_abs_deviation_s,
            "clock_skew_ppm": self.clock_skew_ppm,
            "warnings": self.warnings,
        }


class Synchronizer:
    """Align video frames to telemetry rows by documented frame index."""

    def __init__(
        self,
        metadata: VideoMetadata,
        samples: list[TelemetrySample],
        video_id: str,
        *,
        tolerance_s: float | None = None,
    ) -> None:
        if not metadata.is_constant_frame_rate:
            raise ValueError(
                "Synchronizer requires CFR video: index-derived timestamps would be wrong for VFR media."
            )
        self.metadata = metadata
        self.samples = samples
        self.video_id = video_id
        self.tolerance_s = tolerance_s if tolerance_s is not None else metadata.frame_interval_s / 2.0

    def align(self) -> SyncReport:
        by_index: dict[int, TelemetrySample] = {}
        duplicates: list[int] = []
        for sample in self.samples:
            if sample.sample_index in by_index:
                duplicates.append(sample.sample_index)
            by_index[sample.sample_index] = sample

        report = SyncReport(
            video_id=self.video_id,
            video_frame_count=self.metadata.frame_count,
            telemetry_row_count=len(self.samples),
            frame_interval_s=self.metadata.frame_interval_s,
            tolerance_s=self.tolerance_s,
        )
        if duplicates:
            report.warnings.append(
                f"{len(duplicates)} duplicate telemetry sample indices; last occurrence kept: {sorted(set(duplicates))[:20]}"
            )

        total_frames = self.metadata.frame_count
        if total_frames is None:
            total_frames = max(by_index) + 1 if by_index else 0

        deviations: list[float] = []
        for frame_index in range(total_frames):
            pts = self.metadata.pts_for_index(frame_index)
            sample = by_index.get(frame_index)
            if sample is None:
                report.aligned[frame_index] = FrameAlignment(
                    frame_index=frame_index,
                    pts_s=pts,
                    telemetry_sample_index=None,
                    telemetry_time_s=None,
                    deviation_s=None,
                    status=SyncStatus.UNMATCHED,
                )
                report.unmatched_video_frames.append(frame_index)
                continue

            deviation = sample.video_time_s - pts
            deviations.append(deviation)
            status = SyncStatus.EXACT if abs(deviation) <= self.tolerance_s else SyncStatus.INDEX_DRIFT
            report.aligned[frame_index] = FrameAlignment(
                frame_index=frame_index,
                pts_s=pts,
                telemetry_sample_index=sample.sample_index,
                telemetry_time_s=sample.video_time_s,
                deviation_s=deviation,
                status=status,
            )
            report.matched_count += 1
            if status is SyncStatus.EXACT:
                report.exact_count += 1
            else:
                report.drift_count += 1

        for sample in self.samples:
            if sample.sample_index >= total_frames or sample.sample_index < 0:
                report.unmatched_telemetry_rows.append(sample.sample_index)

        if deviations:
            report.max_abs_deviation_s = round(max(abs(d) for d in deviations), 9)
            report.mean_abs_deviation_s = round(sum(abs(d) for d in deviations) / len(deviations), 9)
            report.first_deviation_s = round(deviations[0], 9)
            report.last_deviation_s = round(deviations[-1], 9)
            if self.metadata.duration_s:
                drift = deviations[-1] - deviations[0]
                report.clock_skew_ppm = round(drift / self.metadata.duration_s * 1e6, 3)

        if report.unmatched_video_frames:
            report.warnings.append(
                f"{len(report.unmatched_video_frames)} video frames have no telemetry row "
                f"(indices {report.unmatched_video_frames[:10]}...); their telemetry is MISSING, not zero."
            )
        if report.drift_count:
            report.warnings.append(
                f"{report.drift_count} frames carry the documented index but diverge from that frame's "
                f"presentation timestamp by more than {self.tolerance_s * 1e3:.2f} ms "
                f"(max {report.max_abs_deviation_s * 1e3:.2f} ms). The index join is retained because the "
                "dataset documents it; per-frame telemetry timestamps should not be trusted below that resolution."
            )
        return report
