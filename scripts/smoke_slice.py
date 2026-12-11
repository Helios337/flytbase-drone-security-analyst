"""Real-data vertical slice: decode, align telemetry, detect, track, render.

Writes overlay images to artifacts/overlays/ and prints measured numbers. This is a
smoke check that the perception stack works on the actual DJI_1002 footage before
any of it is wired to the database or API.

Usage:
    python scripts/smoke_slice.py --start-frame 3000 --frames 600 --fps 5
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
from pathlib import Path

import cv2

from app.config import get_settings
from app.ingestion.replay_controller import plan_replay
from app.ingestion.synchronizer import Synchronizer
from app.ingestion.telemetry_reader import read_synchronized_telemetry
from app.ingestion.video_reader import VideoReader, probe_video
from app.perception.detector import build_detector
from app.perception.tracker import ByteTrackTracker, TrackerConfig

logger = logging.getLogger("smoke")

CLASS_COLORS = {
    "person": (60, 60, 255),
    "pedestrian": (60, 60, 255),
    "people": (60, 60, 255),
    "car": (80, 200, 80),
    "van": (80, 200, 80),
    "truck": (255, 170, 40),
    "bus": (255, 120, 200),
    "motor": (200, 200, 60),
    "bicycle": (200, 200, 60),
}
DEFAULT_COLOR = (220, 220, 220)


def draw_frame(image, detections, tracked, out_path, frame_index, pts_s):
    canvas = image.copy()
    by_serial = {t.track_serial: t for t in tracked}
    for det in detections:
        x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
        color = CLASS_COLORS.get(det.class_name, DEFAULT_COLOR)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        cv2.putText(canvas, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    for serial, obj in by_serial.items():
        cx, cy = obj.centroid
        cv2.putText(
            canvas, f"#{serial}", (int(cx) - 12, int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA
        )
    header = f"frame {frame_index}  t={pts_s:.2f}s  det={len(detections)}  tracks={len(tracked)}"
    cv2.putText(canvas, header, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-frame", type=int, default=3000)
    parser.add_argument("--frames", type=int, default=600, help="Source frames to consider.")
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--render-every", type=int, default=10, help="Save every Nth processed frame.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()

    metadata = probe_video(settings.video_path, compute_checksum=False)
    samples, audit = read_synchronized_telemetry(settings.sync_telemetry_path, compute_checksum=False)
    sync = Synchronizer(metadata, samples, "vid_smoke").align()
    print(json.dumps({"sync": sync.as_dict()}, indent=2)[:1200])

    horizon = min(args.start_frame + args.frames, metadata.frame_count or 0)
    plan = plan_replay(metadata.fps, args.fps, horizon, start_frame=args.start_frame)
    print("replay:", plan.describe())

    detector = build_detector(settings)
    detector.load()
    tracker = ByteTrackTracker(TrackerConfig(
        track_high_thresh=settings.track_high_thresh,
        track_low_thresh=settings.track_low_thresh,
        new_track_thresh=settings.new_track_thresh,
        track_buffer=settings.track_buffer,
        match_thresh=settings.match_thresh,
        fuse_score=settings.fuse_score,
        inference_fps=plan.effective_fps,
    ))
    tracker.reset()

    out_dir = Path(settings.artifacts_root) / "overlays"
    out_dir.mkdir(parents=True, exist_ok=True)

    class_counts: collections.Counter[str] = collections.Counter()
    serials: set[int] = set()
    processed = 0
    total_ms = 0.0

    reader = VideoReader(metadata, "vid_smoke")
    reader.open()
    try:
        for pos, frame_index in enumerate(plan.sampled_indices):
            image = reader.read_frame(frame_index)
            if image is None:
                logger.warning("frame %d failed to decode", frame_index)
                continue
            frame = detector.detect(image, frame_index, metadata.pts_for_index(frame_index))
            tracked = tracker.update(frame)
            processed += 1
            total_ms += frame.inference_ms
            class_counts.update(d.class_name for d in frame.detections)
            serials.update(t.track_serial for t in tracked)
            if pos % args.render_every == 0:
                draw_frame(
                    image,
                    frame.detections,
                    tracked,
                    out_dir / f"frame_{frame_index:06d}.jpg",
                    frame_index,
                    frame.pts_s,
                )
    finally:
        reader.close()

    summary = {
        "processed_frames": processed,
        "sampled_frames": plan.sampled_count,
        "mean_inference_ms": round(total_ms / processed, 1) if processed else None,
        "detections_by_class": dict(class_counts),
        "distinct_track_serials": len(serials),
        "overlay_dir": str(out_dir),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
