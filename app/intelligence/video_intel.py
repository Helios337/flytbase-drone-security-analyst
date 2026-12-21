"""Vision-language captions, rolling context and a whole-video summary.

The detector index says *how many* boxes of each class a frame holds. It cannot
say "a white box truck is reversing into the loading bay of a warehouse". This
module adds that layer:

1. Keyframes are chosen every `caption_interval_s` seconds from frames the
   detector already analysed, plus every rule-engine evidence frame.
2. Each keyframe goes to a vision-language model together with its context:
   drone altitude and position from telemetry, and the detector's class counts
   for that exact frame. Grounding the VLM in the detector counts keeps it from
   inventing objects and lets it add what a box cannot (colour, type, scene,
   activity).
3. Captions are folded into rolling segment summaries. Each segment prompt
   carries the previous segment's summary, so the agent keeps context across the
   whole video without ever holding every caption in one prompt. This is the
   same pattern that scales to a 24-hour feed: memory is a chain of compact
   summaries, and raw rows stay queryable in PostgreSQL.
4. A final pass turns the segment chain and the rule-engine events into a
   one-sentence summary, key observations and recommendations.

Everything is stored with the model name. Captions describe; alerts still come
only from the rule engine.
"""

from __future__ import annotations

import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
from sqlalchemy import String, cast, delete, func, select, text
from sqlalchemy.orm import Session

from app.config import Settings
from app.database import repository
from app.database.models import (
    Detection,
    Event,
    EventEvidence,
    Frame,
    FrameCaption,
    TelemetrySample,
    VideoAsset,
    VideoInsight,
)
from app.ingestion.video_reader import VideoReader, probe_video
from app.llm.client import LLMClient, LLMError

logger = logging.getLogger(__name__)

RISK_LEVELS = ("none", "low", "medium", "high")

CAPTION_SYSTEM = """You are the perception module of a drone security analyst.
You receive one frame from a docked security drone's camera, plus telemetry and the
object detector's counts for the same frame. Describe what is visible, factually.

Rules:
- Describe only what you can see. If something is too small to identify, say so.
- The detector counts are a strong hint of what is present. Do not contradict them
  without reason, and do not invent people or vehicles that you cannot see.
- Vehicles: give colour and body type (sedan, SUV, pickup, van, box truck, bus) when
  visible. Never guess a make, model or plate you cannot read.
- Note security-relevant context: gates, fences, parking areas, loading areas,
  people near buildings, vehicles stopped in unusual places, open doors, smoke, fire.
- Return a single JSON object, nothing else."""

CAPTION_SCHEMA = """Return JSON with exactly these keys:
{
  "caption": "one or two sentences, specific and concrete",
  "scene": "short scene label, e.g. 'residential street', 'parking lot', 'intersection'",
  "objects": [{"type": "car|suv|pickup|van|truck|bus|motorcycle|bicycle|person|other",
               "color": "colour or null", "count": 1,
               "description": "short", "position": "e.g. top-left, centre, along the road"}],
  "activity": "what is happening, e.g. 'traffic flowing northbound', 'vehicle parked'",
  "tags": ["lowercase keywords useful for search"],
  "risk_level": "none|low|medium|high",
  "risk_reason": "why, or empty string"
}"""

SEGMENT_SYSTEM = """You are the memory of a drone security analyst agent. You maintain a
running situational summary of one drone video. You get the summary so far, the
frame captions for the next time segment, and any rule-engine security events in
that segment. Update the picture: what changed, what persisted, anything to watch.
Be concrete, cite times in seconds like t=104s. Do not invent details. Return JSON."""

SEGMENT_SCHEMA = """Return JSON:
{
  "summary": "2-4 sentences covering this segment, aware of what came before",
  "notable": ["short bullet with t=..s", "..."],
  "running_context": "one paragraph: the whole video so far, compact, to hand to the next segment"
}"""

VIDEO_SYSTEM = """You are a drone security analyst writing the final brief for a property
owner. You get the chain of segment summaries for one drone video, the rule-engine
security events with their evidence, and detector statistics. Write a short, useful
brief. Be specific, cite times (t=..s) and event ids. Never invent facts that are not
in the input. Recommendations must be actionable for a security team. Return JSON."""

VIDEO_SCHEMA = """Return JSON:
{
  "one_sentence": "a single-sentence summary of the whole video",
  "overview": "3-5 sentences",
  "key_observations": ["...", "..."],
  "security_assessment": "overall risk and why, 1-2 sentences",
  "recommendations": ["actionable recommendation", "..."],
  "objects_seen": ["vehicle and object types with colours where known"]
}"""


@dataclass(frozen=True)
class Keyframe:
    frame_index: int
    pts_s: float
    reason: str  # interval | evidence


def resolve_video_path(video: VideoAsset, settings: Settings) -> Path:
    """The stored path, or the configured dataset path when the DB was seeded elsewhere."""
    source = Path(video.source_path)
    return source if source.is_file() else settings.video_path


def select_keyframes(session: Session, video_id: str, interval_s: float) -> list[Keyframe]:
    """Analysed frames nearest each interval mark, plus every evidence frame."""
    analysed = session.execute(
        select(Frame.frame_index, Frame.pts_s)
        .where(
            Frame.video_id == video_id,
            Frame.inference_status.in_(["processed", "no_objects_detected"]),
        )
        .order_by(Frame.pts_s)
    ).all()
    chosen: dict[int, Keyframe] = {}
    if analysed:
        mark = analysed[0][1]
        last_pts = analysed[-1][1]
        position = 0
        while mark <= last_pts + 1e-6:
            while position + 1 < len(analysed) and abs(analysed[position + 1][1] - mark) <= abs(
                analysed[position][1] - mark
            ):
                position += 1
            index, pts = analysed[position]
            chosen.setdefault(int(index), Keyframe(int(index), float(pts), "interval"))
            mark += interval_s

    evidence = session.execute(
        select(EventEvidence.frame_index, EventEvidence.pts_s)
        .join(Event, Event.id == EventEvidence.event_id)
        .where(Event.video_id == video_id)
    ).all()
    for index, pts in evidence:
        chosen[int(index)] = Keyframe(int(index), float(pts), "evidence")
    return sorted(chosen.values(), key=lambda k: k.frame_index)


def _frame_context(session: Session, video_id: str, frame_index: int) -> dict[str, Any]:
    counts = Counter(
        name
        for (name,) in session.execute(
            select(Detection.class_name).where(
                Detection.video_id == video_id, Detection.frame_index == frame_index
            )
        )
    )
    telemetry = session.scalar(
        select(TelemetrySample).where(
            TelemetrySample.video_id == video_id, TelemetrySample.frame_index == frame_index
        )
    )
    context: dict[str, Any] = {"detector_counts": dict(counts)}
    if telemetry is not None:
        context["telemetry"] = {
            "drone_altitude_m": telemetry.drone_altitude_m,
            "drone_lat": telemetry.drone_lat,
            "drone_lon": telemetry.drone_lon,
        }
    return context


def _encode(image: Any, max_width: int = 1280) -> bytes:
    height, width = image.shape[:2]
    if width > max_width:
        scale = max_width / width
        image = cv2.resize(image, (max_width, int(height * scale)), interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buffer.tobytes()


def _normalise_caption(raw: dict[str, Any]) -> dict[str, Any]:
    risk = str(raw.get("risk_level", "none")).lower().strip()
    objects = raw.get("objects") or []
    if not isinstance(objects, list):
        objects = []
    tags = raw.get("tags") or []
    if not isinstance(tags, list):
        tags = []
    return {
        "caption": str(raw.get("caption", "")).strip(),
        "scene": str(raw.get("scene", "")).strip()[:64],
        "objects": [o for o in objects if isinstance(o, dict)][:30],
        "activity": str(raw.get("activity", "")).strip(),
        "tags": [str(t).lower() for t in tags][:20],
        "risk_level": risk if risk in RISK_LEVELS else "none",
        "risk_reason": str(raw.get("risk_reason", "") or "").strip(),
    }


def caption_frame(llm: LLMClient, jpeg: bytes, pts_s: float, context: dict[str, Any]) -> dict[str, Any]:
    counts = context.get("detector_counts") or {}
    count_text = ", ".join(f"{n} {c}" for c, n in sorted(counts.items(), key=lambda x: -x[1])) or "none"
    telemetry = context.get("telemetry") or {}
    altitude = telemetry.get("drone_altitude_m")
    prompt = (
        f"Video time t={pts_s:.1f}s. Drone altitude "
        f"{f'{altitude:.0f} m' if altitude is not None else 'unknown'}, nadir-looking camera. "
        f"Object detector counts in this frame: {count_text}.\n\n{CAPTION_SCHEMA}"
    )
    return _normalise_caption(llm.describe_image(CAPTION_SYSTEM, prompt, jpeg))


def caption_video(
    session: Session,
    settings: Settings,
    llm: LLMClient,
    video_id: str,
    *,
    limit: int | None = None,
) -> int:
    """Caption every keyframe that has no caption yet. Returns the number written."""
    video = repository.get_video(session, video_id)
    if video is None:
        raise ValueError(f"unknown video {video_id}")
    keyframes = select_keyframes(session, video_id, settings.caption_interval_s)
    done = set(
        session.scalars(select(FrameCaption.frame_index).where(FrameCaption.video_id == video_id))
    )
    todo = [k for k in keyframes if k.frame_index not in done]
    if limit is not None:
        todo = todo[:limit]
    if not todo:
        return 0

    path = resolve_video_path(video, settings)
    reader = VideoReader(probe_video(path, compute_checksum=False), video_id)
    reader.open()
    jobs: list[tuple[Keyframe, bytes, dict[str, Any]]] = []
    try:
        for keyframe in todo:
            image = reader.read_frame(keyframe.frame_index)
            if image is None:
                logger.warning("Frame %d could not be decoded; skipped", keyframe.frame_index)
                continue
            jobs.append(
                (keyframe, _encode(image), _frame_context(session, video_id, keyframe.frame_index))
            )
    finally:
        reader.close()

    written = 0
    with ThreadPoolExecutor(max_workers=max(1, settings.caption_workers)) as pool:
        futures = {
            pool.submit(caption_frame, llm, jpeg, keyframe.pts_s, context): (keyframe, context)
            for keyframe, jpeg, context in jobs
        }
        for future in as_completed(futures):
            keyframe, context = futures[future]
            try:
                result = future.result()
            except (LLMError, ValueError) as exc:
                logger.warning("Caption failed for frame %d: %s", keyframe.frame_index, exc)
                continue
            session.add(
                FrameCaption(
                    video_id=video_id,
                    frame_index=keyframe.frame_index,
                    pts_s=keyframe.pts_s,
                    detector_counts=context.get("detector_counts", {}),
                    model=llm.vision_model,
                    **result,
                )
            )
            written += 1
            if written % 10 == 0:
                session.flush()
                logger.info("Captioned %d of %d keyframes", written, len(jobs))
    session.flush()
    return written


def _events_payload(session: Session, video_id: str, start: float, end: float) -> list[dict[str, Any]]:
    events = session.scalars(
        select(Event)
        .where(Event.video_id == video_id, Event.start_pts_s <= end, Event.end_pts_s >= start)
        .order_by(Event.start_pts_s)
    )
    return [
        {
            "event_id": e.id,
            "type": e.event_type,
            "severity": e.severity,
            "t_start": round(e.start_pts_s, 1),
            "t_end": round(e.end_pts_s, 1),
            "reason": e.reason,
        }
        for e in events
    ]


def summarise_video(session: Session, settings: Settings, llm: LLMClient, video_id: str) -> int:
    """Rebuild the rolling segment chain and the whole-video brief from stored captions."""
    captions = list(
        session.scalars(
            select(FrameCaption).where(FrameCaption.video_id == video_id).order_by(FrameCaption.pts_s)
        )
    )
    if not captions:
        return 0
    video = repository.get_video(session, video_id)
    duration = float(video.duration_s or captions[-1].pts_s) if video else captions[-1].pts_s
    session.execute(delete(VideoInsight).where(VideoInsight.video_id == video_id))

    segment = settings.summary_segment_s
    running_context = "Nothing observed yet; this is the start of the video."
    chain: list[dict[str, Any]] = []
    start = 0.0
    while start < duration:
        end = min(duration, start + segment)
        in_window = [c for c in captions if start <= c.pts_s < end]
        if in_window:
            lines = "\n".join(
                f"t={c.pts_s:.0f}s frame {c.frame_index} [{c.risk_level}]: {c.caption} "
                f"Activity: {c.activity}"
                for c in in_window
            )
            events = _events_payload(session, video_id, start, end)
            prompt = (
                f"Summary so far:\n{running_context}\n\n"
                f"Segment t={start:.0f}s to t={end:.0f}s.\nFrame captions:\n{lines}\n\n"
                f"Rule-engine events in this segment: {events or 'none'}\n\n{SEGMENT_SCHEMA}"
            )
            result = llm.complete_json(SEGMENT_SYSTEM, prompt)
            running_context = str(result.get("running_context") or running_context)
            notable = result.get("notable") or []
            record = {
                "summary": str(result.get("summary", "")).strip(),
                "notable": [str(n) for n in notable] if isinstance(notable, list) else [],
                "running_context": running_context,
                "frames": [c.frame_index for c in in_window],
                "event_ids": [e["event_id"] for e in events],
            }
            chain.append({"start_s": start, "end_s": end, **record})
            session.add(
                VideoInsight(
                    video_id=video_id,
                    scope="segment",
                    start_s=start,
                    end_s=end,
                    summary=record["summary"],
                    data=record,
                    model=llm.model,
                )
            )
        start = end

    stats = repository.detection_class_counts(session, video_id)
    events = _events_payload(session, video_id, 0.0, duration)
    chain_text = "\n".join(
        f"[t={c['start_s']:.0f}-{c['end_s']:.0f}s] {c['summary']}" for c in chain
    )
    prompt = (
        f"Video {video_id}, duration {duration:.0f}s, recorded by a drone at roughly 120-160 m.\n\n"
        f"Segment summaries:\n{chain_text}\n\nRule-engine events: {events}\n\n"
        f"Detector observation counts by class (box observations, not unique objects): "
        f"{[(s['class_name'], s['detections']) for s in stats]}\n\n{VIDEO_SCHEMA}"
    )
    brief = llm.complete_json(VIDEO_SYSTEM, prompt)
    session.add(
        VideoInsight(
            video_id=video_id,
            scope="video",
            start_s=0.0,
            end_s=duration,
            summary=str(brief.get("one_sentence", "")).strip(),
            data=brief,
            model=llm.model,
        )
    )
    session.flush()
    return len(chain) + 1


def enrich_video(
    session: Session, settings: Settings, llm: LLMClient, video_id: str, *, force_summary: bool = False
) -> dict[str, int]:
    written = caption_video(session, settings, llm, video_id)
    session.commit()
    has_brief = session.scalar(
        select(func.count(VideoInsight.id)).where(
            VideoInsight.video_id == video_id, VideoInsight.scope == "video"
        )
    )
    insights = 0
    if written or force_summary or not has_brief:
        insights = summarise_video(session, settings, llm, video_id)
        session.commit()
    return {"captions_written": written, "insights_written": insights}


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------
def search_captions(
    session: Session,
    video_id: str,
    *,
    query: str | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    risk_at_least: str | None = None,
    limit: int = 50,
) -> list[FrameCaption]:
    statement = select(FrameCaption).where(FrameCaption.video_id == video_id)
    if start_s is not None:
        statement = statement.where(FrameCaption.pts_s >= start_s)
    if end_s is not None:
        statement = statement.where(FrameCaption.pts_s <= end_s)
    if risk_at_least and risk_at_least in RISK_LEVELS:
        allowed = RISK_LEVELS[RISK_LEVELS.index(risk_at_least) :]
        statement = statement.where(FrameCaption.risk_level.in_(allowed))
    if query and query.strip():
        document = func.to_tsvector(
            text("'english'"),
            func.coalesce(FrameCaption.caption, "") + " " + func.coalesce(FrameCaption.activity, ""),
        )
        ts_query = func.websearch_to_tsquery(text("'english'"), query)
        # Rank full-text matches first; fall back to a substring match on tags so
        # single keywords like "pickup" still hit when stemming differs.
        statement = statement.where(
            document.op("@@")(ts_query)
            | cast(FrameCaption.tags, String).ilike(f"%{query.strip()}%")
        ).order_by(func.ts_rank(document, ts_query).desc(), FrameCaption.pts_s)
    else:
        statement = statement.order_by(FrameCaption.pts_s)
    return list(session.scalars(statement.limit(limit)))


def video_brief(session: Session, video_id: str) -> dict[str, Any] | None:
    brief = session.scalar(
        select(VideoInsight).where(VideoInsight.video_id == video_id, VideoInsight.scope == "video")
    )
    if brief is None:
        return None
    segments = session.scalars(
        select(VideoInsight)
        .where(VideoInsight.video_id == video_id, VideoInsight.scope == "segment")
        .order_by(VideoInsight.start_s)
    )
    return {
        "video_id": video_id,
        "one_sentence": brief.summary,
        "brief": brief.data,
        "model": brief.model,
        "created_at": brief.created_at.isoformat() if brief.created_at else None,
        "segments": [
            {
                "start_s": s.start_s,
                "end_s": s.end_s,
                "summary": s.summary,
                "notable": (s.data or {}).get("notable", []),
                "frames": (s.data or {}).get("frames", []),
                "event_ids": (s.data or {}).get("event_ids", []),
            }
            for s in segments
        ],
    }


def caption_dict(caption: FrameCaption) -> dict[str, Any]:
    return {
        "caption_id": caption.id,
        "video_id": caption.video_id,
        "frame_index": caption.frame_index,
        "pts_s": round(caption.pts_s, 3),
        "caption": caption.caption,
        "scene": caption.scene,
        "activity": caption.activity,
        "objects": caption.objects,
        "tags": caption.tags,
        "risk_level": caption.risk_level,
        "risk_reason": caption.risk_reason,
        "detector_counts": caption.detector_counts,
        "model": caption.model,
    }
