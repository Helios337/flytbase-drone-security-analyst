"""Agent orchestrator.

Default provider is deterministic: a small intent router that calls the same
read-only tools and formats their results. This keeps the demo answerable and
auditable without an API key. An OpenAI-compatible provider can be enabled by
configuration; it receives the same tools and the same grounding rules.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from app.agent.prompts import SYSTEM_PROMPT
from app.agent.tools import (
    TOOL_SCHEMAS,
    ToolArgumentError,
    ToolResult,
    run_tool,
    search_alerts,
    search_events,
    search_security_rules,
    search_tracks,
    summarize_detections,
)
from app.config import Settings
from app.database import repository

logger = logging.getLogger(__name__)

_TIME_UNITS = {
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "m": 60.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
}

_CLASS_WORDS = (
    "pedestrian",
    "people",
    "person",
    "bicycle",
    "car",
    "van",
    "truck",
    "bus",
    "motor",
    "tricycle",
    "awning-tricycle",
)


@dataclass
class Answer:
    answer: str
    citations: list[str] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    provider: str = "deterministic"

    def as_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "citations": self.citations,
            "tools_used": self.tools_used,
            "provider": self.provider,
        }


def parse_time_window(message: str) -> tuple[float, float] | None:
    """Extract an explicit video-time window in seconds, or None.

    Only phrasings with a real time cue are accepted: "between A and B",
    "from A to B", or "at T" which becomes +/- 5 s. A bare number without a
    cue is not treated as time, so "frame 999" stays a frame.
    """
    text = message.lower()
    matches = re.findall(
        r"(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|m)?\b", text
    )
    cue = bool(re.search(r"\b(between|from|at|to)\b", text)) or "t=" in text
    if not matches or not cue:
        return None
    # A number without a unit inherits the unit stated elsewhere, else seconds.
    stated_unit = next((unit for _, unit in matches if unit), None)
    factor = _TIME_UNITS[stated_unit] if stated_unit else 1.0
    values = [
        float(raw) * (_TIME_UNITS[unit] if unit else factor) for raw, unit in matches
    ]
    if not values:
        return None
    if len(values) >= 2:
        return (min(values[0], values[1]), max(values[0], values[1]))
    return (max(0.0, values[0] - 5.0), values[0] + 5.0)


def _count(value: int, noun: str) -> str:
    return f"{value} {noun}" + ("" if value == 1 else "s")


def _fmt(value: float | None, digits: int = 1) -> str:
    return "unavailable" if value is None else f"{value:.{digits}f}"


def _require_single_video(session: Session, message: str) -> tuple[str | None, str | None]:
    videos = repository.list_videos(session)
    if not videos:
        return None, "No video is registered yet. Register one before asking about it."
    if len(videos) == 1:
        return videos[0].id, None
    for video in videos:
        if video.id in message:
            return video.id, None
    ids = ", ".join(v.id for v in videos)
    return None, (
        f"More than one video is registered ({ids}). Say which video id you mean; "
        "I will not guess."
    )


def _answer_events(session: Session, video_id: str | None, window: tuple[float, float] | None) -> Answer:
    start, end = (window if window else (None, None))
    result = search_events(
        session, video_id=video_id, start_s=start, end_s=end, limit=50
    )
    events = result.data
    if not events:
        counts = repository.dashboard_counts(session, video_id)
        return Answer(
            "No stored events match that query. "
            "The index currently holds "
            f"{_count(counts.events, 'event')} and {_count(counts.open_alerts, 'open alert')}.",
            result.citations,
            [result.tool],
        )
    lines = [f"Found {_count(len(events), 'event')} from deterministic rules:"]
    for event in events:
        lines.append(
            f"- event {event['event_id']}: {event['event_type']} ({event['severity']}) "
            f"at t={event['start_pts_s']:.2f}-{event['end_pts_s']:.2f}s, "
            f"frames {event['first_frame_index']}-{event['last_frame_index']}, "
            f"status {event['status']}. Rule {event['rule_key']} v{event['rule_version']}. "
            f"Rule score {event['score']:.3f} ({event['score_definition']}). {event['reason']}"
        )
    lines.append(
        "Events exist only because a configured rule fired on stored detections and telemetry; "
        "zones are operator assumptions."
    )
    return Answer("\n".join(lines), result.citations, [result.tool])


def _answer_alerts(session: Session, video_id: str | None) -> Answer:
    result = search_alerts(session, video_id=video_id, limit=50)
    alerts = result.data
    if not alerts:
        return Answer(
            "No alerts are stored. The rule engine raises alerts only when a configured rule fires.",
            result.citations,
            [result.tool],
        )
    open_count = sum(1 for a in alerts if a["status"] == "open")
    lines = [f"{_count(len(alerts), 'alert')} stored, {open_count} still open:"]
    for alert in alerts:
        lines.append(
            f"- alert {alert['alert_id']} (severity {alert['severity']}, {alert['status']}): "
            f"{alert['headline']}. Linked event {alert['event_id']}, video {alert['video_id']}."
        )
    return Answer("\n".join(lines), result.citations, [result.tool])


def _answer_tracks(
    session: Session, video_id: str | None, class_name: str | None
) -> Answer:
    result = search_tracks(session, video_id=video_id, class_name=class_name, limit=20)
    tracks = result.data
    if not tracks:
        return Answer(
            "No stored tracks match that query.", result.citations, [result.tool]
        )
    lines = [
        f"{_count(len(tracks), 'track')} found"
        + (f" for class {class_name}" if class_name else "")
        + " (longest first):"
    ]
    for track in sorted(tracks, key=lambda t: t["observation_count"], reverse=True):
        lines.append(
            f"- track {track['track_id']} (tracker serial {track['track_serial']}), "
            f"class {track['class_name']}, "
            f"t={track['first_pts_s']:.2f}-{track['last_pts_s']:.2f}s, "
            f"frames {track['first_frame_index']}-{track['last_frame_index']}, "
            f"{track['observation_count']} observations at {track['first_pts_s']:.2f}s start"
        )
    lines.append(
        "Track serials are short-lived ByteTrack association IDs, not verified identities. "
        "No re-identification across gaps or videos is claimed."
    )
    return Answer("\n".join(lines), result.citations, [result.tool])


def _answer_telemetry(
    session: Session, video_id: str | None, window: tuple[float, float] | None
) -> Answer:
    assert video_id
    stats = repository.telemetry_stats(session, video_id)
    if stats is None:
        return Answer("No telemetry rows are indexed for this video.", [], [])
    video = repository.get_video(session, video_id)
    citations = [f"video {video_id}, telemetry rows {stats['samples']}"]

    if window:
        start, end = window
        samples = repository.telemetry_window(session, video_id, start, end, limit=2000)
        if not samples:
            return Answer(
                f"No telemetry samples exist between {start:.1f}s and {end:.1f}s.",
                citations,
                ["telemetry_window"],
            )
        altitudes = [s.drone_altitude_m for s in samples if s.drone_altitude_m is not None]
        speeds = [s.vehicle_speed for s in samples if s.vehicle_speed is not None]
        citations.extend(
            f"frame {samples[0].frame_index} t={samples[0].video_time_s:.2f}s",
        )
        citations.extend(f"frame {samples[-1].frame_index} t={samples[-1].video_time_s:.2f}s")
        text = (
            f"Between {start:.1f}s and {end:.1f}s there are {len(samples)} telemetry samples. "
            f"Drone altitude {_fmt(min(altitudes) if altitudes else None)}-"
            f"{_fmt(max(altitudes) if altitudes else None)} m. "
            f"Target-vehicle speed {_fmt(min(speeds) if speeds else None)}-"
            f"{_fmt(max(speeds) if speeds else None)} m/s. "
            "Vehicle values are interpolated 1 Hz target-vehicle GPS from the dataset, "
            "not positions derived from video."
        )
        return Answer(text, citations, ["get_telemetry_window"])

    provenance = ", ".join(
        f"{k}: {v}" for k, v in stats["vehicle_provenance_counts"].items()
    ) or "none"
    text = (
        f"Video {video_id} has {stats['samples']} telemetry rows covering "
        f"{stats['first_video_time_s']:.2f}-{stats['last_video_time_s']:.2f}s. "
        f"Drone altitude {_fmt(stats['drone_altitude_min_m'])}-"
        f"{_fmt(stats['drone_altitude_max_m'])} m. "
        f"Target-vehicle speed {_fmt(stats['vehicle_speed_min_mps'])}-"
        f"{_fmt(stats['vehicle_speed_max_mps'])} m/s. "
        f"Vehicle provenance counts: {provenance}. "
        "The drone flew a transit route, so fixed image-space zones are not valid for this clip."
    )
    if video is not None:
        citations.append(f"video {video_id}, duration {video.duration_s:.2f}s")
    return Answer(text, citations, ["telemetry_stats"])


def _answer_detections(
    session: Session, video_id: str | None, window: tuple[float, float] | None
) -> Answer:
    start, end = window if window else (None, None)
    result = summarize_detections(session, video_id=video_id, start_s=start, end_s=end)
    counts = result.data
    if not counts:
        return Answer(
            "No detections are stored for that window. Frames that were never processed are "
            "not evidence of an empty frame.",
            result.citations,
            [result.tool],
        )
    when = (
        f"between {start:.1f}s and {end:.1f}s"
        if start is not None and end is not None
        else "across the processed frames"
    )
    lines = [f"Detector observations {when}:"]
    for item in counts:
        lines.append(
            f"- {item['class_name']}: {item['detections']} box observations, "
            f"mean confidence {item['mean_confidence']:.2f}, "
            f"frames {item['first_frame_index']}-{item['last_frame_index']}"
        )
    lines.append(
        "These are per-frame detector observations, not unique vehicles and not confirmed incidents. "
        "Pedestrian-class boxes on this nadir footage are known to include false positives on shadows."
    )
    return Answer("\n".join(lines), result.citations, [result.tool])


def _answer_rules(session: Session) -> Answer:
    result = search_security_rules(session)
    rules = result.data["rules"]
    zones = result.data["zones"]
    lines = [f"{len(rules)} rule(s) and {len(zones)} zone(s) are configured:"]
    for rule in rules:
        state = "enabled" if rule["enabled"] else "disabled"
        lines.append(
            f"- {rule['rule_key']} v{rule['version']} ({rule['rule_type']}, {rule['severity']}, "
            f"{state}): {rule['description']} Params: {json.dumps(rule['params'], sort_keys=True)}"
        )
    for zone in zones:
        lines.append(
            f"- zone {zone['zone_id']} ({zone['space']}), assumption={zone['is_assumption']}: "
            f"{zone['description']}"
        )
    lines.append("Zones are operator assumptions, not dataset ground truth.")
    return Answer("\n".join(lines), result.citations, [result.tool])


def _answer_frame(session: Session, video_id: str, frame_index: int) -> Answer:
    try:
        result = run_tool(session, "get_frame", {"video_id": video_id, "frame_index": frame_index})
    except ToolArgumentError as exc:
        return Answer(f"No stored data for that request: {exc}", [], ["get_frame"])
    data = result.data
    frame = data["frame"]
    detections = data["detections"]
    if frame["inference_status"] == "not_processed":
        return Answer(
            f"Frame {frame_index} was never run through inference, so nothing can be said about "
            "objects in it. That is not the same as an empty frame.",
            result.citations,
            [result.tool],
        )
    lines = [
        f"Frame {frame_index} (t={frame['pts_s']:.2f}s) has inference status "
        f"{frame['inference_status']} with "
        f"{_count(len(detections), 'detector observation')}."
    ]
    for detection in detections[:20]:
        lines.append(
            f"- {detection['class_name']} confidence {detection['confidence']:.2f} "
            f"bbox {detection['bbox']['x1']:.0f},{detection['bbox']['y1']:.0f} to "
            f"{detection['bbox']['x2']:.0f},{detection['bbox']['y2']:.0f}"
        )
    lines.append("Detector observations, not confirmed incidents.")
    return Answer("\n".join(lines), result.citations, [result.tool])


def _answer_summary(session: Session) -> Answer:
    videos = repository.list_videos(session)
    if not videos:
        return Answer(
            "No video is registered. Register the dataset first, then queue a processing job.",
            [],
            [],
        )
    video = videos[0]
    counts = repository.dashboard_counts(session, video.id)
    job = repository.latest_job(session, video.id)
    job_line = (
        f"Latest job {job.id} is {job.status} ({job.progress * 100:.0f}%)."
        if job
        else "No processing job has been queued for this video."
    )
    text = (
        f"Video {video.id} ({video.width}x{video.height}, {video.fps:.3f} fps, "
        f"{video.frame_count} frames, {video.duration_s:.2f}s) is registered along with "
        f"{video.dataset_name}. "
        f"Indexed: {counts.frames_indexed} frames, {counts.frames_analysed} analysed. "
        f"Stored: {_count(counts.detections, 'detection')}, "
        f"{_count(counts.tracks, 'track')}, {_count(counts.events, 'event')}, "
        f"{_count(counts.open_alerts, 'open alert')}. "
        f"{job_line}"
    )
    return Answer(text, [f"video {video.id}"], ["dashboard_counts"])


def answer_deterministic(session: Session, message: str) -> Answer:
    text = message.lower()
    window = parse_time_window(message)

    video_id, problem = _require_single_video(session, message)
    if problem:
        return Answer(problem, [], [])

    alert_match = re.search(r"\balerts?\s*#?(\d+)", text)
    if alert_match:
        try:
            result = run_tool(
                session, "get_alert_details", {"alert_id": int(alert_match.group(1))}
            )
        except ToolArgumentError as exc:
            return Answer(f"That alert lookup failed: {exc}", [], [])
        alert = result.data["alert"]
        event = result.data["event"]
        lines = [
            f"Alert {alert['alert_id']}: {alert['headline']}",
            f"Severity {alert['severity']}, status {alert['status']}, video {alert['video_id']}.",
        ]
        if event:
            lines.append(
                f"From event {event['event_id']} ({event['event_type']}, rule "
                f"{event['rule_key']} v{event['rule_version']}) at "
                f"t={event['start_pts_s']:.2f}-{event['end_pts_s']:.2f}s, "
                f"frames {event['first_frame_index']}-{event['last_frame_index']}."
            )
            lines.append(f"Rule explanation: {event['reason']}")
        evidence = result.data["evidence"]
        if evidence:
            lines.append(
                "Evidence frames: "
                + ", ".join(f"{e['frame_index']} (t={e['pts_s']:.2f}s)" for e in evidence)
                + "."
            )
        else:
            lines.append("No evidence images were stored for this event.")
        return Answer("\n".join(lines), result.citations, [result.tool])

    event_match = re.search(r"\bevents?\s*#?(\d+)", text)
    if event_match:
        try:
            result = run_tool(
                session, "get_event_evidence", {"event_id": int(event_match.group(1))}
            )
        except ToolArgumentError as exc:
            return Answer(f"That event lookup failed: {exc}", [], [])
        event = result.data["event"]
        lines = [
            f"Event {event['event_id']}: {event['event_type']} ({event['severity']}), "
            f"t={event['start_pts_s']:.2f}-{event['end_pts_s']:.2f}s, "
            f"frames {event['first_frame_index']}-{event['last_frame_index']}, "
            f"status {event['status']}.",
            f"Rule {event['rule_key']} v{event['rule_version']}. {event['reason']}",
        ]
        if result.data["alert"]:
            lines.append(
                f"Alert {result.data['alert']['alert_id']} is {result.data['alert']['status']}."
            )
        evidence = result.data["evidence"]
        lines.append(
            "Evidence frames: "
            + (", ".join(str(e["frame_index"]) for e in evidence) if evidence else "none stored")
            + "."
        )
        return Answer("\n".join(lines), result.citations, [result.tool])

    track_match = re.search(r"\btracks?\s*#?(\d+)", text)
    if track_match:
        try:
            result = run_tool(
                session, "get_track_history", {"track_id": int(track_match.group(1))}
            )
        except ToolArgumentError as exc:
            return Answer(f"That track lookup failed: {exc}", [], [])
        track = result.data["track"]
        lines = [
            f"Track {track['track_id']} is class {track['class_name']} with "
            f"{result.data['observation_count']} stored observations, "
            f"t={track['first_pts_s']:.2f}-{track['last_pts_s']:.2f}s, "
            f"frames {track['first_frame_index']}-{track['last_frame_index']}.",
            "This is a ByteTrack association ID, not a verified identity. "
            "Bounding-box history only; no continuous physical trajectory is claimed.",
        ]
        return Answer("\n".join(lines), result.citations, [result.tool])

    frame_match = re.search(r"\bframes?\s*#?(\d+)", text)
    if frame_match:
        return _answer_frame(session, video_id, int(frame_match.group(1)))

    if "rule" in text or "zone" in text or "policy" in text or "threshold" in text:
        return _answer_rules(session)

    if "alert" in text:
        return _answer_alerts(session, video_id)

    if any(word in text for word in ("telemetry", "altitude", "gps", "speed", "drone height")):
        return _answer_telemetry(session, video_id, window)

    class_name = next((word for word in _CLASS_WORDS if word in text), None)
    if "track" in text or ("vehicle" in text and class_name):
        return _answer_tracks(session, video_id, class_name)

    # Explicit event wording wins over "detected", which would otherwise route a
    # question about security events to the detector-observation counter.
    if "event" in text or "happened" in text or "incident" in text:
        return _answer_events(session, video_id, window)

    if any(word in text for word in ("object", "detect", "seen", "vehicle", "car", "people")):
        return _answer_detections(session, video_id, window)

    if window:
        return _answer_events(session, video_id, window)

    return _answer_summary(session)


def _answer_openai(session: Session, settings: Settings, message: str) -> Answer:
    from openai import OpenAI

    client = OpenAI(
        api_key=settings.agent_api_key, base_url=settings.agent_base_url or None
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": message},
    ]
    citations: list[str] = []
    tools_used: list[str] = []
    for _ in range(settings.agent_max_tool_rounds):
        response = client.chat.completions.create(
            model=settings.agent_model,
            messages=messages,
            tools=TOOL_SCHEMAS,
            temperature=settings.agent_temperature,
        )
        choice = response.choices[0].message
        if not choice.tool_calls:
            text = choice.content or "The model returned no answer."
            if citations:
                text += "\n\nCitations:\n" + "\n".join(f"- {c}" for c in citations)
            return Answer(text, citations, tools_used, provider="openai")
        messages.append(
            {
                "role": "assistant",
                "content": choice.content,
                "tool_calls": [call.model_dump() for call in choice.tool_calls],
            }
        )
        for call in choice.tool_calls:
            try:
                arguments = json.loads(call.function.arguments or "{}")
                result: ToolResult = run_tool(session, call.function.name, arguments)
                tools_used.append(call.function.name)
                citations.extend(result.citations)
                payload: Any = result.as_dict()
            except (ToolArgumentError, json.JSONDecodeError) as exc:
                payload = {"error": str(exc)}
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(payload, default=str)[:20000],
                }
            )
    return Answer(
        "The assistant hit its tool-call limit without a final answer. Stored records were not "
        "fully consulted, so no conclusion is offered.",
        citations,
        tools_used,
        provider="openai",
    )


def answer_question(session: Session, settings: Settings, message: str) -> Answer:
    if not message.strip():
        raise ValueError("message must not be empty")
    if settings.agent_provider == "openai" and settings.agent_api_key:
        try:
            return _answer_openai(session, settings, message)
        except Exception:  # noqa: BLE001 - never lose the deterministic path to an LLM outage
            logger.exception("OpenAI provider failed; falling back to deterministic answers")
            answer = answer_deterministic(session, message)
            answer.answer += (
                "\n\n(The configured language model was unavailable, so this answer comes from "
                "the deterministic retrieval path.)"
            )
            return answer
    if settings.agent_provider == "openai":
        logger.warning("agent_provider=openai but no agent_api_key; using deterministic answers")
    return answer_deterministic(session, message)
