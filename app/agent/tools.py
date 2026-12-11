"""Read-only tools over the stored index.

Every tool reads PostgreSQL and returns the rows it found plus explicit
citations. No tool writes, creates alerts, or invents records.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from sqlalchemy.orm import Session

from app.api import serializers as s
from app.database import repository

TOOL_NOTE = "Detector observations are not confirmed security incidents."


class ToolArgumentError(ValueError):
    """Raised when a tool receives an argument it cannot honour."""


@dataclass
class ToolResult:
    tool: str
    arguments: dict[str, Any]
    data: Any
    citations: list[str] = field(default_factory=list)
    note: str | None = None
    empty: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "arguments": self.arguments,
            "data": self.data,
            "citations": self.citations,
            "note": self.note,
            "empty": self.empty,
        }


def _as_int(value: Any, name: str, minimum: int | None = None) -> int:
    try:
        out = int(value)
    except (TypeError, ValueError) as exc:
        raise ToolArgumentError(f"{name} must be an integer") from exc
    if minimum is not None and out < minimum:
        raise ToolArgumentError(f"{name} must be >= {minimum}")
    return out


def _as_float(value: Any, name: str, minimum: float | None = None) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ToolArgumentError(f"{name} must be a number") from exc
    if minimum is not None and out < minimum:
        raise ToolArgumentError(f"{name} must be >= {minimum}")
    return out


def _as_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ToolArgumentError(f"{name} must be a non-empty string")
    return value.strip()


def _default_video(session: Session, video_id: Any) -> str:
    if video_id in (None, ""):
        videos = repository.list_videos(session)
        if not videos:
            raise ToolArgumentError("no video is registered")
        return videos[0].id
    return _as_text(video_id, "video_id")


def search_events(
    session: Session,
    *,
    video_id: Any = None,
    event_type: Any = None,
    severity: Any = None,
    status: Any = None,
    start_s: Any = None,
    end_s: Any = None,
    limit: Any = 50,
) -> ToolResult:
    args = {
        "video_id": video_id,
        "event_type": event_type,
        "severity": severity,
        "status": status,
        "start_s": start_s,
        "end_s": end_s,
        "limit": limit,
    }
    filters = repository.EventFilter(
        video_id=None if video_id in (None, "") else _as_text(video_id, "video_id"),
        event_type=None if event_type in (None, "") else _as_text(event_type, "event_type"),
        severity=None if severity in (None, "") else _as_text(severity, "severity"),
        status=None if status in (None, "") else _as_text(status, "status"),
        start_after_pts=None if start_s is None else _as_float(start_s, "start_s", 0),
        end_before_pts=None if end_s is None else _as_float(end_s, "end_s", 0),
        limit=min(_as_int(limit, "limit", 1), 200),
    )
    events = repository.list_events(session, filters)
    citations = [
        f"video {e.video_id}, event {e.id}, {e.event_type}, t={e.start_pts_s:.2f}s, frame {e.first_frame_index}"
        for e in events
    ]
    return ToolResult("search_events", args, [s.event_dict(e) for e in events], citations, TOOL_NOTE)


def search_tracks(
    session: Session,
    *,
    video_id: Any = None,
    class_name: Any = None,
    min_observations: Any = 1,
    limit: Any = 20,
) -> ToolResult:
    vid = _default_video(session, video_id)
    args = {
        "video_id": vid,
        "class_name": class_name,
        "min_observations": min_observations,
        "limit": limit,
    }
    tracks = repository.list_tracks(
        session,
        vid,
        class_name=None if class_name in (None, "") else _as_text(class_name, "class_name"),
        min_observations=_as_int(min_observations, "min_observations", 1),
        limit=min(_as_int(limit, "limit", 1), 100),
    )
    citations = [
        f"video {t.video_id}, track {t.id}, {t.class_name}, "
        f"{t.first_pts_s:.2f}-{t.last_pts_s:.2f}s, frames {t.first_frame_index}-{t.last_frame_index}"
        for t in tracks
    ]
    return ToolResult(
        "search_tracks",
        args,
        [s.track_dict(t) for t in tracks],
        citations,
        "Track serials are association IDs, not verified identities.",
    )


def get_track_history(session: Session, *, track_id: Any) -> ToolResult:
    tid = _as_int(track_id, "track_id", 1)
    track = repository.get_track(session, tid)
    if track is None:
        raise ToolArgumentError(f"track {tid} not found")
    observations = repository.track_observations(session, tid)
    citations = [
        f"video {track.video_id}, track {tid}, frame {o.frame_index}, t={o.pts_s:.2f}s"
        for o in observations[:20]
    ]
    return ToolResult(
        "get_track_history",
        {"track_id": tid},
        {
            "track": s.track_dict(track),
            "observations": [s.observation_dict(o) for o in observations],
            "observation_count": len(observations),
        },
        citations,
        "Bounding-box history only; no continuous physical trajectory is claimed.",
    )


def get_telemetry_window(
    session: Session, *, video_id: Any = None, start_s: Any, end_s: Any, limit: Any = 100
) -> ToolResult:
    vid = _default_video(session, video_id)
    start = _as_float(start_s, "start_s", 0)
    end = _as_float(end_s, "end_s", 0)
    if end < start:
        raise ToolArgumentError("end_s must be >= start_s")
    samples = repository.telemetry_window(session, vid, start, end, limit=min(_as_int(limit, "limit", 1), 5000))
    citations = [
        f"video {vid}, frame {sample.frame_index}, t={sample.video_time_s:.2f}s"
        for sample in samples[:20]
    ]
    return ToolResult(
        "get_telemetry_window",
        {"video_id": vid, "start_s": start, "end_s": end},
        [s.telemetry_dict(sample) for sample in samples],
        citations,
        "Vehicle values are interpolated 1 Hz target-vehicle GPS from the dataset.",
    )


def get_event_evidence(session: Session, *, event_id: Any) -> ToolResult:
    eid = _as_int(event_id, "event_id", 1)
    event = repository.get_event(session, eid)
    if event is None:
        raise ToolArgumentError(f"event {eid} not found")
    evidence = repository.event_evidence(session, eid)
    alert = repository.alert_for_event(session, eid)
    citations = [
        f"video {event.video_id}, event {eid}, t={event.start_pts_s:.2f}s, frame {event.first_frame_index}",
        *[f"evidence frame {e.frame_index}, t={e.pts_s:.2f}s, {e.image_path}" for e in evidence],
    ]
    return ToolResult(
        "get_event_evidence",
        {"event_id": eid},
        {
            "event": s.event_dict(event),
            "evidence": [s.evidence_dict(e) for e in evidence],
            "alert": s.alert_dict(alert) if alert else None,
        },
        citations,
        TOOL_NOTE,
    )


def get_alert_details(session: Session, *, alert_id: Any) -> ToolResult:
    aid = _as_int(alert_id, "alert_id", 1)
    alert = repository.get_alert(session, aid)
    if alert is None:
        raise ToolArgumentError(f"alert {aid} not found")
    event = repository.get_event(session, alert.event_id)
    evidence = repository.event_evidence(session, alert.event_id) if event else []
    citations = [
        f"alert {aid}, severity {alert.severity}, status {alert.status}",
        *([f"video {event.video_id}, event {event.id}, t={event.start_pts_s:.2f}s"] if event else []),
    ]
    return ToolResult(
        "get_alert_details",
        {"alert_id": aid},
        {
            "alert": s.alert_dict(alert),
            "event": s.event_dict(event) if event else None,
            "evidence": [s.evidence_dict(e) for e in evidence],
        },
        citations,
        TOOL_NOTE,
    )


def search_alerts(
    session: Session,
    *,
    video_id: Any = None,
    status: Any = None,
    severity: Any = None,
    limit: Any = 50,
) -> ToolResult:
    args = {"video_id": video_id, "status": status, "severity": severity, "limit": limit}
    alerts = repository.list_alerts(
        session,
        video_id=None if video_id in (None, "") else _as_text(video_id, "video_id"),
        status=None if status in (None, "") else _as_text(status, "status"),
        severity=None if severity in (None, "") else _as_text(severity, "severity"),
        limit=min(_as_int(limit, "limit", 1), 200),
    )
    citations = [
        f"alert {a.id}, event {a.event_id}, {a.severity}, {a.status}, {a.headline}" for a in alerts
    ]
    return ToolResult(
        "search_alerts", args, [s.alert_dict(a) for a in alerts], citations, TOOL_NOTE
    )


def search_security_rules(session: Session, *, rule_key: Any = None) -> ToolResult:
    rules = repository.list_rules(session)
    if rule_key not in (None, ""):
        key = _as_text(rule_key, "rule_key")
        rules = [rule for rule in rules if rule.rule_key == key]
    zones = repository.list_zones(session)
    citations = [f"rule {rule.rule_key} v{rule.version}" for rule in rules]
    return ToolResult(
        "search_security_rules",
        {"rule_key": rule_key},
        {
            "rules": [s.rule_dict(rule) for rule in rules],
            "zones": [s.zone_dict(zone) for zone in zones],
        },
        citations,
        "Zones are operator-configured assumptions, not dataset ground truth.",
    )


def get_frame(session: Session, *, video_id: Any = None, frame_index: Any) -> ToolResult:
    vid = _default_video(session, video_id)
    index = _as_int(frame_index, "frame_index", 0)
    frame = repository.get_frame(session, vid, index)
    if frame is None:
        raise ToolArgumentError(f"frame {index} is not indexed")
    detections = repository.detections_in_frame(session, vid, index)
    observations = repository.observations_in_frame(session, vid, index)
    telemetry = repository.telemetry_at(session, vid, index)
    return ToolResult(
        "get_frame",
        {"video_id": vid, "frame_index": index},
        {
            "frame": s.frame_dict(frame),
            "detections": [s.detection_dict(d) for d in detections],
            "tracks": [s.observation_dict(o) for o in observations],
            "telemetry": s.telemetry_dict(telemetry) if telemetry else None,
        },
        [f"video {vid}, frame {index}, t={frame.pts_s:.2f}s"],
        TOOL_NOTE,
    )


def summarize_detections(
    session: Session, *, video_id: Any = None, start_s: Any = None, end_s: Any = None
) -> ToolResult:
    vid = _default_video(session, video_id)
    start = None if start_s is None else _as_float(start_s, "start_s", 0)
    end = None if end_s is None else _as_float(end_s, "end_s", 0)
    counts = repository.detection_class_counts(session, vid, start_pts=start, end_pts=end)
    citations = [
        f"video {vid}, {item['class_name']} count {item['detections']}, "
        f"frames {item['first_frame_index']}-{item['last_frame_index']}"
        for item in counts
    ]
    return ToolResult(
        "summarize_detections",
        {"video_id": vid, "start_s": start, "end_s": end},
        counts,
        citations,
        "Counts are per-frame box observations, not unique objects.",
    )


TOOLS: dict[str, Callable[..., ToolResult]] = {
    "search_events": search_events,
    "search_alerts": search_alerts,
    "search_tracks": search_tracks,
    "get_track_history": get_track_history,
    "get_telemetry_window": get_telemetry_window,
    "get_event_evidence": get_event_evidence,
    "get_alert_details": get_alert_details,
    "search_security_rules": search_security_rules,
    "get_frame": get_frame,
    "summarize_detections": summarize_detections,
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_events",
            "description": "Search deterministic security events already stored in the database.",
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {"type": "string"},
                    "event_type": {"type": "string"},
                    "severity": {"type": "string"},
                    "status": {"type": "string"},
                    "start_s": {"type": "number"},
                    "end_s": {"type": "number"},
                    "limit": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_alerts",
            "description": "Search alert rows created by the deterministic rule engine.",
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {"type": "string"},
                    "status": {"type": "string"},
                    "severity": {"type": "string"},
                    "limit": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_tracks",
            "description": "Search tracked objects by class with first/last frame and time.",
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {"type": "string"},
                    "class_name": {"type": "string"},
                    "min_observations": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_track_history",
            "description": "All stored observations for one track id.",
            "parameters": {
                "type": "object",
                "properties": {"track_id": {"type": "integer"}},
                "required": ["track_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_telemetry_window",
            "description": "Real drone and target-vehicle telemetry between two video times.",
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {"type": "string"},
                    "start_s": {"type": "number"},
                    "end_s": {"type": "number"},
                    "limit": {"type": "integer"},
                },
                "required": ["start_s", "end_s"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_event_evidence",
            "description": "Event, its stored evidence frames and its alert.",
            "parameters": {
                "type": "object",
                "properties": {"event_id": {"type": "integer"}},
                "required": ["event_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_alert_details",
            "description": "Alert row, the event it came from, and evidence frames.",
            "parameters": {
                "type": "object",
                "properties": {"alert_id": {"type": "integer"}},
                "required": ["alert_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_security_rules",
            "description": "Configured rules and zones, including thresholds and versions.",
            "parameters": {
                "type": "object",
                "properties": {"rule_key": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_frame",
            "description": "Detections, tracks and telemetry for one frame index.",
            "parameters": {
                "type": "object",
                "properties": {"video_id": {"type": "string"}, "frame_index": {"type": "integer"}},
                "required": ["frame_index"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_detections",
            "description": "Per-class detection counts in a video time window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {"type": "string"},
                    "start_s": {"type": "number"},
                    "end_s": {"type": "number"},
                },
            },
        },
    },
]


def run_tool(session: Session, name: str, arguments: dict[str, Any]) -> ToolResult:
    tool = TOOLS.get(name)
    if tool is None:
        raise ToolArgumentError(f"unknown tool {name!r}")
    return tool(session, **arguments)
