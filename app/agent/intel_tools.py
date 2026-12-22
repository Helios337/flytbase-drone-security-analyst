"""Agent tools over VLM captions, rolling summaries and patrol scenarios.

They follow the same contract as `app.agent.tools`: read-only, typed
arguments, explicit citations. Importing this module registers them.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from app.agent.tools import TOOL_SCHEMAS, TOOLS, ToolArgumentError, ToolResult, _default_video
from app.database.models import ScenarioRun
from app.intelligence import video_intel
from app.response import actions as response
from app.scenario import store


def _opt_float(value: Any, name: str) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ToolArgumentError(f"{name} must be a number") from exc


def _opt_time(run_id: str, session: Session, value: Any, name: str) -> datetime | None:
    """Accept ISO timestamps or HH:MM on the run's patrol date."""
    if value is None or value == "":
        return None
    text = str(value).strip()
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        pass
    try:
        hour, minute = (int(p) for p in text.split(":")[:2])
    except ValueError as exc:
        raise ToolArgumentError(f"{name} must be HH:MM or an ISO timestamp") from exc
    stats = store.run_stats(session, run_id)
    base = datetime.fromisoformat(stats["start"]) if stats["start"] else datetime.now()
    return base.replace(hour=hour, minute=minute, second=0, microsecond=0)


def _run(session: Session, run_id: Any) -> str:
    runs = store.list_runs(session)
    if run_id:
        if not any(r.id == run_id for r in runs):
            raise ToolArgumentError(f"unknown scenario run {run_id!r}; known: {[r.id for r in runs]}")
        return str(run_id)
    if any(r.id == store.DEMO_RUN_ID for r in runs):
        return store.DEMO_RUN_ID
    if not runs:
        raise ToolArgumentError("no scenario run exists")
    return runs[0].id


# ---------------------------------------------------------------------------
# Real video
# ---------------------------------------------------------------------------
def search_frame_captions(
    session: Session,
    *,
    video_id: Any = None,
    query: Any = None,
    start_s: Any = None,
    end_s: Any = None,
    min_risk: Any = None,
    limit: Any = 20,
) -> ToolResult:
    vid = _default_video(session, video_id)
    rows = video_intel.search_captions(
        session,
        vid,
        query=str(query) if query else None,
        start_s=_opt_float(start_s, "start_s"),
        end_s=_opt_float(end_s, "end_s"),
        risk_at_least=str(min_risk) if min_risk else None,
        limit=max(1, min(int(limit or 20), 60)),
    )
    data = [video_intel.caption_dict(r) for r in rows]
    return ToolResult(
        "search_frame_captions",
        {"video_id": vid, "query": query, "start_s": start_s, "end_s": end_s, "min_risk": min_risk},
        data,
        [f"video {vid}, frame {r.frame_index}, t={r.pts_s:.1f}s (caption by {r.model})" for r in rows],
        "Captions are vision-model descriptions of keyframes, grounded in detector counts.",
        empty=not data,
    )


def get_video_summary(session: Session, *, video_id: Any = None) -> ToolResult:
    vid = _default_video(session, video_id)
    brief = video_intel.video_brief(session, vid)
    return ToolResult(
        "get_video_summary",
        {"video_id": vid},
        brief or {"available": False},
        [f"video {vid}, summary by {brief['model']}"] if brief else [],
        "Rolling segment summaries plus the whole-video brief.",
        empty=brief is None,
    )


# ---------------------------------------------------------------------------
# Patrol scenarios
# ---------------------------------------------------------------------------
def list_patrol_runs(session: Session) -> ToolResult:
    runs = store.list_runs(session)
    data = [{**store.run_dict(r), "stats": store.run_stats(session, r.id)} for r in runs]
    return ToolResult("list_patrol_runs", {}, data, [f"run {r.id}" for r in runs])


def search_patrol_frames(
    session: Session,
    *,
    run_id: Any = None,
    query: Any = None,
    object_type: Any = None,
    color: Any = None,
    location: Any = None,
    start: Any = None,
    end: Any = None,
    only_with_alerts: Any = False,
    limit: Any = 50,
) -> ToolResult:
    run = _run(session, run_id)
    rows = store.query_frames(
        session,
        run,
        q=str(query) if query else None,
        object_type=str(object_type) if object_type else None,
        color=str(color) if color else None,
        location=str(location) if location else None,
        start=_opt_time(run, session, start, "start"),
        end=_opt_time(run, session, end, "end"),
        with_alerts=bool(only_with_alerts),
        limit=max(1, min(int(limit or 50), 200)),
    )
    # Internal row ids would be cited as if they were frame numbers; give the model frame_no only.
    data = [{k: v for k, v in store.frame_dict(r).items() if k != "frame_id"} for r in rows]
    return ToolResult(
        "search_patrol_frames",
        {"run_id": run, "query": query, "object_type": object_type, "color": color,
         "location": location, "start": start, "end": end},
        data,
        [f"run {run}, frame {r.frame_no} at {r.ts:%H:%M} ({r.location})" for r in rows],
        empty=not data,
    )


def search_patrol_alerts(
    session: Session,
    *,
    run_id: Any = None,
    min_severity: Any = None,
    category: Any = None,
    start: Any = None,
    end: Any = None,
) -> ToolResult:
    run = _run(session, run_id)
    rows = store.list_alerts(
        session,
        run,
        severity=str(min_severity) if min_severity else None,
        category=str(category) if category else None,
        start=_opt_time(run, session, start, "start"),
        end=_opt_time(run, session, end, "end"),
    )
    data = [
        {k: v for k, v in store.alert_dict(a, include_actions=False).items() if k not in ("frame_id", "alert_id")}
        for a in rows
    ]
    return ToolResult(
        "search_patrol_alerts",
        {"run_id": run, "min_severity": min_severity, "category": category},
        data,
        [f"run {run}, alert {a.id} at {a.ts:%H:%M} [{a.severity}] {a.rule_key}" for a in rows],
        "Alerts come from deterministic rules; each carries its reason and recommendation.",
        empty=not data,
    )


def get_patrol_entities(session: Session, *, run_id: Any = None, category: Any = None) -> ToolResult:
    run = _run(session, run_id)
    rows = store.entities(session, run)
    if category:
        rows = [r for r in rows if r["category"] == str(category)]
    return ToolResult(
        "get_patrol_entities",
        {"run_id": run, "category": category},
        rows,
        [f"run {run}, entity {r['entity_key']}" for r in rows],
        "Entities are matched by description (colour, make, model, attire), not by plate or face.",
        empty=not rows,
    )


def get_patrol_summary(session: Session, *, run_id: Any = None) -> ToolResult:
    run = _run(session, run_id)
    stats = store.run_stats(session, run)
    record = session.get(ScenarioRun, run)
    summary = (record.summary_data if record is not None and record.summary_data else None) or (
        store.deterministic_summary(session, run)
    )
    return ToolResult(
        "get_patrol_summary", {"run_id": run}, {"stats": stats, "summary": summary}, [f"run {run}"]
    )


def get_patrol_actions(session: Session, *, run_id: Any = None, status: Any = None) -> ToolResult:
    run = _run(session, run_id)
    if status and str(status) not in ("pending", "executed", "rejected"):
        raise ToolArgumentError("status must be pending, executed or rejected")
    rows = response.list_actions(session, run, status=str(status) if status else None)
    alerts = {a.id: a for a in store.list_alerts(session, run)}
    data = []
    for action in rows:
        alert = alerts.get(action.alert_id)
        data.append(
            {
                "time": action.ts.strftime("%H:%M"),
                "action": action.title,
                "status": action.status,
                "needs_operator": action.requires_approval,
                "decided_by": action.decided_by or None,
                "for_alert": alert.message if alert else None,
                "dispatch_reply": action.result or None,
            }
        )
    return ToolResult(
        "get_patrol_actions",
        {"run_id": run, "status": status},
        data,
        [f"run {run}, action at {a.ts:%H:%M}: {a.action_type} ({a.status})" for a in rows],
        "Read-only. Safety and passive-capture actions run automatically; the rest wait for an "
        "operator in the approval queue. You cannot approve, reject or dispatch anything.",
        empty=not data,
    )


_NEW_TOOLS = {
    "search_frame_captions": search_frame_captions,
    "get_video_summary": get_video_summary,
    "list_patrol_runs": list_patrol_runs,
    "search_patrol_frames": search_patrol_frames,
    "search_patrol_alerts": search_patrol_alerts,
    "get_patrol_entities": get_patrol_entities,
    "get_patrol_summary": get_patrol_summary,
    "get_patrol_actions": get_patrol_actions,
}

_NEW_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_frame_captions",
            "description": (
                "Real drone video: search vision-model captions of keyframes by words "
                "(e.g. 'white truck', 'parking lot'), time window in seconds, or minimum risk."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {"type": "string"},
                    "query": {"type": "string"},
                    "start_s": {"type": "number"},
                    "end_s": {"type": "number"},
                    "min_risk": {"type": "string", "enum": ["low", "medium", "high"]},
                    "limit": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_video_summary",
            "description": (
                "Real drone video: the one-sentence summary, overview, recommendations and the "
                "rolling per-minute segment summaries."
            ),
            "parameters": {"type": "object", "properties": {"video_id": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_patrol_runs",
            "description": "List property-patrol runs (simulated text frames + telemetry) with stats.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_patrol_frames",
            "description": (
                "Property patrol: query the frame index by text, object type (person, vehicle, "
                "truck, car, van, backpack, smoke...), colour, location (main gate, parking lot, "
                "garage, loading dock, warehouse, office entrance, north fence) and time window "
                "(HH:MM)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "query": {"type": "string"},
                    "object_type": {"type": "string"},
                    "color": {"type": "string"},
                    "location": {"type": "string"},
                    "start": {"type": "string", "description": "HH:MM or ISO time"},
                    "end": {"type": "string", "description": "HH:MM or ISO time"},
                    "only_with_alerts": {"type": "boolean"},
                    "limit": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_patrol_alerts",
            "description": "Property patrol: alerts with reason and recommendation, filterable.",
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "min_severity": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
                    "category": {"type": "string", "enum": ["security", "safety"]},
                    "start": {"type": "string"},
                    "end": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_patrol_entities",
            "description": (
                "Property patrol: the agent's memory of every vehicle, person, object and hazard, "
                "with first/last seen, visit count and visit times, and locations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "category": {"type": "string", "enum": ["person", "vehicle", "object", "hazard", "access"]},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_patrol_summary",
            "description": "Property patrol: day summary, key events and recommendations.",
            "parameters": {"type": "object", "properties": {"run_id": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_patrol_actions",
            "description": (
                "Property patrol: drone and notification responses proposed for each alert (fly to "
                "a spot, spotlight, loudspeaker, record, return to dock, call the guard or police), "
                "with status: pending operator approval, executed or rejected. Read-only."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "status": {"type": "string", "enum": ["pending", "executed", "rejected"]},
                },
            },
        },
    },
]

TOOLS.update(_NEW_TOOLS)
_existing = {schema["function"]["name"] for schema in TOOL_SCHEMAS}
TOOL_SCHEMAS.extend(s for s in _NEW_SCHEMAS if s["function"]["name"] not in _existing)
