"""Persist and query patrol runs: the frame-by-frame index for the scenario feed.

A run is stateless on the server. To ingest a new live frame, the analyzer is
rebuilt by replaying the stored observations of earlier frames in order, which
costs milliseconds for a day of patrol frames and means a restart can never
lose memory. At larger scale the same state would live in a cache keyed by run.
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from collections import Counter
from datetime import datetime
from typing import Any

from sqlalchemy import delete, func, select, text
from sqlalchemy.orm import Session, selectinload

from app.database.models import ScenarioAction, ScenarioAlert, ScenarioDetection, ScenarioFrame, ScenarioRun
from app.llm.client import LLMClient, LLMError
from app.response.actions import action_dict, propose_actions
from app.scenario.analyzer import RULES_VERSION, SEVERITY_ORDER, FrameInput, FrameResult, PatrolAnalyzer, hhmm
from app.scenario.perception import PERCEPTION_VERSION, Observation, extract_with_llm, parse_description
from app.scenario.site import DEFAULT_SITE
from app.scenario.template import SCRIPT, build_frames

logger = logging.getLogger(__name__)

DEMO_RUN_ID = "patrol_demo_day"
# Changes whenever the scripted day or the rules change, so a stored demo is rebuilt.
TEMPLATE_VERSION = hashlib.sha1(f"{SCRIPT!r}|{RULES_VERSION}|{PERCEPTION_VERSION}".encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def _observation_from_row(row: ScenarioDetection) -> Observation:
    attributes = row.attributes if isinstance(row.attributes, list) else []
    count = 1
    for item in attributes:
        if isinstance(item, str) and item.startswith("count="):
            count = int(item.split("=", 1)[1])
    return Observation(
        category=row.category,
        object_type=row.object_type,
        color=row.color,
        make=row.make,
        model=row.model_name,
        action=row.action,
        count=count,
        attributes=[a for a in attributes if not str(a).startswith("count=")],
    )


def rebuild_analyzer(session: Session, run_id: str) -> PatrolAnalyzer:
    analyzer = PatrolAnalyzer(DEFAULT_SITE)
    frames = session.scalars(
        select(ScenarioFrame).where(ScenarioFrame.run_id == run_id).order_by(ScenarioFrame.ts, ScenarioFrame.frame_no)
    )
    for frame in frames:
        observations = [_observation_from_row(d) for d in frame.detections]
        analyzer.process(
            FrameInput(frame.frame_no, frame.ts, frame.location, frame.description, frame.telemetry or {}),
            observations,
        )
    return analyzer


def _persist(session: Session, run_id: str, result: FrameResult, source: str) -> ScenarioFrame:
    frame = result.frame
    row = ScenarioFrame(
        run_id=run_id,
        frame_no=frame.frame_no,
        ts=frame.ts,
        location=frame.location,
        description=frame.description,
        telemetry=frame.telemetry,
        analysis=result.analysis,
        perception_source=source,
    )
    session.add(row)
    session.flush()
    for detection in result.detections:
        observation = detection.observation
        attributes = list(observation.attributes)
        if observation.count > 1:
            attributes.append(f"count={observation.count}")
        session.add(
            ScenarioDetection(
                run_id=run_id,
                frame_id=row.id,
                ts=frame.ts,
                location=detection.location,
                category=observation.category,
                object_type=observation.object_type,
                color=observation.color,
                make=observation.make,
                model_name=observation.model,
                action=observation.action,
                attributes=attributes,
                label=detection.label,
                entity_key=detection.entity_key,
                visit_no=detection.visit_no,
            )
        )
    alert_rows: list[ScenarioAlert] = []
    for alert in result.alerts:
        alert_rows.append(
            ScenarioAlert(
                run_id=run_id,
                frame_id=row.id,
                ts=frame.ts,
                rule_key=alert.rule_key,
                category=alert.category,
                severity=alert.severity,
                location=alert.location,
                entity_key=alert.entity_key,
                message=alert.message,
                reason=alert.reason,
                recommendation=alert.recommendation,
            )
        )
    session.add_all(alert_rows)
    session.flush()
    for alert_row in alert_rows:
        propose_actions(session, alert_row)
    return row


def create_run(session: Session, name: str, *, source: str = "live", run_id: str | None = None) -> ScenarioRun:
    run = ScenarioRun(
        id=run_id or f"run_{uuid.uuid4().hex[:10]}",
        name=name,
        property_name=DEFAULT_SITE.name,
        source=source,
        status="ready",
    )
    session.add(run)
    session.flush()
    return run


def ensure_demo_run(session: Session, *, rebuild: bool = False) -> ScenarioRun:
    """Create the scripted patrol day once. Idempotent."""
    run = session.get(ScenarioRun, DEMO_RUN_ID)
    if run is not None and not rebuild and run.template_version == TEMPLATE_VERSION:
        return run
    if run is not None:
        session.delete(run)
        session.flush()
    run = create_run(session, "Patrol day 2026-12-21", source="template", run_id=DEMO_RUN_ID)
    run.template_version = TEMPLATE_VERSION
    analyzer = PatrolAnalyzer(DEFAULT_SITE)
    for frame in build_frames():
        result = analyzer.process(frame, parse_description(frame.description))
        _persist(session, run.id, result, "parser")
    run.summary = deterministic_summary(session, run.id)["one_sentence"]
    session.flush()
    return run


def ingest_frame(
    session: Session,
    run_id: str,
    *,
    description: str,
    location: str | None,
    ts: datetime | None,
    telemetry: dict[str, Any] | None = None,
    llm: LLMClient | None = None,
) -> tuple[ScenarioFrame, FrameResult]:
    """Analyse one new frame against the run's memory and store it."""
    run = session.get(ScenarioRun, run_id)
    if run is None:
        raise KeyError(run_id)
    last = session.scalar(
        select(ScenarioFrame).where(ScenarioFrame.run_id == run_id).order_by(ScenarioFrame.frame_no.desc()).limit(1)
    )
    if ts is None:
        ts = datetime.now().replace(second=0, microsecond=0)
    if last is not None and ts < last.ts:
        raise ValueError(
            f"frame time {ts:%Y-%m-%d %H:%M} is earlier than the last frame ({last.ts:%Y-%m-%d %H:%M}); "
            "frames must arrive in order"
        )
    resolved_location = location or DEFAULT_SITE.match_location(description) or "main_gate"
    if DEFAULT_SITE.location(resolved_location) is None:
        raise ValueError(f"unknown location '{resolved_location}'")
    place = DEFAULT_SITE.location(resolved_location)
    telemetry = dict(telemetry or {})
    telemetry.setdefault("lat", place.lat if place else DEFAULT_SITE.dock.lat)
    telemetry.setdefault("lon", place.lon if place else DEFAULT_SITE.dock.lon)
    telemetry.setdefault("altitude_m", 40.0)

    analyzer = rebuild_analyzer(session, run_id)
    frame = FrameInput(
        frame_no=(last.frame_no + 1) if last else 1,
        ts=ts,
        location=resolved_location,
        description=description.strip(),
        telemetry=telemetry,
    )
    if llm is not None:
        observations = extract_with_llm(llm, frame.description)
        source = "llm"
    else:
        observations = parse_description(frame.description)
        source = "parser"
    result = analyzer.process(frame, observations)
    row = _persist(session, run_id, result, source)
    return row, result


def reset_run(session: Session, run_id: str) -> None:
    session.execute(delete(ScenarioAction).where(ScenarioAction.run_id == run_id))
    session.execute(delete(ScenarioFrame).where(ScenarioFrame.run_id == run_id))
    session.execute(delete(ScenarioAlert).where(ScenarioAlert.run_id == run_id))
    session.flush()


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def list_runs(session: Session) -> list[ScenarioRun]:
    return list(session.scalars(select(ScenarioRun).order_by(ScenarioRun.created_at)))


def query_frames(
    session: Session,
    run_id: str,
    *,
    q: str | None = None,
    object_type: str | None = None,
    color: str | None = None,
    location: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    with_alerts: bool = False,
    limit: int = 200,
) -> list[ScenarioFrame]:
    statement = select(ScenarioFrame).where(ScenarioFrame.run_id == run_id)
    if start is not None:
        statement = statement.where(ScenarioFrame.ts >= start)
    if end is not None:
        statement = statement.where(ScenarioFrame.ts <= end)
    if location:
        key = DEFAULT_SITE.match_location(location) or location
        statement = statement.where(ScenarioFrame.location == key)
    if object_type or color:
        detection = select(ScenarioDetection.frame_id).where(ScenarioDetection.run_id == run_id)
        if object_type:
            wanted = _object_aliases(object_type)
            detection = detection.where(
                ScenarioDetection.object_type.in_(wanted)
                | ScenarioDetection.category.in_(wanted)
                | func.lower(ScenarioDetection.model_name).in_(wanted)
                | func.lower(ScenarioDetection.make).in_(wanted)
            )
        if color:
            detection = detection.where(ScenarioDetection.color == color.lower())
        statement = statement.where(ScenarioFrame.id.in_(detection))
    if with_alerts:
        statement = statement.where(
            ScenarioFrame.id.in_(select(ScenarioAlert.frame_id).where(ScenarioAlert.run_id == run_id))
        )
    if q and q.strip():
        document = func.to_tsvector(
            text("'english'"),
            func.coalesce(ScenarioFrame.description, "") + " " + func.coalesce(ScenarioFrame.analysis, ""),
        )
        statement = statement.where(
            document.op("@@")(func.websearch_to_tsquery(text("'english'"), q))
            | ScenarioFrame.description.ilike(f"%{q.strip()}%")
        )
    return list(session.scalars(statement.order_by(ScenarioFrame.ts, ScenarioFrame.frame_no).limit(limit)))


def _object_aliases(word: str) -> list[str]:
    word = word.lower().strip().rstrip("s") if word.lower() not in ("bus", "people") else word.lower()
    groups = {
        "truck": ["truck", "pickup", "f150", "lorry"],
        "pickup": ["pickup", "f150"],
        "vehicle": ["vehicle"],
        "car": ["car", "sedan", "suv", "pickup", "van", "truck"],
        "person": ["person"],
        "people": ["person"],
        "bag": ["bag", "backpack"],
        "fire": ["fire", "smoke"],
        "smoke": ["smoke", "fire"],
    }
    return groups.get(word, [word])


def list_alerts(
    session: Session,
    run_id: str,
    *,
    severity: str | None = None,
    category: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = 200,
) -> list[ScenarioAlert]:
    statement = (
        select(ScenarioAlert).where(ScenarioAlert.run_id == run_id).options(selectinload(ScenarioAlert.actions))
    )
    if severity:
        if severity in SEVERITY_ORDER:
            statement = statement.where(
                ScenarioAlert.severity.in_(SEVERITY_ORDER[SEVERITY_ORDER.index(severity):])
            )
    if category:
        statement = statement.where(ScenarioAlert.category == category)
    if start is not None:
        statement = statement.where(ScenarioAlert.ts >= start)
    if end is not None:
        statement = statement.where(ScenarioAlert.ts <= end)
    return list(session.scalars(statement.order_by(ScenarioAlert.ts, ScenarioAlert.id).limit(limit)))


def entities(session: Session, run_id: str) -> list[dict[str, Any]]:
    return rebuild_analyzer(session, run_id).entity_table()


def run_stats(session: Session, run_id: str) -> dict[str, Any]:
    frames = int(session.scalar(select(func.count(ScenarioFrame.id)).where(ScenarioFrame.run_id == run_id)) or 0)
    detections = session.execute(
        select(ScenarioDetection.category, ScenarioDetection.object_type, func.count(ScenarioDetection.id))
        .where(ScenarioDetection.run_id == run_id)
        .group_by(ScenarioDetection.category, ScenarioDetection.object_type)
    ).all()
    alerts = session.execute(
        select(ScenarioAlert.severity, func.count(ScenarioAlert.id))
        .where(ScenarioAlert.run_id == run_id)
        .group_by(ScenarioAlert.severity)
    ).all()
    span = session.execute(
        select(func.min(ScenarioFrame.ts), func.max(ScenarioFrame.ts)).where(ScenarioFrame.run_id == run_id)
    ).one()
    actions = session.execute(
        select(ScenarioAction.status, func.count(ScenarioAction.id))
        .where(ScenarioAction.run_id == run_id)
        .group_by(ScenarioAction.status)
    ).all()
    return {
        "frames": frames,
        "detections_by_type": [
            {"category": c, "object_type": t, "count": int(n)} for c, t, n in detections
        ],
        "alerts_by_severity": {s: int(n) for s, n in alerts},
        "alerts": sum(int(n) for _, n in alerts),
        "actions_by_status": {status: int(n) for status, n in actions},
        "start": span[0].isoformat() if span[0] else None,
        "end": span[1].isoformat() if span[1] else None,
    }


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def deterministic_summary(session: Session, run_id: str) -> dict[str, Any]:
    alerts = list_alerts(session, run_id)
    table = entities(session, run_id)
    stats = run_stats(session, run_id)
    by_severity = Counter(a.severity for a in alerts)
    worst = next((a for s in reversed(SEVERITY_ORDER) for a in alerts if a.severity == s), None)
    vehicles = [e for e in table if e["category"] == "vehicle"]
    people = [e for e in table if e["category"] == "person"]
    sentence = (
        f"{stats['frames']} patrol frames: {len(vehicles)} distinct vehicles and {len(people)} people "
        f"or groups logged, {len(alerts)} alerts"
        + (f" ({by_severity.get('critical', 0)} critical)" if alerts else "")
        + (f"; most serious: {worst.message}" if worst else ".")
    )
    return {
        "one_sentence": sentence,
        "overview": sentence,
        "key_events": [f"{hhmm(a.ts)} [{a.severity}] {a.message}" for a in alerts],
        "recommendations": sorted({a.recommendation for a in alerts if a.severity in ("high", "critical")}),
        "provider": "deterministic",
    }


SUMMARY_SYSTEM = """You are a drone security analyst writing the end-of-day brief for a
property owner. You get the frame log, the alerts raised by the rule engine, and the
entity memory (every vehicle and person with visit counts). Be concrete: quote times
(HH:MM) and locations. Link related incidents when the evidence supports it (for
example a person loitering at the gate and a later breach) but say when a link is an
inference. Never invent events. Return JSON."""

SUMMARY_SCHEMA = """Return JSON:
{
  "one_sentence": "single-sentence summary of the day",
  "overview": "4-6 sentences",
  "key_events": ["HH:MM - what happened and why it matters", "..."],
  "patterns": ["cross-frame patterns or links, marked as inference where relevant"],
  "recommendations": ["specific, actionable next steps for the owner or guard team"],
  "risk_level": "low|medium|high|critical"
}"""


def llm_summary(session: Session, run_id: str, llm: LLMClient) -> dict[str, Any]:
    frames = query_frames(session, run_id, limit=1000)
    alerts = list_alerts(session, run_id)
    log = "\n".join(f"{f.ts:%H:%M} {f.location}: {f.description} => {f.analysis}" for f in frames)
    alert_text = "\n".join(
        f"{a.ts:%H:%M} [{a.severity}/{a.category}] {a.message} Reason: {a.reason}" for a in alerts
    )
    memory = entities(session, run_id)
    prompt = (
        f"Property: {DEFAULT_SITE.name}. Operating hours {DEFAULT_SITE.open_from:%H:%M}-"
        f"{DEFAULT_SITE.open_until:%H:%M}.\n\nFrame log:\n{log}\n\nAlerts:\n{alert_text or 'none'}\n\n"
        f"Entity memory: {memory}\n\n{SUMMARY_SCHEMA}"
    )
    data = llm.complete_json(SUMMARY_SYSTEM, prompt)
    data["provider"] = llm.model
    return data


def refresh_summary(session: Session, run_id: str, llm: LLMClient | None) -> dict[str, Any]:
    run = session.get(ScenarioRun, run_id)
    if run is None:
        raise KeyError(run_id)
    data: dict[str, Any]
    if llm is not None:
        try:
            data = llm_summary(session, run_id, llm)
        except LLMError as exc:
            logger.warning("LLM summary failed: %s", exc)
            data = deterministic_summary(session, run_id)
    else:
        data = deterministic_summary(session, run_id)
    run.summary = str(data.get("one_sentence", ""))
    run.summary_data = data
    session.flush()
    return data


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------
def frame_dict(frame: ScenarioFrame, *, include_detections: bool = True) -> dict[str, Any]:
    data: dict[str, Any] = {
        "frame_id": frame.id,
        "run_id": frame.run_id,
        "frame_no": frame.frame_no,
        "ts": frame.ts.isoformat(),
        "time": frame.ts.strftime("%H:%M"),
        "location": frame.location,
        "location_name": (DEFAULT_SITE.location(frame.location).name
                          if DEFAULT_SITE.location(frame.location) else frame.location),
        "description": frame.description,
        "analysis": frame.analysis,
        "telemetry": frame.telemetry,
        "perception_source": frame.perception_source,
    }
    if include_detections:
        data["detections"] = [detection_dict(d) for d in frame.detections]
    return data


def detection_dict(detection: ScenarioDetection) -> dict[str, Any]:
    return {
        "category": detection.category,
        "object_type": detection.object_type,
        "color": detection.color,
        "make": detection.make,
        "model": detection.model_name,
        "action": detection.action,
        "attributes": detection.attributes,
        "label": detection.label,
        "entity_key": detection.entity_key,
        "visit_no": detection.visit_no,
    }


def alert_dict(alert: ScenarioAlert, *, include_actions: bool = True) -> dict[str, Any]:
    data = {
        "alert_id": alert.id,
        "run_id": alert.run_id,
        "frame_id": alert.frame_id,
        "ts": alert.ts.isoformat(),
        "time": alert.ts.strftime("%H:%M"),
        "rule_key": alert.rule_key,
        "category": alert.category,
        "severity": alert.severity,
        "location": alert.location,
        "entity_key": alert.entity_key,
        "message": alert.message,
        "reason": alert.reason,
        "recommendation": alert.recommendation,
        "status": alert.status,
    }
    if include_actions:
        data["actions"] = [action_dict(a) for a in alert.actions]
    return data


def run_dict(run: ScenarioRun) -> dict[str, Any]:
    return {
        "run_id": run.id,
        "name": run.name,
        "property_name": run.property_name,
        "source": run.source,
        "status": run.status,
        "summary": run.summary,
        "summary_data": run.summary_data,
        "created_at": run.created_at.isoformat() if run.created_at else None,
    }


__all__ = [
    "DEMO_RUN_ID",
    "alert_dict",
    "create_run",
    "deterministic_summary",
    "ensure_demo_run",
    "entities",
    "frame_dict",
    "ingest_frame",
    "list_alerts",
    "list_runs",
    "query_frames",
    "rebuild_analyzer",
    "refresh_summary",
    "reset_run",
    "run_dict",
    "run_stats",
]
