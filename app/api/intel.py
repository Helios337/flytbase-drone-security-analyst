"""HTTP surface for video intelligence (captions, summaries) and patrol scenarios."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.deps import get_session
from app.config import Settings, get_settings
from app.database import repository
from app.database.models import ScenarioRun
from app.intelligence import video_intel
from app.llm.client import get_llm
from app.response import actions as response
from app.scenario import store
from app.scenario.site import DEFAULT_SITE

router = APIRouter(prefix="/api", tags=["intelligence"])


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------
@router.get("/ai/status")
def ai_status(settings: Annotated[Settings, Depends(get_settings)]) -> dict[str, Any]:
    return {
        "llm_enabled": settings.llm_enabled,
        "agent_model": settings.agent_model if settings.llm_enabled else None,
        "vision_model": settings.vision_model if settings.llm_enabled else None,
        "provider": "openrouter" if settings.llm_enabled else "deterministic",
    }


# ---------------------------------------------------------------------------
# Real video: captions and summaries
# ---------------------------------------------------------------------------
@router.get("/videos/{video_id}/captions")
def captions(
    video_id: str,
    session: Annotated[Session, Depends(get_session)],
    q: str | None = Query(default=None, max_length=200),
    start_s: float | None = Query(default=None, ge=0),
    end_s: float | None = Query(default=None, ge=0),
    risk: str | None = Query(default=None, description="Minimum risk level: low, medium, high"),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    if repository.get_video(session, video_id) is None:
        raise HTTPException(status_code=404, detail="video not found")
    rows = video_intel.search_captions(
        session, video_id, query=q, start_s=start_s, end_s=end_s, risk_at_least=risk, limit=limit
    )
    return {"video_id": video_id, "count": len(rows), "captions": [video_intel.caption_dict(r) for r in rows]}


@router.get("/videos/{video_id}/insights")
def insights(video_id: str, session: Annotated[Session, Depends(get_session)]) -> dict[str, Any]:
    if repository.get_video(session, video_id) is None:
        raise HTTPException(status_code=404, detail="video not found")
    brief = video_intel.video_brief(session, video_id)
    if brief is None:
        return {"video_id": video_id, "available": False}
    return {"available": True, **brief}


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------
class CreateRun(BaseModel):
    name: str = Field(default="Live patrol", min_length=1, max_length=128)


class IngestFrame(BaseModel):
    description: str = Field(min_length=1, max_length=1000)
    location: str | None = Field(default=None, max_length=64)
    ts: datetime | None = None
    telemetry: dict[str, Any] | None = None
    use_llm: bool = Field(default=True, description="Use the LLM for perception when configured")


class Decision(BaseModel):
    decision: Literal["approve", "reject"]
    operator: str = Field(default="operator", max_length=64)
    note: str = Field(default="", max_length=500)


def _run_or_404(session: Session, run_id: str):
    run = session.get(ScenarioRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="scenario run not found")
    return run


@router.get("/site")
def site() -> dict[str, Any]:
    return {
        "name": DEFAULT_SITE.name,
        "open_from": DEFAULT_SITE.open_from.strftime("%H:%M"),
        "open_until": DEFAULT_SITE.open_until.strftime("%H:%M"),
        "dock": {"lat": DEFAULT_SITE.dock.lat, "lon": DEFAULT_SITE.dock.lon},
        "locations": [
            {"key": l.key, "name": l.name, "lat": l.lat, "lon": l.lon, "restricted": l.restricted}
            for l in DEFAULT_SITE.locations
        ],
        "known_vehicles": [
            {"entity_key": v.entity_key, "owner": v.owner} for v in DEFAULT_SITE.known_vehicles
        ],
        "thresholds": {
            "loiter_minutes": DEFAULT_SITE.loiter_minutes,
            "vehicle_loiter_minutes": DEFAULT_SITE.vehicle_loiter_minutes,
            "unattended_minutes": DEFAULT_SITE.unattended_minutes,
            "low_battery_pct": DEFAULT_SITE.low_battery_pct,
            "high_wind_mps": DEFAULT_SITE.high_wind_mps,
            "alert_cooldown_minutes": DEFAULT_SITE.alert_cooldown_minutes,
        },
    }


@router.get("/scenarios")
def list_runs(session: Annotated[Session, Depends(get_session)]) -> dict[str, Any]:
    runs = store.list_runs(session)
    return {"runs": [{**store.run_dict(r), "stats": store.run_stats(session, r.id)} for r in runs]}


@router.post("/scenarios", status_code=201)
def create_run(request: CreateRun, session: Annotated[Session, Depends(get_session)]) -> dict[str, Any]:
    run = store.create_run(session, request.name, source="live")
    session.commit()
    return store.run_dict(run)


@router.get("/scenarios/template")
def template_frames() -> dict[str, Any]:
    """The scripted patrol day, as raw input frames, for replaying into a live run."""
    from app.scenario.template import build_frames

    return {
        "frames": [
            {
                "frame_no": f.frame_no,
                "ts": f.ts.isoformat(),
                "location": f.location,
                "description": f.description,
                "telemetry": f.telemetry,
            }
            for f in build_frames()
        ]
    }


@router.get("/scenarios/{run_id}")
def get_run(run_id: str, session: Annotated[Session, Depends(get_session)]) -> dict[str, Any]:
    run = _run_or_404(session, run_id)
    return {**store.run_dict(run), "stats": store.run_stats(session, run_id)}


@router.post("/scenarios/{run_id}/frames")
def ingest(
    run_id: str,
    request: IngestFrame,
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    _run_or_404(session, run_id)
    llm = get_llm(settings) if request.use_llm else None
    try:
        row, result = store.ingest_frame(
            session,
            run_id,
            description=request.description,
            location=request.location,
            ts=request.ts,
            telemetry=request.telemetry,
            llm=llm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    session.commit()
    session.refresh(row)
    alerts = store.list_alerts(session, run_id)
    new_alerts = [store.alert_dict(a) for a in alerts if a.frame_id == row.id]
    return {"frame": store.frame_dict(row), "logs": result.logs, "alerts": new_alerts}


@router.delete("/scenarios/{run_id}/frames")
def reset(run_id: str, session: Annotated[Session, Depends(get_session)]) -> dict[str, Any]:
    run = _run_or_404(session, run_id)
    if run.id == store.DEMO_RUN_ID:
        raise HTTPException(status_code=409, detail="the scripted demo day cannot be reset")
    store.reset_run(session, run_id)
    run.summary = ""
    run.summary_data = {}
    session.commit()
    return {"run_id": run_id, "reset": True}


@router.get("/scenarios/{run_id}/frames")
def frames(
    run_id: str,
    session: Annotated[Session, Depends(get_session)],
    q: str | None = Query(default=None, max_length=200),
    object_type: str | None = Query(default=None, alias="object", max_length=32),
    color: str | None = Query(default=None, max_length=32),
    location: str | None = Query(default=None, max_length=64),
    start: datetime | None = None,
    end: datetime | None = None,
    with_alerts: bool = False,
    limit: int = Query(default=200, ge=1, le=1000),
) -> dict[str, Any]:
    _run_or_404(session, run_id)
    rows = store.query_frames(
        session, run_id, q=q, object_type=object_type, color=color, location=location,
        start=start, end=end, with_alerts=with_alerts, limit=limit,
    )
    return {"run_id": run_id, "count": len(rows), "frames": [store.frame_dict(r) for r in rows]}


@router.get("/scenarios/{run_id}/alerts")
def alerts(
    run_id: str,
    session: Annotated[Session, Depends(get_session)],
    severity: str | None = None,
    category: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
) -> dict[str, Any]:
    _run_or_404(session, run_id)
    rows = store.list_alerts(session, run_id, severity=severity, category=category, start=start, end=end)
    return {"run_id": run_id, "count": len(rows), "alerts": [store.alert_dict(a) for a in rows]}


@router.get("/scenarios/{run_id}/entities")
def run_entities(run_id: str, session: Annotated[Session, Depends(get_session)]) -> dict[str, Any]:
    _run_or_404(session, run_id)
    return {"run_id": run_id, "entities": store.entities(session, run_id)}


@router.post("/scenarios/{run_id}/summary")
def summarise(
    run_id: str,
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    _run_or_404(session, run_id)
    data = store.refresh_summary(session, run_id, get_llm(settings))
    session.commit()
    return {"run_id": run_id, "summary": data}


# ---------------------------------------------------------------------------
# Response actions: the operator approval queue
# ---------------------------------------------------------------------------
@router.get("/scenarios/{run_id}/actions")
def list_actions(
    run_id: str,
    session: Annotated[Session, Depends(get_session)],
    status: Literal["pending", "executed", "rejected"] | None = None,
) -> dict[str, Any]:
    _run_or_404(session, run_id)
    rows = response.list_actions(session, run_id, status=status)
    return {"run_id": run_id, "count": len(rows), "actions": [response.action_dict(a) for a in rows]}


@router.post("/scenarios/{run_id}/actions/{action_id}/decision")
def decide_action(
    run_id: str,
    action_id: int,
    request: Decision,
    session: Annotated[Session, Depends(get_session)],
) -> dict[str, Any]:
    """Approve (and dispatch through the adapter) or reject one pending action."""
    _run_or_404(session, run_id)
    try:
        action = response.decide(
            session, run_id, action_id, request.decision, operator=request.operator, note=request.note
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="action not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    session.commit()
    return response.action_dict(action)


@router.post("/scenarios/{run_id}/actions/reset")
def reset_actions(run_id: str, session: Annotated[Session, Depends(get_session)]) -> dict[str, Any]:
    """Return every operator decision in the run to pending, to replay the demo."""
    _run_or_404(session, run_id)
    count = response.reset_decisions(session, run_id)
    session.commit()
    return {"run_id": run_id, "reset": count}


# ---------------------------------------------------------------------------
# Evaluation results (measured offline by `python -m app.evaluation`)
# ---------------------------------------------------------------------------
@router.get("/evaluation")
def evaluation() -> dict[str, Any]:
    from app.evaluation.__main__ import load_results  # noqa: PLC0415

    results = load_results()
    if not results:
        raise HTTPException(status_code=404, detail="no evaluation results; run python -m app.evaluation")
    return results
