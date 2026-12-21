"""HTTP API over the stored index: videos, frames, telemetry, tracks, events, alerts.

All read endpoints return rows that already exist in PostgreSQL. Nothing here
fabricates detections, counts or timestamps.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.api import serializers as s
from app.api.frame_images import frame_image_cache
from app.api.deps import get_session
from app.config import Settings, get_settings
from app.database import repository
from app.ingestion.registration import register_dataset
from app.pipeline import ProcessingConfig
from app.worker import enqueue_job

router = APIRouter(prefix="/api", tags=["index"])


class ProcessRequest(BaseModel):
    start_frame: int = Field(default=0, ge=0)
    max_frames: int | None = Field(default=None, gt=0)
    inference_fps: float | None = Field(
        default=None, gt=0, le=60, description="Inference sampling rate in processed frames per second"
    )
    reuse: bool = Field(
        default=True, description="Reuse a succeeded job with the same config instead of reprocessing"
    )


@router.get("/health", tags=["ops"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready", tags=["ops"])
def ready(session: Annotated[Session, Depends(get_session)]) -> dict[str, str]:
    session.execute(text("SELECT 1"))
    return {"status": "ready"}


@router.post("/videos/register")
def register_video(
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    try:
        result = register_dataset(session, settings)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {
        "video_id": result.video_id,
        "video_path": str(result.video_path),
        "frame_count": result.frame_count,
        "telemetry_rows": result.telemetry_rows,
        "matched_frames": result.matched_frames,
        "unmatched_video_frames": result.unmatched_video_frames,
        "coverage": result.coverage,
        "zones": result.zones,
        "rules": result.rules,
        "manifest_path": str(result.manifest_path),
    }


@router.get("/videos")
def list_videos(session: Annotated[Session, Depends(get_session)]) -> dict[str, Any]:
    return {"videos": [s.video_dict(v) for v in repository.list_videos(session)]}


@router.get("/videos/{video_id}")
def get_video(
    video_id: str, session: Annotated[Session, Depends(get_session)]
) -> dict[str, Any]:
    video = repository.get_video(session, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="video not found")
    job = repository.latest_job(session, video_id)
    counts = repository.dashboard_counts(session, video_id)
    return {
        "video": s.video_dict(video),
        "latest_job": s.job_dict(job) if job else None,
        "counts": asdict(counts),
    }


@router.get("/videos/{video_id}/manifest")
def get_manifest(
    video_id: str, session: Annotated[Session, Depends(get_session)]
) -> dict[str, Any]:
    video = repository.get_video(session, video_id)
    if video is None or not video.manifest_path:
        raise HTTPException(status_code=404, detail="manifest not found")
    path = Path(video.manifest_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="manifest file missing on disk")
    return json.loads(path.read_text())


@router.post("/videos/{video_id}/process", status_code=status.HTTP_202_ACCEPTED)
def process_video(
    video_id: str,
    request: ProcessRequest,
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    video = repository.get_video(session, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="video not registered")
    config = ProcessingConfig(
        start_frame=request.start_frame,
        max_frames=request.max_frames,
        inference_fps=request.inference_fps or settings.inference_fps,
    )
    job, created = enqueue_job(session, settings, video_id, config, reuse=request.reuse)
    session.commit()
    return {
        "job_id": job.id,
        "status": job.status,
        "created": created,
        "config": job.config,
        "poll": f"/api/videos/{video_id}/status",
    }


@router.get("/videos/{video_id}/status")
def video_status(
    video_id: str, session: Annotated[Session, Depends(get_session)]
) -> dict[str, Any]:
    if repository.get_video(session, video_id) is None:
        raise HTTPException(status_code=404, detail="video not found")
    job = repository.latest_job(session, video_id)
    counts = repository.dashboard_counts(session, video_id)
    return {
        "video_id": video_id,
        "job": s.job_dict(job) if job else None,
        "counts": asdict(counts),
    }


@router.get("/videos/{video_id}/jobs")
def list_jobs(
    video_id: str,
    session: Annotated[Session, Depends(get_session)],
    limit: int = Query(default=20, ge=1, le=200),
) -> dict[str, Any]:
    jobs = repository.list_jobs(session, video_id=video_id, limit=limit)
    return {"jobs": [s.job_dict(j) for j in jobs]}


@router.get("/videos/{video_id}/frames")
def list_frames(
    video_id: str,
    session: Annotated[Session, Depends(get_session)],
    start_frame: int | None = Query(default=None, ge=0),
    end_frame: int | None = Query(default=None, ge=0),
    start_pts: float | None = Query(default=None, ge=0, description="Start time in seconds"),
    end_pts: float | None = Query(default=None, ge=0, description="End time in seconds"),
    inference_status: str | None = None,
    limit: int = Query(default=500, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    rows = repository.list_frames(
        session,
        video_id,
        start_frame=start_frame,
        end_frame=end_frame,
        start_pts=start_pts,
        end_pts=end_pts,
        inference_status=inference_status,
        limit=limit,
        offset=offset,
    )
    return {
        "frames": [
            {
                "frame_index": r.frame_index,
                "pts_s": r.pts_s,
                "sync_status": r.sync_status,
                "inference_status": r.inference_status,
                "telemetry_frame_index": r.telemetry_frame_index,
            }
            for r in rows
        ],
        "limit": limit,
        "offset": offset,
    }


@router.get("/videos/{video_id}/frames/{frame_index}")
def frame_detail(
    video_id: str,
    frame_index: int,
    session: Annotated[Session, Depends(get_session)],
) -> dict[str, Any]:
    video = repository.get_video(session, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="video not found")
    frame = repository.get_frame(session, video_id, frame_index)
    if frame is None:
        raise HTTPException(status_code=404, detail="frame not indexed")
    detections = repository.detections_in_frame(session, video_id, frame_index)
    observations = repository.observations_in_frame(session, video_id, frame_index)
    telemetry = repository.telemetry_at(session, video_id, frame_index)
    return {
        "frame": s.frame_dict(frame),
        "detections": [s.detection_dict(d) for d in detections],
        "tracks": [s.observation_dict(o) for o in observations],
        "telemetry": s.telemetry_dict(telemetry) if telemetry else None,
    }


@router.get("/videos/{video_id}/frames/{frame_index}/image")
def frame_image(
    video_id: str,
    frame_index: int,
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings)],
    width: int | None = Query(default=None, ge=64, le=1920, description="Resize for thumbnails"),
) -> Response:
    video = repository.get_video(session, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="video not found")
    source = Path(video.source_path)
    if not source.is_file():
        # A database seeded on another machine stores that machine's path.
        source = settings.video_path
    if not source.is_file():
        raise HTTPException(status_code=404, detail=f"source video not found: {source}")
    data = frame_image_cache().frame_jpeg(video_id, source, frame_index, width)
    if data is None:
        raise HTTPException(status_code=404, detail=f"frame {frame_index} could not be decoded")
    return Response(
        content=data,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.get("/videos/{video_id}/telemetry")
def list_telemetry(
    video_id: str,
    session: Annotated[Session, Depends(get_session)],
    start_frame: int | None = Query(default=None, ge=0),
    end_frame: int | None = Query(default=None, ge=0),
    stride: int = Query(default=1, ge=1, le=120, description="Return every Nth telemetry row"),
    limit: int = Query(default=500, ge=1, le=20000),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    samples = repository.list_telemetry(
        session,
        video_id,
        start_frame=start_frame,
        end_frame=end_frame,
        stride=stride,
        limit=limit,
        offset=offset,
    )
    return {
        "telemetry": [s.telemetry_dict(sample) for sample in samples],
        "limit": limit,
        "offset": offset,
        "provenance_note": (
            "vehicle_* values are the followed target vehicle from 1 Hz GPS, interpolated to "
            "video frame rate by the dataset authors; they are not detected object positions"
        ),
    }


@router.get("/videos/{video_id}/tracks")
def list_tracks(
    video_id: str,
    session: Annotated[Session, Depends(get_session)],
    class_name: str | None = None,
    min_observations: int = Query(default=1, ge=1),
    limit: int = Query(default=200, ge=1, le=1000),
) -> dict[str, Any]:
    tracks = repository.list_tracks(
        session, video_id, class_name=class_name, min_observations=min_observations, limit=limit
    )
    return {"tracks": [s.track_dict(t) for t in tracks]}


@router.get("/tracks/{track_id}")
def track_detail(
    track_id: int, session: Annotated[Session, Depends(get_session)]
) -> dict[str, Any]:
    track = repository.get_track(session, track_id)
    if track is None:
        raise HTTPException(status_code=404, detail="track not found")
    observations = repository.track_observations(session, track_id)
    return {
        "track": s.track_dict(track),
        "observations": [s.observation_dict(o) for o in observations],
        "identity_note": (
            "Track serials are short-lived associations from ByteTrack, not verified "
            "real-world identities."
        ),
    }


@router.get("/events")
def list_events(
    session: Annotated[Session, Depends(get_session)],
    video_id: str | None = None,
    event_type: str | None = None,
    severity: str | None = None,
    status_filter: str | None = Query(default=None, alias="status"),
    start_after_pts: float | None = Query(default=None, ge=0),
    end_before_pts: float | None = Query(default=None, ge=0),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    filters = repository.EventFilter(
        video_id=video_id,
        event_type=event_type,
        severity=severity,
        status=status_filter,
        start_after_pts=start_after_pts,
        end_before_pts=end_before_pts,
        limit=limit,
        offset=offset,
    )
    events = repository.list_events(session, filters)
    return {
        "events": [s.event_dict(e) for e in events],
        "limit": limit,
        "offset": offset,
        "note": (
            "Events are produced by deterministic configured rules over detections and real "
            "telemetry. Zones are operator assumptions, not dataset ground truth."
        ),
    }


@router.get("/events/{event_id}")
def event_detail(
    event_id: int, session: Annotated[Session, Depends(get_session)]
) -> dict[str, Any]:
    event = repository.get_event(session, event_id)
    if event is None:
        raise HTTPException(status_code=404, detail="event not found")
    evidence = repository.event_evidence(session, event_id)
    alert = repository.alert_for_event(session, event_id)
    rule = repository.get_rule(session, event.rule_key, event.rule_version)
    zone = repository.get_zone(session, event.zone_id) if event.zone_id else None
    return {
        "event": s.event_dict(event),
        "rule": s.rule_dict(rule) if rule else None,
        "zone": s.zone_dict(zone) if zone else None,
        "evidence": [s.evidence_dict(e) for e in evidence],
        "alert": s.alert_dict(alert) if alert else None,
    }


@router.get("/alerts")
def list_alerts(
    session: Annotated[Session, Depends(get_session)],
    video_id: str | None = None,
    status_filter: str | None = Query(default=None, alias="status"),
    severity: str | None = None,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    alerts = repository.list_alerts(
        session,
        video_id=video_id,
        status=status_filter,
        severity=severity,
        limit=limit,
        offset=offset,
    )
    return {"alerts": [s.alert_dict(a) for a in alerts], "limit": limit, "offset": offset}


@router.get("/alerts/{alert_id}")
def alert_detail(
    alert_id: int, session: Annotated[Session, Depends(get_session)]
) -> dict[str, Any]:
    alert = repository.get_alert(session, alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail="alert not found")
    event = repository.get_event(session, alert.event_id)
    return {
        "alert": s.alert_dict(alert),
        "event": s.event_dict(event) if event else None,
        "evidence": [s.evidence_dict(e) for e in repository.event_evidence(session, alert.event_id)],
    }


@router.post("/alerts/{alert_id}/acknowledge")
def acknowledge_alert(
    alert_id: int, session: Annotated[Session, Depends(get_session)]
) -> dict[str, Any]:
    alert = repository.acknowledge_alert(session, alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail="alert not found")
    return {"alert": s.alert_dict(alert)}


@router.get("/rules")
def list_rules(session: Annotated[Session, Depends(get_session)]) -> dict[str, Any]:
    return {"rules": [s.rule_dict(r) for r in repository.list_rules(session)]}


@router.get("/zones")
def list_zones(session: Annotated[Session, Depends(get_session)]) -> dict[str, Any]:
    return {
        "zones": [s.zone_dict(z) for z in repository.list_zones(session)],
        "note": "Configured zones are operator assumptions in geographic coordinates.",
    }


@router.get("/evidence/{image_path:path}")
def evidence_image(
    image_path: str, settings: Annotated[Settings, Depends(get_settings)]
) -> FileResponse:
    root = (settings.artifacts_root / "evidence").resolve()
    candidate = (settings.artifacts_root / image_path).resolve()
    if not candidate.is_relative_to(root) or not candidate.is_file():
        raise HTTPException(status_code=404, detail="evidence image not found")
    return FileResponse(candidate)
