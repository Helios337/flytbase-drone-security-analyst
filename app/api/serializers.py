"""JSON serialisation for API responses and agent tool results.

One place so the API, the dashboard and the agent cannot disagree about what a
detection, a track or an alert looks like.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.database.models import (
    Alert,
    Detection,
    Event,
    EventEvidence,
    Frame,
    ProcessingJob,
    Rule,
    TelemetrySample,
    Track,
    TrackObservation,
    VideoAsset,
    Zone,
)


def dt(value: datetime | None) -> str | None:
    """One instant, one representation: always UTC regardless of server timezone."""
    if value is None:
        return None
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc)
    return value.isoformat()


def video_dict(video: VideoAsset) -> dict[str, Any]:
    return {
        "video_id": video.id,
        "source_path": video.source_path,
        "relative_source_path": video.relative_source_path,
        "checksum_sha256": video.checksum_sha256,
        "codec": video.codec,
        "container": video.container,
        "width": video.width,
        "height": video.height,
        "fps": video.fps,
        "frame_count": video.frame_count,
        "duration_s": video.duration_s,
        "size_bytes": video.size_bytes,
        "record_type": video.record_type,
        "replayed": video.replayed,
        "dataset_name": video.dataset_name,
        "dataset_license": video.dataset_license,
        "dataset_url": video.dataset_url,
        "manifest_path": video.manifest_path,
        "created_at": dt(video.created_at),
    }


def job_dict(job: ProcessingJob) -> dict[str, Any]:
    return {
        "job_id": job.id,
        "video_id": job.video_id,
        "job_type": job.job_type,
        "status": job.status,
        "stage": job.stage,
        "progress": job.progress,
        "attempts": job.attempts,
        "max_attempts": job.max_attempts,
        "error": job.error,
        "config": job.config,
        "config_hash": job.config_hash,
        "metrics": job.metrics,
        "created_at": dt(job.created_at),
        "started_at": dt(job.started_at),
        "finished_at": dt(job.finished_at),
    }


def detection_dict(detection: Detection) -> dict[str, Any]:
    return {
        "detection_id": detection.id,
        "frame_index": detection.frame_index,
        "pts_s": detection.pts_s,
        "class_id": detection.class_id,
        "class_name": detection.class_name,
        "confidence": detection.confidence,
        "bbox": {
            "format": detection.bbox_format,
            "x1": detection.x1,
            "y1": detection.y1,
            "x2": detection.x2,
            "y2": detection.y2,
            "image_width": detection.image_width,
            "image_height": detection.image_height,
        },
        "model_name": detection.model_name,
        "model_version": detection.model_version,
    }


def track_dict(track: Track) -> dict[str, Any]:
    return {
        "track_id": track.id,
        "track_serial": track.track_serial,
        "video_id": track.video_id,
        "job_id": track.job_id,
        "class_name": track.class_name,
        "first_frame_index": track.first_frame_index,
        "last_frame_index": track.last_frame_index,
        "first_pts_s": track.first_pts_s,
        "last_pts_s": track.last_pts_s,
        "duration_s": track.duration_s,
        "observation_count": track.observation_count,
        "status": track.status,
        "tracker_name": track.tracker_name,
        "tracker_config_hash": track.tracker_config_hash,
    }


def observation_dict(observation: TrackObservation) -> dict[str, Any]:
    return {
        "track_id": observation.track_id,
        "frame_index": observation.frame_index,
        "pts_s": observation.pts_s,
        "class_name": observation.class_name,
        "confidence": observation.confidence,
        "bbox": {
            "format": "pixel_xyxy_topleft",
            "x1": observation.x1,
            "y1": observation.y1,
            "x2": observation.x2,
            "y2": observation.y2,
        },
        "centroid": observation.centroid,
        "drone_lat": observation.drone_lat,
        "drone_lon": observation.drone_lon,
        "drone_altitude_m": observation.drone_altitude_m,
    }


def telemetry_dict(sample: TelemetrySample) -> dict[str, Any]:
    return {
        "frame_index": sample.frame_index,
        "video_time_s": sample.video_time_s,
        "timestamp_local": sample.timestamp_local.isoformat() if sample.timestamp_local else None,
        "drone": {
            "lat": sample.drone_lat,
            "lon": sample.drone_lon,
            "altitude_m": sample.drone_altitude_m,
            "provenance": sample.drone_provenance,
        },
        "vehicle": {
            "lat": sample.vehicle_lat,
            "lon": sample.vehicle_lon,
            "altitude_m": sample.vehicle_altitude_m,
            "altitude_wgs84_m": sample.vehicle_altitude_wgs84_m,
            "speed_mps": sample.vehicle_speed,
            "provenance": sample.vehicle_provenance,
        },
        "source_row": sample.source_row,
    }


def frame_dict(frame: Frame) -> dict[str, Any]:
    return {
        "video_id": frame.video_id,
        "frame_index": frame.frame_index,
        "pts_s": frame.pts_s,
        "sync_status": frame.sync_status,
        "telemetry_frame_index": frame.telemetry_frame_index,
        "inference_status": frame.inference_status,
        "job_id": frame.job_id,
    }


def evidence_dict(evidence: EventEvidence) -> dict[str, Any]:
    return {
        "frame_index": evidence.frame_index,
        "pts_s": evidence.pts_s,
        "kind": evidence.kind,
        "image_path": evidence.image_path,
        "bbox": evidence.bbox,
        "url": f"/api/evidence/{evidence.image_path}" if evidence.image_path else None,
    }


def event_dict(event: Event) -> dict[str, Any]:
    return {
        "event_id": event.id,
        "video_id": event.video_id,
        "job_id": event.job_id,
        "rule_key": event.rule_key,
        "rule_version": event.rule_version,
        "event_type": event.event_type,
        "track_id": event.track_id,
        "zone_id": event.zone_id,
        "start_pts_s": event.start_pts_s,
        "end_pts_s": event.end_pts_s,
        "first_frame_index": event.first_frame_index,
        "last_frame_index": event.last_frame_index,
        "severity": event.severity,
        "score": event.score,
        "score_definition": event.score_definition,
        "reason": event.reason,
        "status": event.status,
        "review_status": event.review_status,
        "dedupe_key": event.dedupe_key,
        "created_at": dt(event.created_at),
        "resolved_at": dt(event.resolved_at),
    }


def alert_dict(alert: Alert) -> dict[str, Any]:
    return {
        "alert_id": alert.id,
        "event_id": alert.event_id,
        "video_id": alert.video_id,
        "severity": alert.severity,
        "headline": alert.headline,
        "status": alert.status,
        "created_at": dt(alert.created_at),
        "acknowledged_at": dt(alert.acknowledged_at),
    }


def rule_dict(rule: Rule) -> dict[str, Any]:
    return {
        "rule_key": rule.rule_key,
        "version": rule.version,
        "name": rule.name,
        "rule_type": rule.rule_type,
        "enabled": rule.enabled,
        "severity": rule.severity,
        "description": rule.description,
        "params": rule.params,
        "created_at": dt(rule.created_at),
    }


def zone_dict(zone: Zone) -> dict[str, Any]:
    return {
        "zone_id": zone.id,
        "video_id": zone.video_id,
        "name": zone.name,
        "kind": zone.kind,
        "space": zone.space,
        "points": zone.polygon,
        "description": zone.description,
        "is_assumption": zone.is_assumption,
    }
