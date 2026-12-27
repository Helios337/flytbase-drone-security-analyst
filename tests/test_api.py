"""API tests against the real FastAPI app with a transaction-scoped session.

The session dependency is overridden so requests see the test's uncommitted
rows and the whole test still rolls back.
"""

from __future__ import annotations

import subprocess
import sys

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.api.deps import get_session
from app.config import PROJECT_ROOT
from app.database.models import Alert, Event, ProcessingJob, VideoAsset
from app.main import app as fastapi_app

VIDEO_ID = "vid_api0000000000"


@pytest.fixture()
def client(db_session):
    def _override():
        yield db_session

    fastapi_app.dependency_overrides[get_session] = _override
    with TestClient(fastapi_app) as test_client:
        yield test_client
    fastapi_app.dependency_overrides.clear()


@pytest.fixture()
def seeded(db_session):
    db_session.add(
        VideoAsset(
            id=VIDEO_ID,
            source_path="/data/v.mp4",
            checksum_sha256="e" * 64,
            codec="h264",
            width=1920,
            height=1080,
            fps_num=60000,
            fps_den=1001,
            frame_count=23372,
            duration_s=389.9,
            dataset_name="AirLock+",
            dataset_license="CC BY 4.0",
        )
    )
    db_session.add(
        ProcessingJob(
            id="job_api000000001",
            video_id=VIDEO_ID,
            job_type="video_analysis",
            config={},
            config_hash="f" * 64,
            status="succeeded",
            stage="done",
            progress=1.0,
        )
    )
    db_session.flush()
    event = Event(
        job_id="job_api000000001",
        video_id=VIDEO_ID,
        rule_key="access_gate_stop",
        rule_version=1,
        event_type="vehicle_dwelled_in_restricted_zone",
        start_pts_s=104.9,
        end_pts_s=107.9,
        first_frame_index=6288,
        last_frame_index=6468,
        severity="high",
        score=0.5,
        score_definition="min(1, observed/(2*dwell_s))",
        reason="Vehicle stayed 3.0s while slower than 1.0 m/s.",
        status="triggered",
        review_status="unreviewed",
        dedupe_key="access_gate_stop|1|104900",
    )
    db_session.add(event)
    db_session.flush()
    db_session.add(
        Alert(
            event_id=event.id,
            video_id=VIDEO_ID,
            severity="high",
            headline="Vehicle stopped inside a restricted geofence at 104.9s (frame 6288)",
            status="open",
        )
    )
    db_session.flush()
    return event


def test_health_and_ready(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    assert client.get("/api/ready").json() == {"status": "ready"}


def test_empty_registry_returns_an_empty_list_not_demo_data(client):
    response = client.get("/api/videos")
    assert response.status_code == 200
    assert response.json() == {"videos": []}


def test_video_detail_reports_zero_counts_without_results(client, seeded):
    body = client.get(f"/api/videos/{VIDEO_ID}").json()

    assert body["video"]["video_id"] == VIDEO_ID
    assert body["video"]["record_type"] == "recorded"
    assert body["latest_job"]["job_id"] == "job_api000000001"
    assert body["counts"]["events"] == 1
    assert body["counts"]["detections"] == 0


def test_unknown_video_is_404(client):
    assert client.get("/api/videos/vid_missing").status_code == 404
    assert client.get("/api/videos/vid_missing/frames/1").status_code == 404


def test_indexed_frame_endpoint_is_404_when_frame_was_never_read(client, seeded):
    response = client.get(f"/api/videos/{VIDEO_ID}/frames/999")
    assert response.status_code == 404


def test_frame_image_endpoint_serves_the_source_frame(client, db_session, synthetic_video):
    db_session.add(
        VideoAsset(
            id="vid_image00000000",
            source_path=str(synthetic_video),
            checksum_sha256="b" * 64,
            codec="h264",
            width=320,
            height=240,
            fps_num=10,
            fps_den=1,
            frame_count=20,
        )
    )
    db_session.flush()
    response = client.get("/api/videos/vid_image00000000/frames/5/image")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content[:2] == b"\xff\xd8"
    assert client.get("/api/videos/vid_image00000000/frames/999/image").status_code == 404


def test_event_filter_and_detail_round_trip(client, seeded):
    events = client.get("/api/events", params={"severity": "high"}).json()["events"]
    assert len(events) == 1
    assert events[0]["event_id"] == seeded.id

    detail = client.get(f"/api/events/{seeded.id}").json()
    assert detail["event"]["rule_key"] == "access_gate_stop"
    assert detail["alert"]["status"] == "open"
    assert detail["evidence"] == []


def test_alert_acknowledge_is_idempotent(client, seeded, db_session):
    alert_id = db_session.scalar(select(Alert.id))

    first = client.post(f"/api/alerts/{alert_id}/acknowledge")
    second = client.post(f"/api/alerts/{alert_id}/acknowledge")

    assert first.status_code == 200
    assert first.json()["alert"]["status"] == "acknowledged"
    assert first.json()["alert"]["acknowledged_at"] is not None
    assert (
        second.json()["alert"]["acknowledged_at"]
        == first.json()["alert"]["acknowledged_at"]
    )


def test_telemetry_stride_accepts_the_dashboard_maximum(client, seeded):
    assert client.get(f"/api/videos/{VIDEO_ID}/telemetry?stride=120").status_code == 200
    assert client.get(f"/api/videos/{VIDEO_ID}/telemetry?stride=121").status_code == 422


def test_unknown_alert_is_404(client):
    assert client.post("/api/alerts/999999/acknowledge").status_code == 404


def test_evidence_path_cannot_escape_the_artifacts_directory(client):
    response = client.get("/api/evidence/../../../../etc/passwd")
    assert response.status_code == 404


def test_process_request_returns_202_with_a_pollable_job(client, seeded, db_session):
    response = client.post(
        f"/api/videos/{VIDEO_ID}/process",
        json={"start_frame": 0, "max_frames": 12, "inference_fps": 5},
    )

    assert response.status_code == 202
    body = response.json()
    assert body["job_id"].startswith("job_")
    assert body["status"] == "queued"
    stored = db_session.get(ProcessingJob, body["job_id"])
    assert stored is not None
    assert stored.config["max_frames"] == 12

    status_body = client.get(body["poll"]).json()
    assert status_body["job"]["job_id"] == body["job_id"]


def test_process_reuses_a_succeeded_job_with_the_same_config(client, seeded, db_session):
    first = client.post(
        f"/api/videos/{VIDEO_ID}/process", json={"max_frames": 12, "inference_fps": 5}
    ).json()
    db_session.get(ProcessingJob, first["job_id"]).status = "succeeded"
    db_session.flush()

    second = client.post(
        f"/api/videos/{VIDEO_ID}/process", json={"max_frames": 12, "inference_fps": 5}
    ).json()

    assert second["job_id"] == first["job_id"]
    assert second["created"] is False


def test_api_starts_without_pytorch():
    """The Vercel API image has no PyTorch, so importing the app must not need it."""
    code = "import sys; sys.modules.update(torch=None, ultralytics=None); import app.main"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=PROJECT_ROOT, check=False
    )
    assert result.returncode == 0, result.stderr
