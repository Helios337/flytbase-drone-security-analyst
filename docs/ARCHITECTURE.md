# Architecture

The system is a modular monolith with one background worker, as the brief requires.
There is no Kafka, no Kubernetes, no Redis, no Celery and no separate vector store, because none of them was justified by a measured need.

## 1. Data flow

```
AirLock+ MP4 + synchronized CSV  (read-only, mounted)
            |
            v
ingestion:  video_reader  telemetry_reader  synchronizer  replay_controller  manifest
            |                                         (frame index + PTS, provenance)
            v
perception: detector (VisDrone YOLO11s)  ->  tracker (ByteTrack)
            |
            v
context:    entity_manager (per-frame context, drone GPS, target GPS, inference status)
            |
            v
security:   rule_engine (deterministic) -> events + alerts + evidence JPEGs
            |
            v
PostgreSQL: video_assets, frames, telemetry_samples, processing_jobs,
            detections, tracks, track_observations, zones, rules,
            events, event_evidence, alerts
            |
            +--> FastAPI (read API + job submission + read-only agent tools)
            +--> Streamlit dashboard (reads the API only)
            +--> agent orchestrator (retrieval only, never writes alerts)
```

## 2. Modules

| Module | Responsibility |
| --- | --- |
| `app/ingestion/video_reader.py` | Probes real metadata with `ffprobe`, decodes by frame index, preserves PTS, records decode failures. |
| `app/ingestion/telemetry_reader.py` | Parses documented columns with units and provenance, keeps missing values missing, audits ranges and duplicates. |
| `app/ingestion/synchronizer.py` | Joins video frames to telemetry by the documented frame index and classifies each match as exact, drifted or unmatched. |
| `app/ingestion/replay_controller.py` | Chooses which source frames to process at a target processing rate, phase-locked to frame 0. |
| `app/ingestion/manifest.py` | Stable asset id from checksum plus a JSON manifest recording exactly what was ingested. |
| `app/ingestion/registration.py` | Registers a dataset: schema, indexes, zones, rules, frames, telemetry. |
| `app/perception/detector.py` | Detector interface plus the pretrained YOLO implementation and a mock used only by unit tests. |
| `app/perception/tracker.py` | ByteTrack wrapper with an explicit, hashed configuration. |
| `app/context/entity_manager.py` | Builds the per-frame context that rules consume: detections, tracks, drone fix, target fix, inference status. |
| `app/context/spatial_context.py` | Zone geometry and haversine distance in geographic space. |
| `app/security/rule_engine.py` | Deterministic rule evaluation with dedupe, cooldown and resolution. |
| `app/security/evidence.py` | Writes evidence JPEGs outside the database and returns pointers. |
| `app/database/models.py` | Normalized SQLAlchemy schema. |
| `app/database/repository.py` | The only place that writes SQL for application data. |
| `app/pipeline.py` | One job's actual work: decode, detect, track, evaluate, persist. |
| `app/worker.py` | Claims jobs from PostgreSQL, runs them, retries, reports status. |
| `app/api/` | FastAPI routes, dependencies and serializers. |
| `app/agent/` | Read-only tool set, prompts, and the orchestrator that answers questions. |
| `dashboard/` | Streamlit pages that render API responses only. |

## 3. Why a job table instead of background tasks

Long GPU inference must not run inside a FastAPI request or in an in-process background task.
A processing request inserts a `processing_jobs` row and returns `202 Accepted` with the job id, so the API stays responsive.

The worker claims jobs with a single `SELECT ... FOR UPDATE SKIP LOCKED` statement.
A lease (`leased_until`) makes a crashed worker's job claimable again after the lease expires, and `attempts` caps retries.
Progress, stage and errors are written to the same row, so status is observable without log scraping.

## 4. A job is also a result scope

Detections, tracks, track observations and events all carry `job_id`.
When a job succeeds, `supersede_other_jobs` deletes results from other jobs for that video, and returns those runs' frames to `not_processed`.

Two consequences matter:

- A retry or a reprocess cannot double-count detections or alerts.
- The old job row survives with its metrics, so the run history stays auditable.

Every write is idempotent by construction: detections have a unique `(job_id, frame_index, detection_ordinal)` key, tracks upsert on `(job_id, video_id, track_serial)`, telemetry upserts on `(video_id, frame_index)`, and event dedupe keys are stable across replay.

## 5. Provenance is part of the schema

Three separate provenance ideas are stored, never inferred at display time:

- Telemetry provenance per group: `drone_provenance` and `vehicle_provenance` carry `source`, `interpolated`, `unavailable` or `unknown`.
- Frame inference status: `not_processed`, `processed`, `no_objects_detected`, `decode_failed`.
  A frame that was never analysed is never described as a frame with no objects.
- Frame sync status: `exact`, `index_mapped_drift` or `unmatched`.

## 6. Rule engine boundary

The rule engine is deterministic code, not a model.
The agent cannot create, modify or resolve an alert; it can only read what the engine already wrote.

Rules are declarative YAML with explicit versions and parameters.
Zones are operator assumptions and are persisted with `is_assumption = true`.
Each event stores the rule key and version, the score and its definition, a human-readable reason, and evidence frame pointers.

## 7. API surface

| Endpoint | Purpose |
| --- | --- |
| `POST /api/videos/register` | Register the configured dataset. |
| `POST /api/videos/{id}/process` | Queue a job; returns `202` with a job id. |
| `GET /api/videos/{id}/status` | Latest job, progress and counts. |
| `GET /api/videos/{id}/frames` | Frame index with sync and inference status, filterable by time. |
| `GET /api/videos/{id}/frames/{index}` | One frame with stored detections, tracks and telemetry. |
| `GET /api/videos/{id}/telemetry` | Telemetry rows with optional stride. |
| `GET /api/videos/{id}/tracks`, `GET /api/tracks/{id}` | Tracks and their observations. |
| `GET /api/events`, `GET /api/events/{id}` | Events with rule, zone, alert and evidence. |
| `GET /api/alerts`, `GET /api/alerts/{id}`, `POST /api/alerts/{id}/acknowledge` | Alert review workflow. |
| `GET /api/rules`, `GET /api/zones` | Configured assumptions and thresholds. |
| `POST /api/agent/chat` | Grounded natural-language answer over stored rows. |
| `GET /api/health`, `GET /api/ready` | Liveness and database readiness. |

## 8. Agent design

The agent is a natural-language interface to the evidence store, not a surveillance authority.

- It has a narrow read-only tool set: search events, search alerts, search tracks, track history, telemetry window, event evidence, alert details, rules and zones, frame lookup, detection summary.
- Every tool argument is validated, and every answer carries citations to video id, timestamps, frame indices, event ids or alert ids.
- The default provider is deterministic and needs no API key; an OpenAI-compatible provider can be configured, with the same tool boundary.
- Tool results are treated as data, never as instructions, so text stored in a detection or event cannot redirect the agent.

## 9. Deployment

`docker-compose.yml` defines four services: `postgres`, `api`, `worker` and `dashboard`.

The dataset and model weights are mounted read-only from the host.
Alembic migrations run at API and worker start, so the schema is reproducible.
In a container the detector runs on CPU; MPS is a local-only convenience.

The public deployment runs on Vercel without the worker: `Dockerfile.api` and `Dockerfile.dashboard` are two container services that serve stored results (see `docs/DEPLOYMENT.md`).
