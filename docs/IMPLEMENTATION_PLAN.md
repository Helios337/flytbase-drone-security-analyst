# Implementation plan

The brief's priority order was: audit real data first, then a working vertical slice, then security and query layers, then the demo surface, then polish.
This document records that plan and the state reached.

## Phase 0: Requirements and data audit

- Read the assignment PDF and the master brief, and documented their conflict in `docs/ASSIGNMENT_REQUIREMENTS.md`.
- Confirmed the resolution: real recorded data in every module, master-brief stack, PDF submission links handled outside the code tree.
- Audited the AirLock+ files and recorded measured metadata, alignment quality and provenance in `docs/DATASET_AUDIT.md`.
- Selected `DJI_1002` because it is the lowest-altitude flight, so objects are largest.

Status: done.

## Phase 1: Real-data vertical slice

- Video probe and frame decoding with real metadata and preserved timestamps.
- Telemetry parsing with schema, units, ranges and provenance.
- Frame-index synchronization with validation, drift classification and unmatched reporting.
- Replay sampling at a configurable inference rate, phase-locked so reruns pick the same frames.
- Manifest with checksum-derived stable video id.
- Unit tests for each of these, plus real-data tests that assert the measured facts.

Status: done, verified against the 659 MB source video and the 23,370-row CSV.

## Phase 2: Perception and persistence

- Switched the detector from COCO YOLO11s to a VisDrone-tuned YOLO11s after measuring that COCO detects almost nothing on nadir footage.
- ByteTrack tracking with an explicit configuration hash.
- PostgreSQL schema and Alembic migration covering every entity the brief lists.
- Repository layer with upserts, job claiming and result-scoped writes.
- Pipeline that ties a job to decode, detect, track, evaluate and persist.

Status: done, run end to end on real frames.

## Phase 3: Security layer

- Deterministic rule engine with entry, dwell, occupancy and class-presence rule types.
- Two geographic zones derived from measured vehicle stops and labelled as operator assumptions.
- Evidence writer that stores JPEG pointers, not BLOBs.
- Event lifecycle with dedupe keys, cooldown and resolution.
- Alerts created by the engine only.

Status: done, validated on the full clip.

## Phase 4: API, worker and agent

- FastAPI read API and `202` job submission.
- PostgreSQL-backed worker with leases, retries and progress.
- Read-only agent tools, deterministic provider, optional OpenAI-compatible provider.

Status: done.

## Phase 5: Dashboard and deployment

- Streamlit overview, video explorer, telemetry, events and alerts, and assistant pages, rendering only stored values.
- Docker Compose for API, worker, PostgreSQL and dashboard.
- Project docs, environment template and gitignore.

Status: done.

## Deliberately deferred

- Fine-tuning, because no labelled real frames exist for this footage and a baseline had to come first.
- BoT-SORT comparison, because it was not needed to prove the pipeline.
- Tiled inference, because measurement showed tiling did not fix the detection gap.
- Georeferencing detections, because no validated camera pose and terrain model are available.
- Multi-video scale-out, because one sequence was enough to prove the workflow and the brief asks for verified depth over breadth.
- Live RTSP ingestion, because the brief specifies replayed recorded footage.
