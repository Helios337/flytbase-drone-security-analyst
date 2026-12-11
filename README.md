# FlytBase drone security analyst

An event-driven video and telemetry analyst for a drone that monitors one property.
It ingests a real recorded flight from the AirLock+ dataset with its real synchronized telemetry, detects and tracks vehicles on the original frames, evaluates deterministic security rules, stores evidence, and lets an operator query the result through an API, a dashboard and a grounded assistant.

Nothing in this repository demonstrates fake data.
Every detection, event and alert shown by the app comes from an actual processed video frame.

## What it does

- Reads the original MP4 and preserves real frame indices and presentation timestamps.
- Joins telemetry by the dataset's documented frame index and records every match as exact, drifted or unmatched.
- Detects vehicles and people with a pretrained VisDrone-tuned YOLO11s, then tracks them with ByteTrack.
- Evaluates deterministic, versioned rules: zone entry, zone dwell while slow, occupancy threshold, and a disabled person-presence rule.
- Stores detections, tracks, observations, events, alerts and evidence pointers in PostgreSQL.
- Exposes everything over FastAPI, renders it in Streamlit, and answers questions from stored rows only.
- Keeps provenance visible: interpolated telemetry stays labelled, unanalysed frames stay `not_processed`, and zones are marked as operator assumptions.

## Architecture at a glance

```
recorded MP4 + synchronized CSV
  -> ingestion (probe, decode, parse, align, replay plan)
  -> perception (YOLO11s VisDrone detector, ByteTrack)
  -> context (drone GPS, target GPS, per-frame status)
  -> rules (deterministic) -> events + alerts + evidence JPEGs
  -> PostgreSQL -> FastAPI -> Streamlit dashboard
                          -> grounded agent (read-only tools)
```

Details: `docs/ARCHITECTURE.md`.

## Requirements

- Python 3.11 or newer.
- PostgreSQL 16 running locally.
- `ffmpeg` and `ffprobe` on `PATH`.
- Optional: Docker and Docker Compose for the containerised demo.
- A GPU is not required; Apple MPS and CPU both work.

## Dataset setup

The prototype uses AirLock+ (`zhiyundeng/AirLock-WACV2026`, CC BY 4.0).
The files are not committed; download them once:

```
pip install huggingface_hub
hf download zhiyundeng/AirLock-WACV2026 --repo-type dataset --local-dir data/raw/airlock \
  uav-video/1080p/DJI_1002_1080p.mp4 \
  telemetry/synchronized/DJI_1002.csv \
  telemetry/uav/DJI_1002.csv \
  uav-video/calibration/dji_air2s_1080p.yaml
```

Model weights are also not committed:

```
hf download erbayat/yolov11s-visdrone --local-dir models/visdrone-yolo11s
```

Attribution and licence notes: `docs/DATASET_AUDIT.md`.

## Install

```
uv venv --python 3.12
uv pip install -e ".[dev]"
```

Create the database and the table schema:

```
createdb flytbase_analyst
cp .env.example .env      # edit if your paths or credentials differ
.venv/bin/alembic upgrade head
```

## Run

Register the dataset and process one job, in the foreground:

```
.venv/bin/python -m app.worker --register --submit --fps 5 --once
```

Or run the services separately:

```
.venv/bin/uvicorn app.main:app --reload --port 8000
.venv/bin/python -m app.worker
.venv/bin/streamlit run dashboard/Home.py
```

Then open `http://localhost:8501`.
The API is at `http://localhost:8000`, with interactive docs at `/docs`.

To queue a job over HTTP instead of the CLI:

```
curl -X POST http://localhost:8000/api/videos/vid_86ecfd79e1cd/process \
  -H 'content-type: application/json' \
  -d '{"inference_fps": 5}'
```

The response is `202 Accepted` with a job id; poll `/api/videos/{id}/status`.

### Docker Compose

```
docker compose up --build
```

This starts PostgreSQL, the API, the worker and the dashboard.
The dataset and weights are mounted read-only from the host, and container inference runs on CPU.

### Railway

The same image deploys to Railway as two services, `app` (API plus worker on a data volume) and `dashboard` (Streamlit).
First boot downloads the dataset and weights into the volume, verifies the video checksum, migrates the schema and queues the full processing run.
Exact variables and CLI commands: `docs/DEPLOYMENT.md`.

## Tests

```
.venv/bin/python -m pytest -q
```

Database tests use a throwaway `flytbase_analyst_test` database and roll back per test.
Real-data tests are labelled `realdata` and skip when the dataset is absent.

## API overview

| Endpoint | Purpose |
| --- | --- |
| `GET /api/health`, `GET /api/ready` | Liveness and database readiness |
| `POST /api/videos/register` | Register the configured dataset |
| `POST /api/videos/{id}/process` | Queue processing, `202` with job id |
| `GET /api/videos/{id}/status` | Job progress and counts |
| `GET /api/videos/{id}/frames` | Frames by time or index, with sync and inference status |
| `GET /api/videos/{id}/frames/{index}` | One frame with detections, tracks and telemetry |
| `GET /api/videos/{id}/telemetry` | Telemetry with provenance |
| `GET /api/videos/{id}/tracks`, `GET /api/tracks/{id}` | Tracks and observations |
| `GET /api/events`, `GET /api/events/{id}` | Events with rule, zone, alert and evidence |
| `GET /api/alerts`, `POST /api/alerts/{id}/acknowledge` | Alert review |
| `POST /api/agent/chat` | Grounded answer with citations |

## Configuration

All settings come from environment variables or `.env`; see `.env.example`.
The database URL, dataset paths, inference rate, detector weights, thresholds, tracker parameters and agent provider are all configurable.
Security rules and zones live in `app/security/rules.yaml` and are versioned in the database.

## Documentation

- `docs/ASSIGNMENT_REQUIREMENTS.md`: assignment requirements, the documented conflict with the brief, and requirement traceability.
- `docs/IMPLEMENTATION_PLAN.md`: phase plan and what was deferred.
- `docs/DATASET_AUDIT.md`: measured dataset facts, alignment validation and provenance.
- `docs/ARCHITECTURE.md`: modules, data flow, storage and boundaries.
- `docs/EXPERIMENTS.md`: detector comparison, sampling and measured results.
- `docs/LIMITATIONS.md`: what this data cannot support.
- `docs/REPORT_OUTLINE.md`: submission report and video checklist.
- `docs/DEPLOYMENT.md`: Railway services, volumes, variables and first-boot behaviour.

## Licence and attribution

AirLock+ is licensed CC BY 4.0.
Dataset attribution: "AirLock+ Dataset by Zhiyun Deng, Austin Case, and Luis Sentis, licensed under CC BY 4.0."

The detector weights are a VisDrone-tuned YOLO11s published by `erbayat` on Hugging Face under an MIT tag.
They were trained with the Ultralytics framework, whose code is AGPL-3.0.
Commercial use of these weights has not been legally reviewed and is not asserted as cleared.
