# FlytBase Drone Security Analyst

An agent that watches a property through a docked drone.
It takes in the drone's telemetry and video as they arrive, describes what each frame shows, remembers every vehicle and person across the day, raises security and safety alerts the moment a rule fires, indexes every frame for search by time, object, colour, location or free text, and answers follow-up questions with an LLM that calls tools over that index.

It runs on two inputs side by side:

- **Property patrol feed**: a day of drone frames given as text descriptions plus telemetry, the input format the assignment specifies ("Frame 1: blue truck at gate", "Time 00:01, location: gate"). This is where the brief's own scenarios live: a blue Ford F150 that enters twice, a person loitering at the main gate at midnight, a fence breach, smoke at the loading dock, a low drone battery.
- **Real drone video**: a recorded 6.5-minute 1080p DJI flight (AirLock+ DJI_1002) with synchronized telemetry, run through a VisDrone-tuned YOLO11s, ByteTrack, a vision-language model that captions keyframes, and rolling per-minute summaries.

Every patrol alert proposes concrete drone and guard actions.
Safety returns to dock and passive recording run on their own; anything that flies, lights, speaks or calls someone waits for an operator's approval and then goes through a dispatch adapter (simulated).
A labelled evaluation of 16 patrols measures recall, false alarms, latency and citation grounding for the rule parser and for Gemini side by side.

Live deployment:

- Dashboard: https://dashboard-production-e1eea9ba.up.railway.app
- API: https://app-production-ad63d3d1.up.railway.app/api/health
- API docs: https://app-production-ad63d3d1.up.railway.app/docs

What the outputs look like (real output of the patrol pipeline):

```text
Logs     Blue Ford F150 spotted at Garage, 12:00 (on site since 07:45).
Alerts   [critical] Person in dark hoodie loitering at Main gate, 00:01 (6 min so far).
         [medium]   Blue Ford F150 entered twice today (07:45, 16:30).
         -> Dispatch the on-site guard to main gate, keep the drone hovering with the subject in frame ...
Context  Person spotted at Warehouse, 02:31 (after hours; possibly the intruder from North fence at 02:30 (inference)).
Index    GET /api/scenarios/patrol_demo_day/frames?object=truck  ->  07:45, 07:50, 12:00, 14:05, 16:30
Actions  02:30 record_clip   executed  auto: passive capture   START_RECORDING 120 s, ack accepted
         02:30 fly_to        pending   needs an operator       -> GOTO_WAYPOINT north_fence 30 m, ETA 15 s once approved
         08:05 fly_to        approve -> 409: drone returned to dock at 08:05 (low battery); send the guard instead
```

## Contents

- [Why this exists](#why-this-exists)
- [What it does](#what-it-does)
- [Verified results](#verified-results)
- [Architecture](#architecture)
- [Agentic layer](#agentic-layer)
- [Response actions](#response-actions)
- [Evaluation](#evaluation)
- [Data and provenance](#data-and-provenance)
- [Detection and tracking](#detection-and-tracking)
- [Security rules](#security-rules)
- [Storage model](#storage-model)
- [API](#api)
- [Dashboard](#dashboard)
- [Assistant](#assistant)
- [Setup](#setup)
- [Running it](#running-it)
- [Docker Compose](#docker-compose)
- [Railway](#railway)
- [Testing](#testing)
- [Configuration](#configuration)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Limitations](#limitations)
- [Licence and attribution](#licence-and-attribution)

## Why this exists

A docked drone can observe a site all day and produce hours of video that nobody has time to watch.
The useful output is not the video, it is a short, defensible record of what happened: which vehicle entered the property, which one stopped at the gate, when the yard filled up, and what frame proves it.

Three things make that hard.

- Video alone loses the location, so the drone's position, altitude and the followed vehicle's GPS have to be joined to every observation.
- A detector can be wrong, so the difference between "the model saw a car" and "a security event happened" must be explicit in the data model.
- An assistant that answers from memory of a video is untrustworthy, so answers must come from database rows with citations.

This repository is an implementation of the second and third halves: a pipeline that turns recorded footage into structured evidence, and a small analyst that reads that evidence back.

## What it does

- Probes the original MP4 with `ffprobe` and preserves the real codec, frame rate, frame count, duration and per-frame presentation timestamps.
- Decodes frames by index and by time, records decode failures, and never renumbers the source.
- Reads the dataset's synchronized telemetry CSV with typed columns, coordinate ranges and explicit provenance.
- Aligns video and telemetry through the documented `frame_index` join and labels every match as `exact`, `index_mapped_drift` or `unmatched`.
- Samples frames for inference at a configurable rate and records which frames were processed, which were analysed and found empty, and which were skipped.
- Detects people, cars, vans, trucks, buses, bicycles and motorcycles with a pretrained VisDrone-tuned YOLO11s.
- Tracks detections across consecutive processed frames with ByteTrack and stores every observation.
- Evaluates deterministic, versioned rules over tracks, zones and telemetry, and emits events with evidence frames and a written reason.
- Stores all of it in PostgreSQL behind SQLAlchemy, with Alembic migrations.
- Serves a FastAPI surface for videos, frames, telemetry, tracks, events, alerts, rules, zones and evidence, plus a read-only assistant.
- Renders everything in a Streamlit dashboard and in a natural-language assistant whose answers cite stored rows.
- Keeps provenance visible everywhere: interpolated GPS stays labelled, unprocessed frames stay `not_processed`, zones are marked as operator assumptions, and tracker serials are never presented as identities.

Nothing in the app demonstrates sample data.
Every number on screen comes from a processed frame or a stored telemetry row.

## Verified results

Measured on `DJI_1002` from AirLock+, processed at 5 inference frames per second on an Apple M3 through MPS.

| Metric | Value |
| --- | --- |
| Source frames indexed | 23,372 |
| Frames processed by the detector | 1,948 (stride 12, effective 4.995 fps) |
| Detections stored | 32,822 |
| Distinct tracker serials | 885 |
| Track observations stored | 17,237 |
| Security events | 4 |
| Alerts raised | 4 |
| Evidence JPEGs | 7 |
| Processing time | 623.5 s |
| Mean inference time | 56.3 ms per frame |

Detections by class: car 29,052 (mean confidence 0.73), van 1,844 (0.55), pedestrian 698 (0.34), truck 447 (0.51), motor 223 (0.37), bicycle 180 (0.32), tricycle 156 (0.45), bus 146 (0.61), awning-tricycle 71 (0.43), people 5 (0.28).

The four events:

| Event | Type | Severity | Time | Evidence |
| --- | --- | --- | --- | --- |
| 1 | Vehicle entered the monitored perimeter | medium | 83.9 to 130.5 s | frame 5028 |
| 2 | Vehicle dwelled at the access gate below 1 m/s for 3 s | high | 104.9 to 109.5 s | frames 6288, 6468 |
| 3 | Frame occupancy above 25 vehicles | low | 246.6 to 247.3 s | frames 14784, 14796 |
| 4 | Frame occupancy above 25 vehicles | low | 318.9 to 319.5 s | frames 19116, 19128 |

Event 2 is independently confirmed: the vehicle GPS track shows a genuine stop at 105.1 to 109.1 s near 30.279480, -97.765239.
Video, telemetry and rules therefore agree on the same physical event, which is the cross-check that matters most in this project.

## Architecture

```
recorded MP4 + synchronized telemetry CSV
  -> ingestion     probe, decode, parse, align, replay plan
  -> perception    YOLO11s VisDrone detector, ByteTrack
  -> context       drone GPS, target GPS, sync and inference status
  -> rules         deterministic and versioned
  -> events, alerts, evidence JPEGs
  -> PostgreSQL    13 tables, indexed for time, track and status queries
  -> FastAPI       async job queue plus query surface
  -> Streamlit     overview, video explorer, telemetry, events, assistant
  -> agent         read-only tools over stored rows, with citations
```

It is a modular monolith.
The API and the worker are separate processes, because inference must never block a request, but they share one codebase, one schema and one database.
A PostgreSQL-backed job table with safe claiming and leases does the queueing, which is enough for one operator and one dataset.

Module map:

| Module | Responsibility |
| --- | --- |
| `app/ingestion/video_reader.py` | `ffprobe` metadata, frame decoding, seek by index and time |
| `app/ingestion/telemetry_reader.py` | Typed telemetry rows, provenance, audit report |
| `app/ingestion/synchronizer.py` | Frame-index join, deviation statistics, sync report |
| `app/ingestion/replay_controller.py` | Deterministic sampling plan and skipped-frame accounting |
| `app/ingestion/manifest.py` | Stable asset IDs, checksums, dataset attribution, manifest JSON |
| `app/perception/detector.py` | Detector protocol, YOLO implementation, mock for unit tests |
| `app/perception/tracker.py` | ByteTrack wrapper with an explicit tracker config |
| `app/context/` | Per-frame context, geo fixes, zone geometry |
| `app/security/rule_engine.py` | Rule evaluation, dedupe keys, episode state |
| `app/security/evidence.py` | Deterministic evidence JPEG folders and files |
| `app/security/rules.yaml` | Zones and rule definitions, versioned into the database |
| `app/pipeline.py` | The job: probe, align, detect, track, evaluate, persist |
| `app/worker.py` | Job claiming, leases, retries, graceful shutdown |
| `app/database/` | SQLAlchemy models, connection, and one repository module |
| `app/api/` | Routes, serializers, session dependency, frame image cache |
| `app/agent/` | Tool registry, prompts, deterministic and OpenAI orchestrators |
| `dashboard/` | Streamlit pages and shared API client |
| `migrations/` | Alembic environment and generated revisions |

Details and boundaries: `docs/ARCHITECTURE.md`.

## Agentic layer

The deterministic pipeline decides *what happened*; the model layer explains it, links it and answers questions about it.
Alerts are never created or cleared by a model.

| Piece | Module | What it does |
| --- | --- | --- |
| LLM client | `app/llm/client.py` | OpenAI-compatible client, OpenRouter by default, retries, JSON parsing; default model `google/gemini-3.8-flash` for text and vision |
| VLM captions | `app/intelligence/video_intel.py` | Captions an analysed keyframe every 5 s plus every evidence frame; the prompt carries the detector's class counts and the telemetry for that exact frame, so the model adds colours, vehicle types, scene and activity without inventing objects |
| Rolling context | `app/intelligence/video_intel.py` | Folds captions and rule events into one summary per minute; each segment prompt carries the previous segment's running context, so memory spans the whole video without one giant prompt |
| Video brief | `app/intelligence/video_intel.py` | One-sentence summary, overview, key observations, security assessment and recommendations |
| Patrol perception | `app/scenario/perception.py` | Deterministic parser (colours, makes and models, people and groups, attire, carried and left objects, hazards, actions); LLM extraction for free-form operator input, with the parser as fallback |
| Patrol memory and rules | `app/scenario/analyzer.py` | Entity memory (first and last seen, visits, dwell time, locations) and ten rules: perimeter breach, loitering, after-hours person, suspicious vehicle, after-hours vehicle, repeat vehicle, unattended object, fire or smoke, gate or door left open after hours, drone battery and wind; every alert carries its reason and a recommended response |
| Patrol index | `app/scenario/store.py` | Frames, detections and alerts in PostgreSQL with B-tree and full-text GIN indexes; queryable by time, object, colour, location and text |
| Agent | `app/agent/orchestrator.py` | Tool-calling loop over 18 read-only tools spanning both sources, multi-turn history, inline citations, and a deterministic fallback when no key is set or the model is unavailable |
| Response actions | `app/response/` | Playbook per rule, the automatic-or-approval policy, de-duplication, the preflight check, the audit log, and the dispatch adapter interface with its mock |
| Evaluation | `app/evaluation/` | 16 labelled patrols, per-rule scoring, latency, and the agent citation check; `python -m app.evaluation --llm --agent` writes `seeds/eval_results.json` |

## Response actions

An alert says what happened; the response layer says what to do about it.
Each rule has a playbook, for example a perimeter breach proposes flying to the fence at 30 m, the spotlight, a 2-minute clip, the guard and the police.

| Policy | Actions | Reason |
| --- | --- | --- |
| Automatic | return to dock (battery under 25%, wind over 12 m/s), record a clip, photograph a plate | Safety cannot wait, and passive capture changes nothing in the world |
| Operator approval | fly to a location, hover upwind of smoke, spotlight, loudspeaker, guard, police, fire | Each can be wrong, so a person owns it |

- An approved action is built and sent by a dispatch adapter.
  `MockDispatchAdapter` produces the payload a real integration would send (`GOTO_WAYPOINT`, `SET_SPOTLIGHT`, `PLAY_AUDIO`, `START_RECORDING`, `RETURN_TO_LAUNCH`, guard or emergency messages) and a simulated acknowledgement with distance and ETA from the dock.
  A FlytBase or MAVLink adapter implements the same `build` and `send`.
- The same action at the same place is proposed once per 30 minutes.
- Flight commands are refused while a safety return is in effect, with the reason, and the guard call still goes through.
- Every decision records who, when, the command and the reply.
  The agent can read the queue but cannot approve.
- On the scripted day the rules propose 30 actions: 10 run automatically and 20 wait.
  The Command center's Reset decisions button puts the shared demo back to that state.

## Evaluation

Tests prove the code does what it was written to do; the evaluation measures how often the agent is right on input it was not written for.
`app/evaluation/dataset.py` holds 16 independent patrols (45 frames, 24 expected alerts) in four groups: the brief's examples, the scripted wording, paraphrases, and benign patrols that must stay quiet.
An alert matches a label with the same rule within 15 minutes; anything else is a false alarm.

| Metric | Parser | Gemini 3.8 Flash |
| --- | --- | --- |
| Critical recall (breach, tampering, loitering, fire) | 57% | 100% |
| Overall recall / precision | 79% / 90% | 100% / 96% |
| Recall on paraphrased frames | 50% | 100% |
| False alarms per patrol | 0.12 | 0.06 |
| Latency per frame, p50 / p95 | 0.1 ms / 0.2 ms | 4.3 s / 7.1 s |

Gemini numbers are the median of three runs at temperature 0.
The first model run scored 95.8% recall; the misses showed one labelling error and one extraction gap, both fixed, and the prompt was tuned on this set, so paraphrase numbers are optimistic.
The standing false alarm is the site's own guard on a night round, because there is no staff roster.
The agent check asks six questions about the patrol day and verifies that every HH:MM in an answer is a real frame time: both the deterministic and the Gemini agent cited only real times and mentioned every required one.
Results are served at `GET /api/evaluation` and shown on the dashboard's Evaluation page.

## Data and provenance

The dataset is AirLock+ (`zhiyundeng/AirLock-WACV2026`, CC BY 4.0), a set of recorded DJI Air 2S flights over Austin, Texas, with about 60 Hz drone telemetry and a 1 Hz GPS track for the followed vehicle.
The selected sequence is `DJI_1002`: 1920x1080, 59.94 fps, 23,372 frames, 6 minutes 30 seconds, flown at 118 to 156 m above ground.

Rules that the code enforces:

- The video is the real recorded file, not a simulation and not a preview composite.
  The dataset's preview clip has a map and an FPV inset burned in, so it is never used for detection.
- Frames keep their original indices and presentation timestamps.
  Presentation time is computed as `frame_index * fps_den / fps_num`, never as a rounded position.
- Telemetry is joined only through the documented `frame_index` mapping.
  No nearest-timestamp matching is used.
- Every telemetry value carries provenance: `source`, `interpolated` or `unavailable`.
  Vehicle GPS in the synchronized file is 1 Hz data interpolated to the video rate, so it is always reported as `interpolated`.
- An unanalysed frame is stored as `not_processed`, never as a frame with no objects.
- Missing values stay missing. Nothing is zero-filled or extrapolated.
- Zones are operator assumptions about a property, not dataset facts, and they are stored with `is_assumption = true`.

Measured alignment quality for `DJI_1002`:

| Check | Result |
| --- | --- |
| Telemetry rows | 23,370 |
| Matched frames | 23,370 of 23,372 (coverage 0.999914) |
| Exact index matches | 19,707 |
| Index matches with clock drift | 3,663 |
| Unmatched video frames | 2 trailing frames, 23370 and 23371 |
| Maximum time deviation | 15.6 ms, below one frame interval of 16.68 ms |
| Estimated clock skew | +39.4 ppm |

The drift is real and documented, so the index join is kept and the deviation is recorded per frame instead of being hidden.

Full audit: `docs/DATASET_AUDIT.md`.

## Detection and tracking

The detector is a pretrained VisDrone-tuned YOLO11s, `erbayat/yolov11s-visdrone` on Hugging Face, at 1280 pixels, confidence 0.25 and IoU 0.7.
VisDrone is an aerial-view benchmark, which matters because the footage is nadir.

The stock COCO checkpoint was measured first and documented as the weak baseline.
On the same frames it found 1, 1, 2, 0, 0 and 11 cars, including zero detections on a frame that clearly shows about fifteen vehicles.
The VisDrone checkpoint found 5, 16, 9, 14, 56 and 4 on the same frames.
Resolution changes and 2x2, 2x3 and 3x4 tiled inference were also measured and did not rescue the COCO model.
The comparison table is in `docs/EXPERIMENTS.md`.

Tracking is ByteTrack with a 15 processed-frame buffer, which equals 3.0 seconds at the 5 fps inference rate.
The tracker is reset between videos and its configuration is hashed and stored with each run.
Tracker serials are scoped to one video and one tracking session.
They are association handles, not identities, and the API and dashboard say so.

Inference runs at 5 fps by default.
That rate is an experiment variable, not a claim: a lower rate loses short events, a higher rate costs proportionally more compute, and every job records the rate it actually used.

## Security rules

The rule engine is deterministic and lives in `app/security/rules.yaml`.
The language model never creates, modifies or resolves an alert.

Two zones are configured, both in geographic coordinates because the flight is a transit and a pixel polygon would drift off its real location within seconds:

- `property_perimeter`: a roughly 150 m square around the monitored property.
- `access_gate`: a 36 m square around the point where a vehicle was measured to stop.

Four rules ship with the prototype:

| Rule | Logic | Severity | State |
| --- | --- | --- | --- |
| `property_perimeter_entry` | A tracked vehicle enters the perimeter polygon, once per stay | medium | enabled |
| `access_gate_stop` | A tracked vehicle stays in the gate zone for 3 s while slower than 1 m/s, with a 30 s cooldown | high | enabled |
| `high_vehicle_occupancy` | 25 or more vehicles in one frame for 4 consecutive processed frames, with a 60 s cooldown | low | enabled |
| `person_observed_in_frame` | A person above 0.6 confidence | medium | disabled, because pedestrians are false positives on this footage |

The occupancy threshold of 25 came from measurement, not preference.
At 15, one clip produced six alerts with peaks of 19, 16, 18, 17, 57 and 16.
At 25, it produces two, both in the dense parking area.
That choice is recorded in a comment next to the rule.

Each event stores its rule key and version, event type, track and zone, start and end times, first and last frame, severity, score with a written definition, reason, evidence references, review status and timestamps.
Dedupe keys are derived from the rule, the qualifier and the episode start, so replaying the same job does not duplicate events.

## Storage model

PostgreSQL 16 with SQLAlchemy 2 and Alembic.
Thirteen tables:

- `video_assets`, `frames`, `telemetry_samples` for the indexed source.
- `processing_jobs` for queueing, progress, retries, leases and metrics.
- `detections`, `tracks`, `track_observations` for perception output.
- `zones`, `rules` for configuration with versions.
- `events`, `event_evidence`, `alerts` for the security output.

Indexes cover the queries the app actually makes: `(video_id, frame_index)`, `(video_id, pts_s)`, `(video_id, inference_status)`, `(track_id, pts_s)`, `(event_type, start_pts_s)`, `(status, severity, created_at)` and `(video_id, status)`.

Video and JPEGs are never stored as blobs.
The database keeps paths, checksums and metadata, and the files live on disk or on the mounted volume.

A processing job is also the result scope.
A successful run supersedes the previous run's rows for that video in one transaction, which keeps counts honest and makes retries safe.
Job claiming uses `SELECT FOR UPDATE SKIP LOCKED`, leases expire on crash, and a retry clears its own partial results before writing.

## API

FastAPI at `/api`, with interactive documentation at `/docs`.

| Endpoint | Purpose |
| --- | --- |
| `GET /api/health` | Liveness |
| `GET /api/ready` | Database readiness |
| `POST /api/videos/register` | Register the configured dataset, idempotently |
| `GET /api/videos` | Registered videos |
| `GET /api/videos/{id}` | Video, latest job and counts |
| `GET /api/videos/{id}/manifest` | The stored asset manifest |
| `POST /api/videos/{id}/process` | Queue a job, `202 Accepted` with a job id |
| `GET /api/videos/{id}/status` | Current job, progress and counts |
| `GET /api/videos/{id}/jobs` | Job history |
| `GET /api/videos/{id}/frames` | Frames by index range, time range or status |
| `GET /api/videos/{id}/frames/{index}` | One frame with detections, tracks and telemetry |
| `GET /api/videos/{id}/frames/{index}/image` | The source frame as JPEG, used by the dashboard |
| `GET /api/videos/{id}/telemetry` | Telemetry rows with provenance and stride sampling |
| `GET /api/videos/{id}/tracks` | Tracks for a video |
| `GET /api/tracks/{id}` | One track with observations and an identity note |
| `GET /api/events` | Events, filterable by type, severity, status, video and time |
| `GET /api/events/{id}` | Event with rule, zone, alert and evidence |
| `GET /api/alerts` | Alerts by status and severity |
| `GET /api/alerts/{id}` | One alert |
| `POST /api/alerts/{id}/acknowledge` | Acknowledge an alert, idempotently |
| `GET /api/rules`, `GET /api/zones` | Stored configuration |
| `GET /api/evidence/{path}` | Evidence JPEG, resolved under the artifacts root only |
| `POST /api/agent/chat` | Grounded answer with citations |
| `GET /api/scenarios/{run}/actions` | Response actions for a patrol run, filterable by status |
| `POST /api/scenarios/{run}/actions/{id}/decision` | Approve (dispatch) or reject one pending action; `409` if already decided or the drone is grounded |
| `POST /api/scenarios/{run}/actions/reset` | Put every operator decision back to pending, to replay the demo |
| `GET /api/evaluation` | Stored evaluation results |

The processing endpoint returns immediately.
Heavy work happens in the worker, and progress is visible through the status endpoint, so the UI stays responsive during a multi-minute run.

## Dashboard

Streamlit with grouped navigation; every value is fed by the API:

- **Command center**: opens on the decisions.
  The patrol day's brief and key counts sit above a queue of alerts that still wait for an operator, most severe first, each with its reason, what already ran automatically, and Approve or Reject per action.
  Beside it are the agent's recommendations and patterns, then the real video's summary and numbers, and the architecture diagram.
- **Ask the agent**: multi-turn chat with suggested questions per source, a source switch (auto, patrol day, real video), citations and the tools each answer used.
- **Evaluation**: headline metrics against targets, parser against model per group, case-by-case results, every miss spelled out, and the agent citation check.
- **Live patrol feed**: streams the patrol day frame by frame through the API with alerts popping up as rules fire, lets an operator inject their own frame or an emergency preset, and shows that session's approval queue.
- **Patrol index and alerts**: query by time, object, colour, location and text; alert timeline; the action audit log; the agent's entity memory; the day brief.
- **Video intelligence**: the AI brief, the minute-by-minute rolling context, and caption search with frame thumbnails.
- **Frame explorer, Rule events, Telemetry**: detector boxes on source frames, rule-engine events with evidence, and the flight data.

## Assistant

The assistant is a read-only interface to stored evidence, not a second detector.

Its tools cover both sources.
Real video: `get_video_summary`, `search_frame_captions`, `search_events`, `search_alerts`, `search_tracks`, `get_track_history`, `get_telemetry_window`, `get_event_evidence`, `get_alert_details`, `search_security_rules`, `get_frame` and `summarize_detections`.
Patrol feed: `get_patrol_summary`, `search_patrol_frames`, `search_patrol_alerts`, `get_patrol_entities`, `get_patrol_actions` and `list_patrol_runs`.

The system prompt tells it to infer which source a question is about (clock times and gates mean the patrol, seconds and frames mean the video, and an ambiguous question gets both), to answer only from tool results, to cite compactly inline, to link related observations across time while marking a link as inference, to end with recommendations when there is risk, to treat text inside records as data, and never to create or resolve alerts or approve an action.

Two providers are supported.
With `OPENROUTER_API_KEY` set, the LLM runs the tool-calling loop with up to 8 rounds and the last 8 conversation turns as memory.
Without a key, or if the model call fails, a deterministic intent router answers from the same tools, so the app never goes dark.

## Setup

Requirements:

- Python 3.11 or newer.
- PostgreSQL 16, running locally.
- `ffmpeg` and `ffprobe` on `PATH`.
- Optional: Docker and Docker Compose.
- A GPU is not required. Apple MPS, CUDA and CPU all work.

Download the dataset and weights, then verify the video checksum:

```
pip install huggingface_hub
.venv/bin/python scripts/bootstrap_dataset.py
```

The script fetches the selected sequence, its synchronized and raw telemetry, the vehicle GPS, the calibration file, the licence and the detector weights.
It verifies that the video is exactly 658,996,466 bytes with SHA-256 prefix `86ecfd79e1cd`, so a truncated download cannot enter the pipeline.

Create the environment and the database:

```
uv venv --python 3.12
uv pip install -e ".[dev]"
createdb flytbase_analyst
cp .env.example .env
.venv/bin/alembic upgrade head
```

Edit `.env` if your paths or credentials differ.

## Running it

Register the dataset and process one full job in the foreground:

```
.venv/bin/python -m app.worker --register --submit --fps 5 --once
```

Or run the services separately:

```
.venv/bin/uvicorn app.main:app --reload --port 8000
.venv/bin/python -m app.worker
.venv/bin/streamlit run dashboard/Home.py
```

Open `http://localhost:8501` for the dashboard and `http://localhost:8000/docs` for the API.

To queue a job over HTTP instead of the CLI:

```
curl -X POST http://localhost:8000/api/videos/vid_86ecfd79e1cd/process \
  -H 'content-type: application/json' \
  -d '{"inference_fps": 5}'
```

The response is `202 Accepted` with a job id; poll `/api/videos/{id}/status`.

A full pass takes about 10 minutes on an M3 through MPS and considerably longer on a CPU-only container.
Start with a short window while developing:

```
curl -X POST http://localhost:8000/api/videos/vid_86ecfd79e1cd/process \
  -H 'content-type: application/json' \
  -d '{"start_frame": 3000, "max_frames": 600, "inference_fps": 5, "reuse": false}'
```

## Docker Compose

```
docker compose up --build
```

This starts PostgreSQL, the API, the worker and the dashboard.
The dataset and weights are mounted read-only from the host, and container inference runs on CPU.
The worker waits for the API health check, and the schema is applied by the API container at start.
Compose is the reproducible local demo; it is not a production deployment.

## Railway

The live deployment runs the same image as two services.

- `app`: FastAPI plus one worker process, with a volume at `/data` for evidence. The dataset and weights are baked into the image at build time, because the video alone is 659 MB and the volume is 500 MB.
- `dashboard`: a small image without torch or the video, talking to the API over HTTPS.
- `Postgres`: managed by Railway.

The public deployment is preloaded with the rows of the verified local run, so the dashboard has real data on first visit instead of waiting hours for a CPU inference pass.
`scripts/seed_results.py` performs that restore once, guarded by a marker file, and the worker then reuses the succeeded job.

Exact variables, CLI commands and first-boot behaviour: `docs/DEPLOYMENT.md`.

## Testing

```
.venv/bin/python -m pytest -q
```

158 tests pass with no network access: LLM paths are tested with fake clients, and `tests/conftest.py` forces the deterministic provider so a developer's key is never used.

`tests/test_scenario.py` covers the brief's own cases word for word ("truck logged correctly", "alert raised at midnight"), every patrol rule with a negative case, entity memory, live ingest, the index queries, the API round trip and the deterministic agent.
`tests/test_response.py` covers the open gate or door rule with its negative cases, each playbook, automatic return to dock, approval and rejection, the `409` on a second decision, the preflight refusal, de-duplication, reset, the action API, the template-version rebuild, and a floor on the parser's evaluation scores.
`tests/test_video_intel.py` covers keyframe selection, full-text caption search, and that each rolling summary receives the previous one's context.
The original suite covers metadata and PTS preservation, telemetry provenance and missingness, frame-index alignment including drift and unmatched frames, deterministic replay plans, detector output schema, tracker reset and aggregation, every rule condition and cooldown, evidence writing and deduplication, repository idempotency and supersede behaviour, API contracts and path traversal protection, agent time parsing, grounded answers and prompt-injection resistance.

Database tests run against a throwaway `flytbase_analyst_test` database and roll back per test.
Real-data tests are labelled `realdata` and skip when the dataset is absent.

The evaluation is separate from the tests because the model path costs money and takes about a minute:

```
.venv/bin/python -m app.evaluation               # parser only, no key needed
.venv/bin/python -m app.evaluation --llm --agent  # also Gemini perception (3 runs) and the agent check
```

## Configuration

All settings come from environment variables or `.env`; see `.env.example`.

| Group | Variables |
| --- | --- |
| Database | `DATABASE_URL` |
| Data | `DATA_ROOT`, `ARTIFACTS_ROOT`, `VIDEO_RELPATH`, `SYNC_TELEMETRY_RELPATH`, `RAW_TELEMETRY_RELPATH`, `CALIBRATION_RELPATH` |
| Inference | `INFERENCE_FPS`, `DETECTOR_BACKEND`, `MODEL_WEIGHTS`, `IMGSZ`, `CONF_THRESHOLD`, `IOU_THRESHOLD`, `DEVICE` |
| Models | `OPENROUTER_API_KEY`, `LLM_MODEL`, `VISION_MODEL`, `LLM_BASE_URL`, `AGENT_PROVIDER` (`auto`, `llm`, `deterministic`), `CAPTION_INTERVAL_S`, `SUMMARY_SEGMENT_S` |
| Services | `API_HOST`, `API_PORT`, `API_BASE_URL`, `WORKER_POLL_INTERVAL_S`, `WORKER_LEASE_S` |
| Deployment | `SERVICE_ROLE`, `AUTO_PROCESS`, `SEED_DB_FILE` |

Zones and rules live in `app/security/rules.yaml`, are versioned, and are synced into the database at registration.
Secrets are read from the environment and never committed; `.env` is gitignored.

## Repository layout

```
app/                 API, ingestion, perception, context, security, agent, database
dashboard/           Streamlit app and pages
migrations/          Alembic revisions
scripts/             bootstrap, asset baking, seeding, container start scripts, smoke slice
tests/               unit, database and real-data tests
docs/                requirements, plan, audit, architecture, experiments, limits, deploy
data/                dataset, gitignored
models/              detector weights, gitignored
artifacts/           manifests, overlays and evidence JPEGs, gitignored
```

## Documentation

- `docs/ASSIGNMENT_REQUIREMENTS.md`: the assignment requirements, the documented conflict with the implementation brief, and a requirement traceability table.
- `docs/IMPLEMENTATION_PLAN.md`: phases, what shipped, what was deliberately deferred.
- `docs/DATASET_AUDIT.md`: measured dataset facts, schema, alignment validation, provenance and suitability per rule.
- `docs/ARCHITECTURE.md`: modules, data flow, storage decisions and boundaries.
- `docs/EXPERIMENTS.md`: detector comparison, sampling rate, threshold experiments and full-run metrics.
- `docs/LIMITATIONS.md`: twelve measured or structural limits and what each one rules out.
- `docs/REPORT_OUTLINE.md`: the written report and walkthrough video checklist.
- `docs/DEPLOYMENT.md`: Railway services, volumes, variables, seeding and first-boot behaviour.

## Limitations

These are known and intentional, not surprises:

- Pedestrians are about 15 px tall at this altitude and the detector's person class fires on tree shadows and roof edges.
  The person rule is disabled for that reason.
- Vehicle GPS in the synchronized file is interpolated from 1 Hz data and is labelled as such everywhere.
- Object geolocation from a bounding box is not claimed.
  It would need validated camera pose, orientation, terrain and intrinsics together, and only the intrinsics exist.
- No detection accuracy metric is claimed.
  There is no labelled ground truth for this sequence, so the project reports measurements on real frames and says so.
- The flight is a transit, so pixel-space zones are invalid and all zones are geo-space operator assumptions.
- Thresholds are prototype defaults with a documented measurement behind the occupancy value, not industry standards.
- One sequence is processed end to end.
  The pipeline supports more, but only one has been verified.
- Tracker serials are not identities.
  Re-identification across gaps or videos is not implemented or claimed.
- Two trailing video frames have no telemetry and are stored as unmatched, not invented.
- Drone and guard dispatch is simulated: commands are built, refused or acknowledged and logged, but nothing flies.
- The patrol evaluation set is small and the extraction prompt was tuned on it; it is a regression suite with honest numbers, not a benchmark.
- There is no staff roster, so the site's own guard after hours raises an alert.

Full list with evidence: `docs/LIMITATIONS.md`.

## Licence and attribution

AirLock+ is licensed CC BY 4.0.
Dataset attribution: "AirLock+ Dataset by Zhiyun Deng, Austin Case, and Luis Sentis, licensed under CC BY 4.0."
Citation: Deng et al., "AirLock+: Scaling UAV-to-Satellite Image Registration for Target Geolocalization and Geospatial Augmented Reality", WACV 2026, pp. 3340 to 3349.

The detector weights are a VisDrone-tuned YOLO11s published by `erbayat` on Hugging Face under an MIT tag.
They were trained with the Ultralytics framework, whose code is AGPL-3.0.
Commercial use of these weights has not been legally reviewed and is not asserted as cleared.

The code in this repository is provided as an assignment prototype, without warranty.
