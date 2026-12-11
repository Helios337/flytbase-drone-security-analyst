# Assignment Requirements

Source of truth: `data/raw/assignment/FlytBase Agentic AI Assignment - Campus.pdf` (4 pages, WACV-style hiring brief).
Text extracted with PyMuPDF, quoted below where it is load-bearing.

## 1. The problem

> "A drone sits in a dock and monitors a fixed property every day. The agent takes in the drone's telemetry (for example position and altitude) and its video feed, and makes sense of both as they arrive."

The agent must:

> "recognise objects and activity (for example, 'a blue Ford F150 entered twice today') and keep them for later reference. It should also raise alerts straight away when something needs attention (for example, 'person loitering near the main gate at midnight')."

Required system capabilities, verbatim from the PDF:

1. Process simulated drone telemetry and video frames.
2. Analyse the video to identify objects and events, such as vehicles and people, and log them with context.
3. Raise security and safety alerts based on rules you define.
4. Index the video frame by frame, for example in a database or search tool.

## 2. Required deliverables

- Feature spec: the value to a property owner plus two to three key requirements.
- Architecture: data pipeline, storage, alerting.
- Prototype in a language of choice.
- Indexing: frame-by-frame index queryable by time or by object.
- Testing: behaviour tests, e.g. "truck logged correctly", "alert raised at midnight".
- Three submission links: a live deployed app, a PDF report, and a 5-minute video walkthrough in the candidate's own voice.

## 3. Scope and time

Two days from receipt. Evaluation explicitly does **not** review code:

> "We do not review your code." ... "You do not need to share your code or a repository."

## 4. Evaluation weights

| Criterion | Weight |
| --- | --- |
| Correctness and model performance | 25% |
| Reasoning and scalability | 25% |
| Experimentation and innovation | 30% |
| Documentation and process | 20% |

Brownie points: a dashboard, a one-sentence AI video summary, and follow-up questions.

## 5. Documented conflict: assignment PDF vs master implementation brief

The two supplied documents disagree, and the disagreement is material. This is recorded here rather than silently resolved.

| Topic | Assignment PDF | Master brief |
| --- | --- | --- |
| Input data | "Simulate video frames with text descriptions" | "must not depend on fabricated video, fabricated telemetry ... or invented event histories" |
| Stack | "a language of your choice (Python is fine)" | PostgreSQL, SQLAlchemy, Alembic, FastAPI, separate worker, Docker Compose |
| What is graded | deployed URL, PDF report, voiceover video | repository, tests, code review, documentation tree |
| Time budget | 2 days | implied 2 days |

Resolution, following master brief section 3.6 ("Do not assume that earlier architectural suggestions override the assignment PDF ... prioritize the assignment's mandatory requirements") and the user's explicit instruction to follow the master brief:

- Data policy: **real data wins**. The assignment's simulation clause is a permission, not an obligation; using real AirLock+ footage and its real synchronized telemetry satisfies the PDF's four capabilities and is a strict superset of the simulated option.
- Stack: **master brief wins**. PostgreSQL, SQLAlchemy, Alembic, FastAPI, a single worker process, and Docker Compose are implemented as specified, because the brief states them as non-negotiable groundwork and the user asked for a literal implementation.
- Grading artefacts: the PDF's three links are still required and are treated as first-class deliverables. They are covered by `docs/REPORT_OUTLINE.md` and the dashboard, not by the code tree.

This means the deliverable is evaluated on the PDF's rubric while being built to the brief's engineering standard. Both sets of requirements are tracked below.

## 6. Requirement traceability

| # | Requirement | Source | Implementing module | Test |
| --- | --- | --- | --- | --- |
| R1 | Read real MP4 metadata from the file, never hardcoded | Brief 7.1 | `app/ingestion/video_reader.py` | `tests/test_video_reader.py` |
| R2 | Preserve original frame index and presentation timestamp | Brief 2.3 | `app/ingestion/video_reader.py` | `tests/test_video_reader.py` |
| R3 | Load telemetry preserving unit, source and missingness | Brief 7.1 | `app/ingestion/telemetry_reader.py` | `tests/test_telemetry_reader.py` |
| R4 | Exact frame-index alignment, report unmatched rows | Brief 7.1 | `app/ingestion/synchronizer.py` | `tests/test_synchronizer.py` |
| R5 | Configurable inference sampling rate, record skipped frames | Brief 7.2 | `app/ingestion/replay_controller.py` | `tests/test_replay_controller.py` |
| R6 | Pretrained detector behind a swappable interface | Brief 7.3 | `app/perception/detector.py` | `tests/test_detector_schema.py` |
| R7 | ByteTrack multi-object tracking, no cross-video identity claims | Brief 7.4 | `app/perception/tracker.py` | `tests/test_tracker.py` |
| R8 | Deterministic, configurable, versioned rule engine | Brief 7.8 | `app/security/rule_engine.py` | `tests/test_rules_*.py` |
| R9 | Event lifecycle and evidence references on alerts | Brief 7.8 | `app/security/alert_manager.py` | `tests/test_alert_manager.py` |
| R10 | Postgres persistence with the required entities and indexes | Brief 7.9 | `app/database/models.py` | `tests/test_db_idempotency.py` |
| R11 | Async processing API returning 202 with a job id | Brief 7.10 | `app/api/videos.py`, `app/worker.py` | `tests/test_api_jobs.py` |
| R12 | Read-only, evidence-grounded agent with citation of frame/time/event | Brief 7.11 | `app/agent/` | `tests/test_agent_tools.py` |
| R13 | Dashboard showing actual database values only | Brief 7.12 | `dashboard/` | manual, `docs/EXPERIMENTS.md` |
| R14 | Docker Compose for API, worker, Postgres, dashboard | Brief 7.13 | `docker-compose.yml` | manual, `docs/EXPERIMENTS.md` |
| R15 | Frame-by-frame index queryable by time or object (PDF) | PDF p.2 | `app/api/frames.py`, `app/api/tracks.py` | `tests/test_api_jobs.py` |
| R16 | Feature spec and architecture narrative (PDF) | PDF p.2 | `docs/REPORT_OUTLINE.md` | n/a |
| R17 | Deployed link, PDF report, voiceover video (PDF) | PDF p.3 | outside code tree | n/a |

## 7. Explicit non-goals

No Kafka, Kubernetes, Redis, Celery, vector database, or multi-service distribution.
No fabricated detections, no invented GPS, no claimed benchmark scores without a ground-truth set.
No fine-tuning before a baseline is measured on real frames.
