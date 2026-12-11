# Report outline and submission checklist

The assignment requires three publicly viewable links. Only one of them is the running app; the other two are documents the candidate must record.

## 1. Deployed live app link

The prototype runs from `docker-compose.yml`.

Bring it up with:

```
docker compose up --build
```

Then the API is on `http://localhost:8000` and the dashboard on `http://localhost:8501`.

Before submitting, confirm the host is publicly reachable, the dataset permissions allow it, and the instance stays up for the review window.

## 2. Report PDF

Suggested structure, each section backed by a real artefact in this repository:

1. Problem framing: what a docked drone monitoring one property needs from its video and telemetry.
2. Feature specification: value to the property owner plus the two or three key requirements actually implemented.
3. Architecture: the flow diagram, module boundaries and why a modular monolith with one worker.
4. Data: dataset choice, licence, measured metadata and alignment quality (`docs/DATASET_AUDIT.md`).
5. Detection: the baseline that failed, the measured comparison, and why the VisDrone model was chosen (`docs/EXPERIMENTS.md`).
6. Tracking and context: ByteTrack configuration, what a track is and is not.
7. Security rules: the deterministic engine, the zones as assumptions, thresholds and their measured justification.
8. Storage and indexing: the schema, query patterns, and how a frame is findable by time or object.
9. The agent: the read-only tool boundary, citations, and what it refuses to do.
10. Testing: behaviour tests, real-data assertions and what remains unmeasured.
11. Results: real events, alerts and evidence from the processed clip.
12. Limitations and next steps (`docs/LIMITATIONS.md`).
13. AI tool usage: what was generated, what was verified, and what was rejected after measurement.

## 3. Five-minute video walkthrough

Recorded in the candidate's own voice through the assignment portal.
Roughly 80 percent demo, 20 percent process.

Demo segment:

1. Dashboard overview on the real processed video.
2. Video explorer: seek to a stored event frame, show the overlay and track ids.
3. Telemetry page: drone path, altitude and provenance labels.
4. Events and alerts: open the dwell event, show the rule and the evidence frames.
5. Assistant: two grounded questions with visible citations.

Process segment:

1. Show the first prompt and the reasoning that came before it.
2. Show the terminal: real test run, real pipeline run, real logs.
3. Show one measured experiment and one decision it changed.

## 4. Pre-submission checklist

- [ ] API and dashboard reachable on the public URL.
- [ ] Dataset present and registered on the deployed instance.
- [ ] At least one job finished, with events and alerts from real frames.
- [ ] No example or mock data visible anywhere in the UI.
- [ ] Report PDF exported and uploaded.
- [ ] Video recorded with voiceover and uploaded through the portal.
- [ ] All three links open in a private browser window.
