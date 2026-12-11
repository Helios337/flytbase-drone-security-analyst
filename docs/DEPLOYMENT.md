# Deploying on Railway

Two Railway services plus a managed PostgreSQL database share one repository and one image.
`SERVICE_ROLE` decides which process a container runs.

| Railway service | Role | Volume | Public domain |
| --- | --- | --- | --- |
| `app` | FastAPI on `PORT` plus one worker process | `/data` | yes, the API |
| `dashboard` | Streamlit on `PORT` | none | yes, the UI |
| `Postgres` | managed Railway database | managed | no |

The worker runs inside the `app` container as a separate process. Railway mounts a volume on exactly one service, so the worker and the API must share the container to share the recorded video and evidence files.
The dashboard owns no data: every count comes from the API, and frames are fetched as JPEGs from `GET /api/videos/{id}/frames/{index}/image`.

## What the app service does on start

`scripts/start_app.sh` runs in order:

1. `scripts/bootstrap_dataset.py` verifies the baked dataset files and the video SHA-256 prefix. The files are downloaded into the image at build time by `scripts/bake_assets.py`, because Railway's smallest volume is 500 MB and the clip is 659 MB. A partial or mismatched file stops the boot instead of entering the pipeline.
2. If `SEED_DB_FILE` points at a SQL dump, `scripts/seed_results.py` restores it once (see "Preloading verified results" below).
3. `alembic upgrade head` applies the schema.
4. Unless `AUTO_PROCESS=0`, `python -m app.worker --register --submit --fps 5` starts in the background. Registration is idempotent; the submit reuses an existing job with the same config hash, so restarts do not duplicate work.
5. `uvicorn` serves the API on `$PORT`.

The first boot processes 1,948 of 23,372 source frames.
Processing took 623 s on the local Apple M3 GPU path; expect longer on Railway CPU.
The job is queued in PostgreSQL, so the API answers immediately and the dashboard shows progress.
Evidence JPEGs are written to the mounted volume, so they survive restarts.

## Preloading verified results

A full CPU pass on Railway takes hours, so a deployment can be given the rows of a run that was already verified locally:

1. `pg_dump -d flytbase_analyst --no-owner --no-acl --inserts -f seed.sql` on the machine that holds the verified run, after removing any line that starts with a backslash (psql meta-commands such as `\restrict`, added by recent `pg_dump` versions).
2. Build an image that copies `seed.sql` and runs `python scripts/seed_results.py /app/seed.sql` before `uvicorn`.
3. Set `RAILWAY_DOCKERFILE_PATH` to that Dockerfile, deploy, then set it back to `Dockerfile`.

The script drops and recreates the `public` schema, so it must only run against a database whose contents can be replaced.
It writes a `.seed_complete` marker next to `ARTIFACTS_ROOT` and never seeds twice, which matters because a crash loop that re-seeds on every restart will fill the 500 MB Postgres volume and leave PostgreSQL unable to start.
The seeded rows are real measurements; the job row, metrics and evidence pointers come from the verified run.

## Variables

`app` service:

```text
DATABASE_URL=${{Postgres.DATABASE_URL}}
DATA_ROOT=/opt/assets/airlock
ARTIFACTS_ROOT=/data/artifacts
MODEL_WEIGHTS=/opt/assets/models/visdrone-yolo11s/yolo11s-visdrone.pt
DEVICE=cpu
INFERENCE_FPS=5
SERVICE_ROLE=app
```

`dashboard` service:

```text
SERVICE_ROLE=dashboard
API_BASE_URL=https://<app public domain>
RAILWAY_DOCKERFILE_PATH=Dockerfile.dashboard
```

The dashboard builds from `Dockerfile.dashboard`, a small image with no PyTorch, weights or video. It needs no volume.

`API_BASE_URL` must be the public API domain because the browser loads evidence images from it directly.
The database URL may use the `postgresql://` scheme Railway provides; `app/config.py` rewrites it to the psycopg driver SQLAlchemy needs.

## CLI sequence

```bash
railway login
railway init --name flytbase-drone-security-analyst
railway add --database postgres

railway add --service app
railway volume add --service app --mount-path /data
railway domain --service app --port 8080
railway variables --service app --set 'DATABASE_URL=${{Postgres.DATABASE_URL}}' \
  --set 'DATA_ROOT=/opt/assets/airlock' --set 'ARTIFACTS_ROOT=/data/artifacts' \
  --set 'MODEL_WEIGHTS=/opt/assets/models/visdrone-yolo11s/yolo11s-visdrone.pt' \
  --set 'DEVICE=cpu' --set 'INFERENCE_FPS=5' --set 'SERVICE_ROLE=app'
railway up --service app

railway add --service dashboard
railway domain --service dashboard --port 8080
railway variables --service dashboard --set 'SERVICE_ROLE=dashboard' \
  --set 'RAILWAY_DOCKERFILE_PATH=Dockerfile.dashboard' \
  --set 'API_BASE_URL=https://<app domain>'
railway up --service dashboard
```

`railway up` respects `.dockerignore`, so the local dataset, weights, artifacts and virtualenv stay out of the build context.
The image is about 4 GB because it contains CPU PyTorch, Ultralytics and the 659 MB recorded clip, which the build downloads from Hugging Face.

## Checks after the first deploy

```bash
curl https://<app domain>/api/health
curl https://<app domain>/api/ready
curl https://<app domain>/api/videos
railway logs --service app
```

`/api/videos` must show one video, and `/api/videos/{id}/status` must eventually show a succeeded job with real counts.
If the first boot is still downloading, `/api/ready` may fail until PostgreSQL is reachable and migrations finish.

## Cost and limits

- CPU only. No GPU is available on Railway.
- The volume holds evidence JPEGs only, so 500 MB is enough; the 659 MB video and 19 MB weights live in the image.
- Railway bills service runtime, volume storage and egress. The dashboard re-fetches frame JPEGs, so heavy browsing costs egress.
- The public API has no authentication. It serves recorded footage from a public research dataset and read-only metadata. Do not register private footage on this deployment.

## Re-processing

A new successful job replaces the previous result set for the video by design. To rebuild, submit a new job with a different config (`reuse=false`), or delete the volume and let the bootstrap run again.
