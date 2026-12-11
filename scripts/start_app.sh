#!/usr/bin/env bash
# Railway app service: API plus one worker process sharing the data volume.
# The worker is a separate process, not a FastAPI background task, so long
# inference never blocks the API.
set -euo pipefail

python scripts/bootstrap_dataset.py
alembic upgrade head

python -m app.worker --register --submit --fps "${INFERENCE_FPS:-5}" &

exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
