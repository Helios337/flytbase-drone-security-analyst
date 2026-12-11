#!/usr/bin/env bash
# Railway app service: API plus one worker process sharing the data volume.
# The worker is a separate process, not a FastAPI background task, so long
# inference never blocks the API.
set -euo pipefail

python scripts/bootstrap_dataset.py
alembic upgrade head

# AUTO_PROCESS=0 keeps the worker off, for a deployment that only serves the
# results already stored in PostgreSQL.
if [ "${AUTO_PROCESS:-1}" = "1" ]; then
    python -m app.worker --register --submit --fps "${INFERENCE_FPS:-5}" &
fi

exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
