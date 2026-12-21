#!/usr/bin/env bash
# Railway app service: API plus one worker process sharing the data volume.
# The worker is a separate process, not a FastAPI background task, so long
# inference never blocks the API.
set -euo pipefail

python scripts/bootstrap_dataset.py

# One-off: preload a deployment with the rows of an already verified run so a
# first visit does not wait for a full inference pass. Unset after use.
if [ -n "${SEED_DB_FILE:-}" ] && [ -f "${SEED_DB_FILE}" ]; then
    python scripts/seed_results.py "${SEED_DB_FILE}"
fi

alembic upgrade head

# Seed the patrol scenario and, when OPENROUTER_API_KEY is set, generate any
# missing VLM captions and summaries. Runs in the background so the API is up
# immediately; every step is idempotent.
python -m app.intelligence.bootstrap &

# AUTO_PROCESS=0 keeps the worker off, for a deployment that only serves the
# results already stored in PostgreSQL.
if [ "${AUTO_PROCESS:-1}" = "1" ]; then
    python -m app.worker --register --submit --fps "${INFERENCE_FPS:-5}" &
fi

exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
