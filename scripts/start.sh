#!/usr/bin/env bash
# One image, two Railway services. SERVICE_ROLE selects what this container does.
set -euo pipefail

if [ "${SERVICE_ROLE:-app}" = "dashboard" ]; then
    exec bash scripts/start_dashboard.sh
fi
exec bash scripts/start_app.sh
