#!/usr/bin/env bash
# Railway dashboard service. It holds no database credentials and no video
# file; every number and frame comes from the API over HTTP.
set -euo pipefail

exec streamlit run dashboard/Home.py \
    --server.address 0.0.0.0 \
    --server.port "${PORT:-8501}" \
    --server.headless true
