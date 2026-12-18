#!/usr/bin/env bash
set -euo pipefail

# Azure App Service: use the configured port, falling back to 8000.
PORT="${PORT:-${WEBSITES_PORT:-8000}}"
exec python -m streamlit run app.py \
  --server.address 0.0.0.0 \
  --server.port "$PORT" \
  --server.headless true
