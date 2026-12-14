#!/usr/bin/env bash
# Start the app. Usage: ./run.sh            (real Open Library lookups)
#                       ./run.sh --demo     (offline: fake catalogue + built-in demo shelf)
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -r ../requirements.txt; }
if [ "${1:-}" = "--demo" ]; then export SHELF_CATALOG=fake; fi
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
exec .venv/bin/uvicorn app.main:app_factory --factory --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}"
