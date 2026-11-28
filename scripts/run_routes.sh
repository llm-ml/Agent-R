#!/usr/bin/env bash
# Build retrieval routes and assemble the route bank (stage 1).
# Usage: DS=Industrial bash scripts/run_routes.sh
set -euo pipefail
[ "$#" -eq 0 ] || { echo "Set options through environment variables; see README.md" >&2; exit 1; }
exec bash "$(dirname "$0")/run_pipeline.sh" 1 1
