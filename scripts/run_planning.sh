#!/usr/bin/env bash
# Generate Planner policies and adapt candidates from an existing route bank (stages 3-4).
# Usage: DS=Industrial bash scripts/run_planning.sh
set -euo pipefail
[ "$#" -eq 0 ] || { echo "Set options through environment variables; see README.md" >&2; exit 1; }
exec bash "$(dirname "$0")/run_pipeline.sh" 3 4
