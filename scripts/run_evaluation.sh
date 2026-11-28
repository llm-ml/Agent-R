#!/usr/bin/env bash
# Select a checkpoint on dev users and evaluate test users (stages 7-8).
# Usage: DS=Industrial bash scripts/run_evaluation.sh
set -euo pipefail
[ "$#" -eq 0 ] || { echo "Set options through environment variables; see README.md" >&2; exit 1; }
exec bash "$(dirname "$0")/run_pipeline.sh" 7 8
