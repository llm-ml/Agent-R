#!/usr/bin/env bash
# Build ranker data and train from existing frozen candidates and user memory (stages 5-6).
# Usage: DS=Industrial bash scripts/run_training.sh
set -euo pipefail
[ "$#" -eq 0 ] || { echo "Set options through environment variables; see README.md" >&2; exit 1; }
exec bash "$(dirname "$0")/run_pipeline.sh" 5 6
