#!/usr/bin/env bash
# Build LLM user memory (stage 2).
# Usage: DS=Industrial bash scripts/run_memory.sh
set -euo pipefail
[ "$#" -eq 0 ] || { echo "Set options through environment variables; see README.md" >&2; exit 1; }
exec bash "$(dirname "$0")/run_pipeline.sh" 2 2
