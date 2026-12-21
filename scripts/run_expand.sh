#!/usr/bin/env bash
# Re-evaluate the archived rewrite-002 editor without refitting either tensor.
set -euo pipefail
cd "$(dirname "$0")/.."
export EXPAND_RUN=${EXPAND_RUN:-expand-002}
[[ "$EXPAND_RUN" =~ ^[a-z0-9_-]+$ && ! -e "artifacts/$EXPAND_RUN" ]]
unset REWRITE_RUN CONFIRM_RUN LIBPATCH_RUN
python3 scripts/expand_jobs.py
trap 'touch "artifacts/$EXPAND_RUN/stop"' EXIT
REWRITE_RUN="$EXPAND_RUN" bash scripts/rewrite_workers.sh & workers=$!
CUDA_VISIBLE_DEVICES=1 .venv-train/bin/python scripts/expand_edit.py
.venv-train/bin/python scripts/expand_report.py
wait "$workers"
