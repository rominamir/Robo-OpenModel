#!/usr/bin/env bash
# Run on a staged server with the original development programs and simulator.
set -euo pipefail
cd "$(dirname "$0")/.."
export REWRITE_RUN=${REWRITE_RUN:-rewrite-003} CONFIRM_RUN=${CONFIRM_RUN:-rewrite-004}
for name in "$REWRITE_RUN" "$CONFIRM_RUN"; do
  [[ "$name" =~ ^[a-z0-9_-]+$ && ! -e "artifacts/$name" ]] || exit 1
done
[[ "$REWRITE_RUN" != "$CONFIRM_RUN" ]] || exit 1
export LIBPATCH_RUN="$REWRITE_RUN" CUDA_VISIBLE_DEVICES=1
trainpy=.venv-train/bin/python
cleanup() {
  if [[ -d "artifacts/$LIBPATCH_RUN" ]]; then touch "artifacts/$LIBPATCH_RUN/stop"; fi
}
trap cleanup EXIT
python3 -c 'import sys; sys.path.insert(0,"scripts"); import rewrite_cases as r; r.init()'
bash scripts/rewrite_workers.sh & workers=$!
"$trainpy" scripts/rewrite_diagnose.py
python3 -c 'import sys; sys.path.insert(0,"scripts"); import rewrite_cases as r; r.training()'
"$trainpy" scripts/rewrite_fit.py
"$trainpy" scripts/rewrite_transfer.py
python3 scripts/rewrite_report.py
wait "$workers"
"$trainpy" scripts/rewrite_readout.py
export LIBPATCH_RUN="$CONFIRM_RUN"
"$trainpy" scripts/rewrite_confirm.py setup
REWRITE_RUN="$CONFIRM_RUN" bash scripts/rewrite_workers.sh & workers=$!
"$trainpy" scripts/rewrite_confirm.py run
"$trainpy" scripts/rewrite_confirm_report.py
wait "$workers"
