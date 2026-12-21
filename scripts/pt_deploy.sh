#!/usr/bin/env bash
# Use two GPUs and independent Astra calls. Submit every decision before evaluating either cohort.
set -euo pipefail
cd "$(dirname "$0")/.."
d=${1:?study directory}
p=.venv-train/bin/python
s=.venv-simrepair/bin/python
"$s" scripts/pt_audit.py "$d" practice baseline demo review revision > "$d/preflight.json"
"$p" scripts/pt_eval.py "$d" freeze
CUDA_VISIBLE_DEVICES=0 "$p" scripts/pt_eval.py "$d" 0 >"$d/gpu0.log" 2>&1 &
a=$!
CUDA_VISIBLE_DEVICES=1 "$p" scripts/pt_eval.py "$d" 1 >"$d/gpu1.log" 2>&1 &
b=$!
"$p" scripts/pt_eval.py "$d" astra >"$d/astra.log" 2>&1 &
c=$!
wait "$a"
wait "$b"
wait "$c"
for stage in screen transfer; do
    "$p" scripts/pt_eval.py "$d" "$stage"
done
"$s" scripts/pt_audit.py "$d" practice baseline demo review revision screen transfer >"$d/audit.log"
