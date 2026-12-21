#!/usr/bin/env bash
# Fresh pilot only. Assumes pinned assets and both GPUs. Consumes 15 Astra subscription calls.
set -euo pipefail
cd "$(dirname "$0")/.."
d=${1:?supply a new study directory}
test ! -e "$d"
s=.venv-simrepair/bin/python
p=.venv-train/bin/python
"$s" scripts/pt_sim.py "$d" practice
"$p" scripts/pt_demo.py "$d"
"$s" scripts/pt_audit.py "$d" practice baseline demo
"$p" scripts/pt_fit.py "$d"
"$p" scripts/pt_revise.py "$d"
"$s" scripts/pt_audit.py "$d" practice baseline demo review revision
"$p" scripts/pt_round2.py "$d"
bash scripts/pt_deploy.sh "$d"
"$p" scripts/pt_report.py "$d" "$d/deployment/results.json"
"$p" scripts/pt_replay.py "$d" "$d/deployment/replay.json"
