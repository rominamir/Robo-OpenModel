#!/usr/bin/env bash
# Fresh pilot only. Consumes up to ten Astra subscription requests. Never retry silently.
set -euo pipefail
cd "$(dirname "$0")/.."
d=${1:?pass a fresh artifact directory}
p=.venv-train/bin/python
s=.venv-simrepair/bin/python
mkdir "$d"
test ! -e "$d-transfer"
"$s" scripts/rw_cases.py "$d" prepare
"$s" scripts/rw_audit.py "$d" train
"$p" scripts/rw_edit.py "$d"
"$p" scripts/rw_eval.py "$d" infer
for panel in gate probe; do
    "$s" scripts/rw_cases.py "$d" "$panel"
done
"$s" scripts/rw_audit.py "$d" train gate probe
"$p" scripts/rw_eval.py "$d" summary
"$p" scripts/rw_transfer.py run "$d-transfer" "$d"
