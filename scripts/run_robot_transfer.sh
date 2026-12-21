#!/usr/bin/env bash
# Prerequisites and local model pins are described in docs/robot-transfer.md.
set -euo pipefail
cd "$(dirname "$0")/.."
simulator=$(realpath "${1:?Pass the pinned SO-101 simulator checkout}")
test -f "$simulator/lerobot_robot_so101_mujoco/robotstudio_so101/so101_cube_on_tray.xml"
for path in artifacts/gs1-blocks artifacts/so101-edit artifacts/so101-development; do
  if [[ -e "$path" ]]; then
    echo "Existing evidence at $path. Use a fresh workspace." >&2
    exit 1
  fi
done
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=osmesa LP_NUM_THREADS=4 OMP_NUM_THREADS=4
mkdir -p artifacts/so101-development
for seed in 0 1 2; do
  .venv-sim/bin/python -B scripts/so101_rollout.py "$simulator" --seed "$seed" >"artifacts/so101-development/simsettle$seed.log"
done
.venv-train/bin/python scripts/so101_edit.py init artifacts/so101-development
.venv-train/bin/python scripts/so101_edit.py astra
.venv-train/bin/python scripts/so101_edit.py qwen
OMP_NUM_THREADS=3 LP_NUM_THREADS=2 .venv-sim/bin/python -B scripts/so101_panel.py batch "$simulator" source astra base teacher self
.venv-sim/bin/python scripts/so101_report.py artifacts/so101-edit/report.json
unset MUJOCO_GL
.venv-alter/bin/python scripts/gs1_blocks.py
.venv-alter/bin/python scripts/gs1_transfer.py dev editors probe
.venv-alter/bin/python scripts/gs1_report.py artifacts/gs1-blocks/report.json
.venv-train/bin/python scripts/teacher_transfer_check.py
