#!/usr/bin/env bash
set -eu
export LIBPATCH_RUN=${REWRITE_RUN:-rewrite-001}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0
for m in hf lerobot; do
  for i in 1 2 3; do
    .venv-sim/bin/python -B scripts/libpatch_jobs.py "$m" >"artifacts/$LIBPATCH_RUN/$m-$i.log" 2>&1 &
  done
done
wait
