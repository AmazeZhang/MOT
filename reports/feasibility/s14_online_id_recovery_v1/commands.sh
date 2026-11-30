#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1
export WANDB_MODE=offline
PY=/media/imc/data/mot-data/envs/s08-camel/bin/python
S14=/home/imc/yzy/MOT/scripts/run_s14_recovery.py

# Lock/tests/CPU reconstruction
CUDA_VISIBLE_DEVICES='' "$PY" "$S14" stage-a-lock
CUDA_VISIBLE_DEVICES='' "$PY" -m pytest /home/imc/yzy/MOT/tests/test_s14_recovery.py -v
CUDA_VISIBLE_DEVICES='' "$PY" "$S14" prepare-dev

# Exactly one T2@0.40 train32 trajectory replay; select a free physical GPU 1-7 after nvidia-smi.
CUDA_VISIBLE_DEVICES=<PHYSICAL_GPU_1_TO_7> "$PY" "$S14" replay-train --run-id train32_t2_th040_v1

# CPU-only calibration, one-time dev8 evaluation, diagnostics, and report export.
CUDA_VISIBLE_DEVICES='' "$PY" "$S14" calibrate
CUDA_VISIBLE_DEVICES='' "$PY" "$S14" evaluate-dev
CUDA_VISIBLE_DEVICES='' "$PY" "$S14" export-report
