#!/usr/bin/env bash
# Factual command transcript reconstructed from the shell history of the completed S14 run.
# The pre-run commands.sh remains immutable; this file records the compatibility retry and
# the separate post-hoc exporter introduced after scientific outputs.
set -euo pipefail
PY=/media/imc/data/mot-data/envs/s08-camel/bin/python
S14=/home/imc/yzy/MOT/scripts/run_s14_recovery.py

CUDA_VISIBLE_DEVICES='' "$PY" "$S14" stage-a-lock
CUDA_VISIBLE_DEVICES='' "$PY" -m pytest /home/imc/yzy/MOT/tests/test_s14_recovery.py -q
CUDA_VISIBLE_DEVICES='' "$PY" "$S14" prepare-dev
CUDA_VISIBLE_DEVICES=1 "$PY" "$S14" replay-train --run-id train32_t2_th040_v1

# First CPU attempt: preserved FAILED after TrackLab offline callback NameError.
CUDA_VISIBLE_DEVICES='' "$PY" "$S14" calibrate  # train32_calibration_v1

# One zero-semantic compatibility repair; authoritative retry.
CUDA_VISIBLE_DEVICES='' "$PY" -m pytest /home/imc/yzy/MOT/tests/test_s14_recovery.py -q
CUDA_VISIBLE_DEVICES='' "$PY" "$S14" calibrate  # train32_calibration_v2
CUDA_VISIBLE_DEVICES='' "$PY" "$S14" evaluate-dev

# Reporting-only source added after frozen scientific outputs; cannot alter inference/evaluation.
CUDA_VISIBLE_DEVICES='' "$PY" -m pytest /home/imc/yzy/MOT/tests/test_s14_recovery.py -q
CUDA_VISIBLE_DEVICES='' "$PY" /home/imc/yzy/MOT/scripts/export_s14_report.py
