#!/usr/bin/env bash
set -euo pipefail
# Commands actually executed from /home/imc/yzy/MOT. GPU stages used physical GPU1 only.
CUDA_VISIBLE_DEVICES='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/imc/anaconda3/envs/mot-det/bin/python -m pytest tests/test_s15_motip_core.py -q
CUDA_VISIBLE_DEVICES=1 TORCH_HOME=/media/imc/data/mot-data/cache/torch /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py cache --scope smoke
CUDA_VISIBLE_DEVICES=1 TORCH_HOME=/media/imc/data/mot-data/cache/torch /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py engineering --run-id s15_a_engineering_v1
CUDA_VISIBLE_DEVICES=1 TORCH_HOME=/media/imc/data/mot-data/cache/torch /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py synthetic --run-id s15_a_synthetic_v1
CUDA_VISIBLE_DEVICES=1 TORCH_HOME=/media/imc/data/mot-data/cache/torch /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py cache --scope train32
CUDA_VISIBLE_DEVICES=1 TORCH_HOME=/media/imc/data/mot-data/cache/torch /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py calibrate --run-id s15_b_calibration_v1
CUDA_VISIBLE_DEVICES='' /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py evaluate --stage calibration --run-id s15_b_calibration_eval_v1
CUDA_VISIBLE_DEVICES=1 TORCH_HOME=/media/imc/data/mot-data/cache/torch /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py enumerate --run-id s15_b_enumeration_v1
CUDA_VISIBLE_DEVICES=1 TORCH_HOME=/media/imc/data/mot-data/cache/torch /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py cache --scope dev8
CUDA_VISIBLE_DEVICES=1 TORCH_HOME=/media/imc/data/mot-data/cache/torch /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py dev --run-id s15_c_dev_v1
CUDA_VISIBLE_DEVICES='' /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py evaluate --stage dev --run-id s15_c_dev_eval_v1
CUDA_VISIBLE_DEVICES='' /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/analyze_s15_results.py
CUDA_VISIBLE_DEVICES=1 TORCH_HOME=/media/imc/data/mot-data/cache/torch /media/imc/data/mot-data/envs/s01-motip/bin/python scripts/run_s15_motip.py timing --run-id s15_c_timing_v1
