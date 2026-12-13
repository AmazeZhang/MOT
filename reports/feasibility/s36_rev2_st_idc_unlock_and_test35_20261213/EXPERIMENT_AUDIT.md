# Experiment Audit: `s36_rev2_st_idc_unlock_and_test35_20261213` (S36-rev2)

- **Protocol**: `manifests/protocols/s36_rev2_st_idc_unlock_and_test35_20261213.yaml` (`version: 2`, `sha256: e6597ca304aeead886deb0e62504928498eec6852a2d6e5ffefe26dbaf55d2d8`)
- **Task Spec**: `docs/a2a/S36_REV2_ST_IDC_UNLOCK_AND_TEST35_TASK.md`
- **Report Bundle**: `reports/feasibility/s36_rev2_st_idc_unlock_and_test35_20261213/`
- **Server Run Directory**: `/media/imc/data/mot-data/runs/s36_rev2_st_idc_unlock_and_test35_20261213/`
- **Audit Mode**: Independent Read-Only Verification (`independent_reproduction: NOT_RUN`)
- **Audit Verdict**: **`PASS`**

---

## 1. Artifact Ledger & SHA-256 Integrity (`artifacts.json`)

- Verified all **25 / 25** entries in `reports/feasibility/s36_rev2_st_idc_unlock_and_test35_20261213/artifacts.json` (15 Git report-bundle files + 10 server artifacts including `stage_a0.json`, `stage_a0_parity.json`, `stage_b.json`, `stage_c.json`, `stage_c/official/metrics_summary.json`, `stage_d.json`, `sam2.1_hiera_large.pt`, and the 3 `test35` submission ZIPs) directly on disk.
- **Result**: **25 / 25** byte counts and SHA-256 digests match identically (`0` missing, `0` mismatches).

---

## 2. Tabular Key Uniqueness & Source Parity (`< 1e-9`)

All report CSVs were independently parsed and compared against authoritative JSON/CSV sources:

| CSV Artifact | Rows | Unique Primary Keys | Authoritative Source(s) | Max Abs Diff | Status |
| --- | ---: | --- | --- | ---: | --- |
| `aggregate_metrics.csv` | 21 | 21 / 21 (`5-tuple`: `run_id, condition, seed, scope_id, sequence`) | `calibration_lock.json` (`all_candidates`, 15 `motion_dev8` rows) + `stage_c/official/metrics_summary.json` (`scores.<arm>.COMBINED_SEQ`, 6 `val25` rows) | `0.000e+00` | `PASS` |
| `per_sequence_metrics.csv` | 150 | 150 / 150 (`5-tuple`: 6 arms × 25 `val25` seqs) | `stage_c/official/metrics_summary.json` (`scores.<arm>.per_sequence.<seq>`) | `0.000e+00` | `PASS` |
| `dev8_internal_metrics.csv` | 15 | 15 / 15 (`condition`) | `calibration_lock.json` (`all_candidates`) | `0.000e+00` | `PASS` |
| `learning_curves.csv` | 240 | 240 / 240 (`7-tuple`: `run_id, seed, epoch, step, split, metric, checkpoint_id`) | `models/st_idc/st_idc_train{32,40}_curve.csv` (72 + 72 rows) + reused S36 v1 `m3_train{32,40}_curve.csv` (48 + 48 rows) | `0.000e+00` | `PASS` |

---

## 3. Guard Runs, GPU Safety, Repair Transparency, and Budgets

- **Guard Coverage & Manifest Parity**: All **28 / 28** guard directories under `/media/imc/data/mot-data/runs/s36_rev2_st_idc_unlock_and_test35_20261213/guards/` match the 28 entries in `run_manifest.json` (`attempts`) on `run_id`, `status`, `exit_code`, and `physical`.
- **GPU Safety (`0` and `5` Excluded)**: Physical GPUs used across all 28 guarded runs are strictly within **`{1, 2, 3, 4, 6, 7}`** (`CUDA_DEVICE_ORDER=PCI_BUS_ID` and UUID allowlist verified in `hardware_preflight.json` and per-guard `launch.json`). Zero usage of physical GPU `0` or `5`.
- **Preserved Failure & Repair Traceability**:
  1. `c_prof_a3_kin_link_ctrl_r1`: Preserved cleanly in `guards/` and transparently logged in `run_manifest.json` as `status: "FAILED"`, `exit_code: 1`, `gpu_seconds: 108.51s`, with `failure_reason` recorded (`stdout.log` shows `UnboundLocalError: cannot access local variable 'torch'` at `scripts/s36_worker.py:92`). Fixed by isolating `scripts/s36r2_worker.py` and succeeded on retry `c_prof_a3_kin_link_ctrl_r2` (`COMPLETED`, `exit_code: 0`, `108.79s`).
  2. `d_causal_a2_s0_m3_online_r1` & Stage D restart (`d_t35_s0_g*_r2`): Factually, `d_causal_a2_s0_m3_online_r1` itself exited cleanly (`status: "COMPLETED"`, `exit_code: 0`, `36.43s` in both `guards/d_causal_a2_s0_m3_online_r1/result.json` and `run_manifest.json`). Immediately after it finished at `14:55:06`, `scripts/s36r2_stage_d.py` was patched (hash changed from `1e3458...` in `stage_c_lock.json` to `d29e95...` in `stage_d_lock.json`) and Stage D restarted at `14:56:24`—producing the 6 `--skip-existing` guard entries `d_t35_s0_g{1,2,3,4,6,7}_r2` (~`9.3s` each) and `d_full03_*` live-vs-live causality runs to separate same-pipeline live checks from the `24`-row cross-pipeline (`emit_arm_from_cache` vs `s36r2_worker`) discrepancy on `A2` `dancetrack0003`. All 28 guard runs are preserved intact in `guards/` and `run_manifest.json`.
- **Budget Compliance**:
  - Wall-clock: `5188.9s` = **`1.441h`** (`<= 4.5h` limit) — `PASS`
  - GPU device-hours: **`2.058 GPUh`** (sum of 28 guards = `7409.47s` = `2.0582 GPUh` `<= 20.0 GPUh` limit) — `PASS`
  - Extra data disk: **`0.283 GiB`** (independently recomputed non-symlink size across `runs/s36_rev2_*` and `submissions/s36_rev2/` = `0.282517 GiB` `<= 15.0 GiB` limit) — `PASS`

---

## 4. S36 v1 Read-Only Immutability, Environment, Forbidden Assets, and `gt_read=False`

- **S36 v1 Immutability (`reused_s36_v1_hashes.json`)**: Independently hashed all **147 / 147** reused files under `/media/imc/data/mot-data/runs/s36_amodal_sam2_st_idc_mot_20261213/` (`40` `train40` `.npz`, `25` `val25` `.npz`, `6` `m3_train{32,40}` artifacts, `stage_a1.json`, and `75` `val25` `A0/A1/A2` `.txt` tracks). **0 mismatches / 0 bytes mutated**; `stage_c/tracks/{A0,A1,A2}` use 25 symlinks each pointing to immutable S36 v1 tracks, and Stage C TrackEval reproduced all S36 v1 `val25` anchors (`A0 = 64.057457447052`, `A1 = 64.31041955947876`, `A2 = 66.97162389755249`) to `0.0` diff.
- **`mot-det` Immutability**: `base_mot_environment.json` matches S34 `base_mot_environment_before.json` (`exact_pkg_dict_match = True`, **`310`** unique `importlib.metadata` distributions); verified live against `/home/imc/anaconda3/envs/mot-det/bin/python` (`310` deduplicated distributions, exact dict match).
- **Zero Heuristic DINOv2 / Meta Gated Weights**: `sam2_environment.json` (`38` packages) contains zero `dino`/`timm`/`sam3` packages; all `s36*.py` and `s36r2_*.py` scripts contain zero heuristic DINOv2 or Meta-gated SAM3/DINOv3 usage (only comments, docstrings, and the negative-check token list in preflight); `sam2.1_hiera_large.pt` (`898,083,611` bytes, `sha256: 2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318`, Apache-2.0) matches protocol lock.
- **`gt_read=False` on `test35`**: All **35 / 35** metadata JSONs under `stage_d/meta/A0_S0_PERSISTENT_SAM2/` have `gt_read == False` (`0` violations).

---

## 5. Stage C & Stage D Profiling, Causality, Packaging, and Git Hygiene

- **Stage C (`val25`, `dancetrack0004` FPS/VRAM & `260f->200f` Causality)**:
  - `A0_S0_PERSISTENT_SAM2` (reused S36 v1): `12.136 FPS / 2.170 GiB`, `200f` `exact_diffs = 0`
  - `A1_S0_RULE_CTRL` (reused S36 v1): `12.123 FPS / 2.170 GiB`, `200f` `exact_diffs = 0`
  - `A2_S0_M3_ONLINE` (reused S36 v1): `11.934 FPS / 2.170 GiB`, `200f` `exact_diffs = 0`
  - `A3_KIN_LINK_CTRL`: `11.934 FPS / 2.170 GiB`, `260f->200f` `exact_diffs = 0` (`792` vs `792` rows recomputed from disk), `max_lookahead_verified = 60 <= 60`
  - `A4_ST_IDC_LINK`: `11.879 FPS / 2.170 GiB`, `260f->200f` `exact_diffs = 0` (`791` vs `791` rows recomputed from disk), `max_lookahead_verified = 60 <= 60`
  - `A5_ST_IDC_SPLIT_LINK`: `11.836 FPS / 2.170 GiB`, `260f->200f` `exact_diffs = 0` (`792` vs `792` rows recomputed from disk), `max_lookahead_verified = 60 <= 60`
- **Stage D (`test35` CodaBench ZIPs & `dancetrack0003` Causality)**:
  - Conditionally qualified arms: `A0_S0_PERSISTENT_SAM2`, `A2_S0_M3_ONLINE`, and **`A5_ST_IDC_SPLIT_LINK`** (strictly beat both `A2 = 66.972` and `A3 = 68.533` on unseen `val25` at `68.548 HOTA`).
  - Directly verified all 3 ZIPs under `/media/imc/data/mot-data/submissions/s36_rev2/`: each contains **35 / 35** expected `dancetrack*.txt` entries covering **`38,551`** frames with `bad_lines = 0` (valid frame range, `tid >= 1`, finite 10-column MOT format), and total rows `277,287` (`A0`), `277,287` (`A2`), `277,246` (`A5`) matching `test35_packaging_verification.json`.
  - Directly verified `dancetrack0003` (`<= 200f`, `2,168` rows) live full vs truncated causality (`200f` for `A0/A2`, `260f` for `A5`): `diffs_le_200 = 0` for all 3 arms (`cache_trunc_diffs_le_200 = 0` in `test35_packaging_verification.json`; cross-pipeline `emit_arm_from_cache` vs `s36r2_worker` diff on `A2` noted in §3).
- **Zero Auto-Upload & Zero Auto-Commit**: `auto_upload_executed = false` (`test35_packaging_verification.json`). `git status --short` confirms only untracked `scripts/s36r2_*.py` and `reports/feasibility/s36_rev2_st_idc_unlock_and_test35_20261213/`; `HEAD` remains unmodified at `c41f2d1`.

---

## Checks Summary

- **Executed Read-Only Checks**: Full SHA-256 verification (`25/25` `artifacts.json`, `147/147` `reused_s36_v1_hashes.json`), CSV primary-key uniqueness and `0.0` numeric parity checks (`aggregate_metrics.csv`, `per_sequence_metrics.csv`, `dev8_internal_metrics.csv`, `learning_curves.csv`), all `28/28` guard log & resource checks, live `mot-det` environment verification, `35/35` `gt_read=False` check, independent disk recomputation of `dt0004` & `dt0003` prefix causality, and full decompression/line validation of all 3 `test35` ZIPs.
- **Not Executed**: **`independent_reproduction: NOT_RUN`** (model training, SAM 2.1 inference, and official TrackEval were audited from saved outputs and telemetry without re-running GPU jobs or TrackEval).

**Verdict: `PASS`**
