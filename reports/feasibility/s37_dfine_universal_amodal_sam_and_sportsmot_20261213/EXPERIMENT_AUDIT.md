# Experiment Audit Report: S37 (`s37_dfine_universal_amodal_sam_and_sportsmot_20261213`)

- **Audit Verdict**: **`PASS`** *(integrity, parity, hardware safety, immutability, resource ceilings, zero-leakage splits, and causality checks all passed; Stage A1 Pillar 2 `D-FINE-X` DanceTrack gate cleanly failed `-8.322` DetA on `motion_dev8` and skipped Stages C1/D per protocol; engineering repairs & failed attempts are preserved on disk and documented below; `independent_reproduction: NOT_RUN`)*
- **Protocol**: [`manifests/protocols/s37_dfine_universal_amodal_sam_and_sportsmot_20261213.yaml`](../../../manifests/protocols/s37_dfine_universal_amodal_sam_and_sportsmot_20261213.yaml) (`version: 1`, SHA-256 `1b22b57b40f283aec19ee1adfb785aae9b12b56296d7048b7d0088f927409d36`)
- **Task Document**: [`docs/a2a/S37_DFINE_UNIVERSAL_AMODAL_SAM_AND_SPORTSMOT_TASK.md`](../../../docs/a2a/S37_DFINE_UNIVERSAL_AMODAL_SAM_AND_SPORTSMOT_TASK.md)
- **Report Bundle**: `reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/`
- **Server Run Directory**: `/media/imc/data/mot-data/runs/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/`
- **Code Commit / Dirty State**: `e9df8b1ed08ee78740266473f1db0df74c9653be` (`dirty: true`, 15 untracked `scripts/s37_*.py` + report bundle recorded in `dirty_source_record.json`; 0 tracked files modified)
- **Independent Reproduction**: `NOT_RUN` *(audit verifies exported report bundle, source JSONs/CSVs, guard directories, SHA-256 ledgers, environment metadata, and immutability read-only without re-executing training/inference)*

---

## 1. Protocol & Task Reconciliation (`manifests/protocols/...` & Task Doc vs Executed Outputs)

| Stage | Protocol Scope | Executed Status | Gate / Key Evidence | Notes |
| --- | --- | --- | --- | --- |
| **A0** | 6-GPU UUID & env locks, isolated `dfine` env, `ustc-community/dfine-xlarge-obj2coco` download, GPU 1 smoke | `PASS` | `stage_a0.json`, `runtime_lock.json`, `stage_a0_dfine_smoke.json` (`smoke_loss=69.4263`, `trainable_params=62621560`, `unused_grad_params=0`, `peak_vram_gib=1.463`, physical GPU `1`) | Clean pass. |
| **B0 (Pillar 1)** | DanceTrack `val25` 3-seed (`{13, 37, 73}`) reusing S36 v1 `147` files | `PASS` (after 1 repair) | `stage_b0.json`, `stage_b0/official/metrics_summary.json`; seed 73 matches S36-rev2 anchors to `0.0` diff | M3 trained for `16` epochs in B0 (matching S36 v1 anchor recipe) rather than `20` epochs listed in YAML `training_and_calibration_specs` (which C2 used). Attempt 1 (`stage_b0_attempt1_feature_mismatch.json`) preserved. |
| **A1 (Pillar 2 Gate)** | Zero-leakage `motion_dev8` static `DetA` shootout (`D0_YOLOX` vs `D1` vs `D2_640` + max 1 `960` fallback) | `COMPLETED / GATE_FAILED` (`passed=false`) | `stage_a1.json` / `dfine_detector_shootout_dev8.json`: `D0_YOLOX=87.049`, `D1=63.686`, `D2_640=75.387`, `D2_960=78.727` (`delta=-8.322 < +0.50`) | Correctly triggered `on_fail: SKIP_STAGE_C1_AND_D_CONTINUE_TO_STAGE_C2_SPORTSMOT_AND_STAGE_E`. |
| **C1 (Pillar 2 Val25)** | DanceTrack `val25` D-FINE 6-arm 3-seed | `SKIPPED_STAGE_A1_NEGATIVE_GATE` | `stage_c1.json` (`passed=false`); `dancetrack_dfine_val25_aggregate.csv` has 6 `SKIPPED` rows; `per_sequence` & `seed_summary` have 0 data rows | Expected per Stage A1 gate failure. |
| **D (Test35 Packaging)** | Blind DanceTrack `test35` 4-ZIP packaging (no auto-upload) | `SKIPPED_STAGE_C1_GATE_NOT_MET` | `stage_d.json` / `test35_packaging_verification.json` (`passed=false`, `auto_upload_executed=false`) | `/media/imc/data/mot-data/submissions/s37` does not exist. |
| **C2 (Pillar 3 SportsMOT)** | SportsMOT `val45` 7-arm 3-seed (`Objects365+COCO -> train45`, zero external MOT) | `PASS` | `stage_c2.json`, `stage_c2/official/metrics_summary.json`; 5-seq holdout `DetA=86.799 >= 72.0`; `best_tau_det=0.55`; all 4 C2 gate criteria passed (`3/3` seeds, `+5.113` overall, `+5.624` volleyball, `+4.878` zero-shot DanceTrack M3, `causal_ok=true`) | 45/45 `val45` sequences and all 3 strata (15 Basketball / 15 Football / 15 Volleyball) complete. |
| **E (Report Export)** | Export CSVs, JSONs, SHA-256 ledgers, audits, handoff docs | `COMPLETED_PARTIAL_OR_MIXED_GATES` | `checks.json`, `artifacts.json`, `run_manifest.json`, `README.md`, etc. | All 22 data/metadata files listed in Task Doc §5 (plus `yolox_val25_3seed_per_sequence.csv`) are present prior to `EXPERIMENT_AUDIT.md` & `CLAIMS_FROM_RESULTS.md`. |

---

## 2. `artifacts.json` Integrity Verification (29 / 29 Pre-Audit Entries Verified)

Every entry in `reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/artifacts.json` was hashed directly from disk (`sha256` + `st_size`):
- **Total pre-audit entries**: `29` (`22` git report-bundle files + `6` server stage JSONs + `1` frozen open weight `sam2.1_hiera_large.pt`)
- **Missing files**: `0`
- **Byte-size or SHA-256 mismatches**: **`0 / 29`** (`100%` match)

| Artifact ID | Location | Bytes | SHA-256 Match |
| --- | --- | ---: | --- |
| `README` (`README.md`) | `git` | 1,938 | MATCH (`f353deb2...`) |
| `calibration_lock` (`calibration_lock.json`) | `git` | 8,806 | MATCH (`047ac32c...`) |
| `cases` (`cases.jsonl`) | `git` | 741 | MATCH (`325581aa...`) |
| `causality_checks` (`causality_checks.json`) | `git` | 2,051 | MATCH (`686e0a93...`) |
| `checks` (`checks.json`) | `git` | 612 | MATCH (`f5d8dccd...`) |
| `dancetrack_dfine_val25_aggregate` | `git` | 1,042 | MATCH (`9aee300e...`) |
| `dancetrack_dfine_val25_per_sequence` | `git` | 149 | MATCH (`d31dab5a...`) |
| `dancetrack_dfine_val25_seed_summary` | `git` | 132 | MATCH (`740ba91d...`) |
| `dfine_detector_shootout_dev8` | `git` | 1,707 | MATCH (`367a434d...`) |
| `diagnostics` (`diagnostics.json`) | `git` | 4,077 | MATCH (`cbd34eda...`) |
| `dirty_source_record` | `git` | 2,285 | MATCH (`5fce846d...`) |
| `environment_summary` | `git` | 459 | MATCH (`d11dd367...`) |
| `learning_curves` | `git` | 143,868 | MATCH (`ba2fd3a2...`) |
| `run_manifest` | `git` | 66,978 | MATCH (`b6640656...`) |
| `runtime_lock` | `git` | 4,461 | MATCH (`2f141336...`) |
| `sportsmot_val45_aggregate` | `git` | 15,177 | MATCH (`f2212818...`) |
| `sportsmot_val45_per_sequence` | `git` | 174,216 | MATCH (`3020e4e1...`) |
| `sportsmot_val45_seed_summary` | `git` | 5,965 | MATCH (`a581dc25...`) |
| `test35_packaging_verification` | `git` | 144 | MATCH (`b1466653...`) |
| `yolox_val25_3seed_aggregate` | `git` | 3,437 | MATCH (`32756964...`) |
| `yolox_val25_3seed_per_sequence` | `git` | 85,423 | MATCH (`d7ef05f9...`) |
| `yolox_val25_3seed_summary` | `git` | 1,444 | MATCH (`c7b8d5b7...`) |
| `stage_a0_json` | `server` | 213 | MATCH (`d626e767...`) |
| `stage_b0_json` | `server` | 27,908 | MATCH (`a25740c9...`) |
| `stage_a1_json` | `server` | 1,707 | MATCH (`367a434d...`) |
| `stage_c1_json` | `server` | 112 | MATCH (`21d1a8d3...`) |
| `stage_d_json` | `server` | 144 | MATCH (`b1466653...`) |
| `stage_c2_json` | `server` | 50,714 | MATCH (`da83b71c...`) |
| `sam2_large_ckpt` | `server` | 898,083,611 | MATCH (`2647878d...`) |

---

## 3. Report CSV Schema & `< 1e-9` Numerical Parity Verification (10 / 10 CSVs)

All 10 CSVs were checked for row count, column count, primary-key uniqueness (`pk_dup`), missing/extra cells, and exact numerical parity against `stage_b0/official/metrics_summary.json`, `stage_c2/official/metrics_summary.json`, `stage_b0.json`, `stage_c2.json`, and all `24` raw `curve.csv` files on disk (`models/dfine/*/curve.csv`, `stage_b0/seed{13,37}/*_curve.csv`, `stage_c2/seed{13,37,73}/*_curve.csv`):

| CSV File | Data Rows | Cols | PK Dup | Extra/Missing Cols | Source Comparison | Max Abs Diff | Status |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| `yolox_val25_3seed_aggregate.csv` | 14 | 19 | 0 | 0 (`missing_reason` empty on completed) | `stage_b0/official/metrics_summary.json` | `0.000e+00` | `PASS` |
| `yolox_val25_3seed_per_sequence.csv` | 350 | 19 | 0 | 0 | `stage_b0/official/metrics_summary.json` (`14 x 25 seqs`) | `0.000e+00` | `PASS` |
| `yolox_val25_3seed_summary.csv` | 6 | 13 | 0 | 0 | `stage_b0.json` (`summary_3seed`) | `0.000e+00` | `PASS` |
| `dancetrack_dfine_val25_aggregate.csv` | 6 | 19 | 0 | 0 (all 6 `SKIPPED`, empty metrics) | `stage_a1.json` (`passed=false`) | N/A (`SKIPPED`) | `PASS` |
| `dancetrack_dfine_val25_per_sequence.csv` | 0 | 19 | 0 | 0 (header-only) | `stage_a1.json` (`passed=false`) | N/A (`SKIPPED`) | `PASS` |
| `dancetrack_dfine_val25_seed_summary.csv` | 0 | 13 | 0 | 0 (header-only) | `stage_a1.json` (`passed=false`) | N/A (`SKIPPED`) | `PASS` |
| `sportsmot_val45_aggregate.csv` | 60 | 19 | 0 | 0 (`15 conds x 4 scopes`) | `stage_c2/official/metrics_summary.json` | `0.000e+00` | `PASS` |
| `sportsmot_val45_per_sequence.csv` | 675 | 19 | 0 | 0 (`15 conds x 45 seqs`) | `stage_c2/official/metrics_summary.json` | `0.000e+00` | `PASS` |
| `sportsmot_val45_seed_summary.csv` | 28 | 13 | 0 | 0 (`7 arms x 4 scopes`) | `stage_c2.json` (`summary_3seed`) | `0.000e+00` | `PASS` |
| `learning_curves.csv` | 816 | 12 | 0 | 0 (`samples_seen` only on D-FINE; `elapsed_seconds` empty) | All `24` raw `curve.csv` files (`816/816` rows matched) | `0.000e+00` | `PASS` |

- **Stage B0 Seed 73 Anchor Parity (vs S36-rev2 protocol anchors)**:
  - `A0_S0_PERSISTENT_SAM2`: `64.057457447052002` (diff `0.0`)
  - `A1_S0_RULE_CTRL`: `64.310419559478760` (diff `0.0`)
  - `A2_S0_M3_ONLINE`: `66.971623897552490` (diff `0.0`)
  - `A3_KIN_LINK_CTRL`: `68.533253669738770` (diff `0.0`)
  - `A4_ST_IDC_LINK`: `68.438911437988281` (diff `0.0`)
  - `A5_ST_IDC_SPLIT_LINK`: `68.547749519348145` (diff `0.0`)

---

## 4. Guard Directory Audit, GPU Safety, & Transparent Record of All Failures/Repairs

### 4.1 Guard vs Manifest Parity & GPU Safety
- **Guard Directories on Disk**: **`147`** under `/media/imc/data/mot-data/runs/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/guards/`
- **`run_manifest.json` (`attempts`) Count**: **`147`** (`132 COMPLETED`, `15 FAILED`)
- **Symmetric Set Difference (`guards/` vs `run_manifest.json`)**: `[]` (exact 1:1 correspondence)
- **Physical GPUs Observed across all 147 `launch.json` & `postflight.json` & `run_manifest.json`**: **`[1, 2, 3, 4, 6, 7]`**
- **Physical GPU `0` or `5` Usage**: **`0` hits** (`FORBIDDEN_HITS = []`)
- **UUID / `CUDA_VISIBLE_DEVICES` Mismatches**: **`0`** (`UUID_MISMATCHES = []`)
- **Kernel GPU Errors / Xids (`launch.json` / `postflight.json`)**: **`0`** (`KERNEL_ERRORS = []`)
- **Postflight Status**: `132/132` completed jobs have `postflight.json` with `status: "PASS"`; the `15` failed attempts exited prior to postflight and have `result.json` (`status: "FAILED"`, `exit_code: 1`) + `stdout.log` preserved.

### 4.2 Complete Log of Failed Attempts & Engineering Repairs
All failed attempts and source code edits across stages (`sources/stage_a0 -> stage_b0 -> stage_a1 -> stage_c2 -> final`) were preserved without deletion or silent replacement:

1. **Stage B0 — `stage_b0_attempt1_feature_mismatch.json` (`2026-12-13T19:24:12`)**:
   - **Cause**: Initial `sources/stage_a0/s37_amodal.py` re-implemented the 22-dim feature builder independently instead of importing `s36_amodal`, causing a feature mismatch on newly fitted seeds `{13, 37}` (`A2_S0_M3_ONLINE` scored `52.202` on seed 13 and `52.255` on seed 37 vs `66.972` on reused seed 73; `a2_wins_over_a0 = 1/3`, `passed = false`).
   - **Repair (`19:25:29`)**: `s37_amodal.py` was rewritten to delegate directly to `s36_amodal` (`AmodalRefinerMLP`, `build_amodal_feature`, `build_features_from_cache_npz`, etc.). `stage_b0` re-ran `b0_st32_s13_g1_r2`, `b0_st32_s37_g2_r1`, `b0_st40_s13_g1_r2`, `b0_st40_s37_g2_r1`, achieving `3/3` wins (`66.970 ± 0.007`). Both `stage_b0_attempt1_feature_mismatch.json` and all `r1`/`r2` guard dirs are preserved.
2. **Stage A1 — D-FINE Inference & DDP Training Engineering Repairs (`14` failed guard attempts preserved)**:
   - **`a1_d1_zs_t40_g{1,2,3,4,6,7}_r1` (`20:23:04–20:23:21`, 6 `FAILED`)**: `s37_dfine_infer.py` failed with `TypeError: Got unsupported ScalarType BFloat16` on `res["scores"].detach().cpu().numpy()`. Fixed by casting `.float()` before `.cpu().numpy()` and adding `use_kernels=False, local_files_only=True`; `a1_d1_zs_t40_g{1,2,3,4,6,7}_r2` (`20:23:53–20:29:11`) completed cleanly.
   - **`a1_d2_m32_ft_640_r1` (`20:31:09–20:31:48`, `FAILED`)**: `s37_dfine_train.py` failed with `ValueError: Kernel repository 'kernels-community/activation' could not verify publisher trust status`. Fixed by setting `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` and passing `use_kernels=False, local_files_only=True` in both `s37_dfine_train.py` and `s37_dfine_infer.py`.
   - **`a1_d1_zs_t40_g{1,2,3,4,6,7}_r3` (`20:32:43–20:33:00`, 6 `FAILED`)**: When `s37_stage_a1.py` was relaunched before adding an output-exists skip guard in `run_parallel_dfine_infer`, it re-triggered `a1_d1_zs_t40` (`r3`), hitting `NameError: name 'os' is not defined` in `s37_dfine_infer.py` (`os.environ[...]` placed before `import os`). Fixed by moving `import os` above `os.environ.setdefault(...)` and adding `if all((out_dir / s / "summary.json").exists() ...): return` to `s37_stage_a1.py`.
   - **`a1_d2_m32_ft_640_r2` (`20:33:33–20:33:51`, `FAILED`)**: `torch.multiprocessing.spawn` DDP failed with `AttributeError: Can't pickle local object 'make_collate_fn.<locals>.collate'`. Fixed by replacing the nested closure with top-level picklable `class DfineCollator`. Subsequently `a1_d2_m32_ft_640_r3` (`20:34:34–21:05:42`) and `a1_d2_m32_ft_960_r1` (`21:09:07–22:03:35`) completed cleanly.
3. **Stage C2 — AppleDouble `._*.jpg` & `link_tracklets_bounded` Same-Batch 2-Cycle Deadloop**:
   - **`c2_dfine_cal40_ft_r1` (`22:08:25–22:08:39`, `FAILED`)**: `PIL.UnidentifiedImageError: cannot identify image file '.../sportsmot/train/v_-6Os86HzwCs_c003/img1/._000001.jpg'` caused by macOS AppleDouble files in SportsMOT `img1/`. Fixed by filtering `not p.name.startswith("._")` in `s37_dfine_train.py`, `s37_dfine_infer.py`, and `_CleanImgDir` in `s37_engine.py`. Retry `c2_dfine_cal40_ft_r2` (`22:09:29–22:31:51`) and `c2_dfine_t45_ft_r1` (`22:50:48–23:16:39`) completed cleanly.
   - **`s37_st_idc.py` Deadloop Fix (`00:23–01:00`)**: During CPU tracklet linking on SportsMOT `val45`, `v_2QhNRucNC7E_c017` hung inside `resolve_root()` (`while idx in parent_of: idx = parent_of[idx]`) due to a same-batch 2-cycle (`A -> B` and `B -> A` committed in the same `linear_sum_assignment` batch). Fixed by implementing `link_tracklets_bounded` directly in `s37_st_idc.py` (instead of importing from `s36_st_idc`) with `if resolve_root(ii) == resolve_root(jj): continue` inside the commit loop (lines 551–552). Upon resuming `s37_stage_c2.py` at `01:00:21`, existing cache guards `c2_td{40,45,50,55}_g*_r2` and `c2_s0_{t45,v45}_g*_r2` ran `--skip-existing` (~8–13s each) and completed all 45/45 `val45` sequences (`v_2QhNRucNC7E_c017` present in all 15 `condition x seed` rows).
4. **Honesty of Repair Attempt Disclosure**:
   - Every failed attempt (`15/147`) and re-run (`_r2`, `_r3`) is faithfully logged in `run_manifest.json` (`attempts`) and `guards/`.
   - Sub-step retry counts remained `<= 2` per command (`a1_d2_m32_ft_640` had `r1, r2 -> r3`; `a1_d1_zs_t40` had `r1 -> r2` plus the accidental `r3` before skip guard; `c2_dfine_cal40_ft` had `r1 -> r2`). Note that `run_manifest.json` records `protocol.deviations: []`, while Stage B0 used `epochs=16` for M3 (aligning with S36 v1 anchor parity rather than the `20` epochs listed in protocol YAML line 163) and Stage A1 required 4 distinct pre-training code fixes across `s37_dfine_{train,infer}.py` and `s37_stage_a1.py`.

---

## 5. Immutability Verification

| Asset / Environment | Expected | Observed Directly | Status |
| --- | --- | --- | --- |
| Base `mot-det` env (`/home/imc/anaconda3/envs/mot-det/bin/python`) | `310` distributions, immutable vs S34 baseline | `310` (`importlib.metadata`), `matches_s34_baseline=True` *(note: `pip list` reports 308 because 2 distributions lack pip metadata)* | `PASS` |
| Isolated `sam2` env (`/media/imc/data/mot-data/envs/sam2/bin/python`) | `38` distributions, immutable vs S36 baseline | `38` (`importlib.metadata`), `matches_s36_baseline=True` | `PASS` |
| Isolated `dfine` env (`/media/imc/data/mot-data/envs/dfine/bin/python`) | New isolated env | `59` (`importlib.metadata`) | `PASS` |
| S36 v1 reused files (`reused_s36_v1_hashes.json`) | `147 / 147` untouched (`0` SHA-256 mismatches) | `147 / 147` verified, **`0` SHA-256 mismatches** | `PASS` |
| Historical runs `S21–S36-rev2` (`/media/imc/data/mot-data/runs/s{21..36}*` & `reports/feasibility/s{21..36}*`) | `0` files modified after S37 start (`2026-12-13T17:53:00+08:00`) | **`0` files modified** (`lstat` mtime check across all run dirs & report dirs) | `PASS` |
| Blind `test35` packaging & CodaBench upload | Zero auto-upload; skipped on C1 gate fail | `stage_d.json` `status=SKIPPED_STAGE_C1_GATE_NOT_MET`, `auto_upload_executed=false`; `/media/imc/data/mot-data/submissions/s37` does not exist | `PASS` |
| Independent reproduction | `NOT_RUN` | `NOT_RUN` (`checks.json` records `scripts/s37_report.py` internal parity checks) | `PASS` |

---

## 6. Resource Ceilings Verification

| Resource Metric | Protocol Limit | Observed Value | Evidence Source | Status |
| --- | ---: | ---: | --- | --- |
| Wall-clock hours | `<= 9.500 h` | **`7.797 h`** (`28,067.59 s`) | `stage_a0.json` (`17:53:13`) -> `stage_c2.json` (`01:41:00`), `run_manifest.json` | `PASS` |
| GPU device hours | `<= 45.000 GPUh` | **`21.727 GPUh`** | Sum of `gpu_seconds` across 147 `guards/*/result.json` in `run_manifest.json` | `PASS` |
| Extra disk usage | `<= 30.000 GiB` | **`7.634 GiB`** (`8,196,758,671 bytes`) | Direct recursive walk of `RUN_DIR`, `weights/dfine/dfine-xlarge-obj2coco`, `envs/dfine` | `PASS` |
| Peak VRAM per GPU | `<= 22.000 GiB` | **`6.068 GiB`** (`6.067890 GiB`) | `models/dfine/d2_dance_m32_960/train_summary.json` (max across all JSON telemetry; SAM 2.1 max `5.711 GiB`) | `PASS` |

---

## 7. Zero-Leakage Splits, `gt_read=false`, & Causality Integrity

- **DanceTrack Split Separation** (`split_sequences()`):
  - `motion_train32` (`32`) $\cap$ `motion_dev8` (`8`) $= \emptyset$; union $=$ `train40` (`40`)
  - `train40` (`40`) $\cap$ `val25` (`25`) $= \emptyset$; `train40` $\cap$ `test35` (`35`) $= \emptyset$; `val25` $\cap$ `test35` $= \emptyset$
  - `D-FINE` DanceTrack training (`d2_dance_m32_640`, `d2_dance_m32_960`) touched strictly `motion_train32` (`32` seqs) and selected strictly on `motion_dev8` (`8` seqs); `val25` and `test35` were never touched by `D-FINE` training or calibration.
- **SportsMOT Split Separation** (`split_sequences()`):
  - `sports_cal_train40` (`40`) $\cap$ `sports_cal_holdout5` (`5`) $= \emptyset$; union $=$ `sports_train45` (`45`)
  - `sports_train45` (`45`) $\cap$ `sports_val45` (`45`) $= \emptyset$; `sports_val45` strata = Basketball (`15`), Football (`15`), Volleyball (`15`)
  - `tau_det=0.55` and `SP_A3/A4/A5` thresholds were calibrated strictly on `sports_cal_holdout5` using `sp_dfine_cal40_640` + `m3_cal40` + `st_idc_cal40`; `sports_val45` had zero tuning/early stopping.
- **Zero-GT Detection Guarantee (`gt_read=false`)**:
  - Verified **`151 / 151`** sequence `summary.json` files across all 6 `dfine_det/*` directories (`dance_dev8_d2_m32_640`: `8`, `dance_dev8_d2_m32_960`: `8`, `dance_train40_d1_zeroshot`: `40`, `sports_holdout5_cal`: `5`, `sports_train45`: `45`, `sports_val45`: `45`): **`0` violations** (every file has `"gt_read": false`).
- **Causality Truncation Checks (`causality_checks.json` / `stage_c2.json`)**:
  - `dancetrack_dfine_dt0004`: `null` (Stage C1 skipped)
  - `dancetrack_dfine_test35_dt0003`: `null` (Stage D skipped)
  - `sportsmot_c011` (`v_00HRwkvvjtQ_c011`, `prefix_checked=200`, `full_rows_le_200=1993`, `trunc_rows_le_200=1993`):
    - Online `0f` arms (`SP_A0_PERSISTENT_SAM2`, `SP_A1_RULE_CTRL`, `SP_A2_M3_ZERO_SHOT_DANCE`, `SP_A2_M3_INDOMAIN`): `trunc_frames=200`, `exact_diffs=0`, `max_lookahead_verified=0`, `passed=true` (`4/4`)
    - Near-online `<=60f` arms (`SP_A3_KIN_LINK_CTRL`, `SP_A4_ST_IDC_LINK`, `SP_A5_ST_IDC_SPLIT_LINK`): `trunc_frames=260`, `exact_diffs=0`, `max_lookahead_verified=60 <= 60`, `passed=true` (`3/3`)
