# Experiment Audit: `s42_stage_b_resume_004_v1_1_20261215` (S42 Round 1 · `attempt_004_stage_b_resume`)

- **Audit Target**: `reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/` and `/media/imc/data/mot-data/runs/s42_stage_b_resume_004_v1_1_20261215/`
- **Protocol**: `manifests/protocols/s42_stage_b_resume_004_v1_1_20261215.yaml` (`version: "1.1"`, `attempt_id: attempt_004_stage_b_resume`, `parent_attempt: attempt_003_stage_b_initial`) inheriting `manifests/protocols/s42_association_value_v1_20261215.yaml` (`version: 1`, `round: 1`)
- **Task Contracts**: `docs/a2a/S42_STAGE_B_RESUME_004_TASK.md` and `docs/a2a/S42_ASSOCIATION_VALUE_TASK.md`
- **Audit Mode**: Independent read-only engineering/experiment audit (CPU-only; zero files modified; zero GPU probes).

---

## AUDIT VERDICT

**AUDIT VERDICT: `PASS_WITH_CAVEATS` (Engineering & Execution Audit `PASS`; Primary Research Gate `FAIL` -> `FAIL_CLOSE_S42_NO_RETUNE`)**

All R0–R3 engineering, immutability, precision-regression, causality, prediction-locking, TrackEval completeness, CSV export (`max_abs_diff = 0.000e+00 < 1e-9`), and artifact-hash checks pass independently. `OLD_RUN` and `OLD_REPORT` remain strictly unmodified, `0` new optimizer steps and `0` new training exposures occurred, and CPU-only / cumulative budget constraints (`931.121s <= 21600s` total wall, `471.856s <= 10800s` Stage B wall, `86,802,235` bytes `<= 5 GiB` disk, `0.0 GPUh`) hold. On the frozen 8-part joint confirmation gate, `VALUE` (`HOTA=62.086964`) passes `1/8` criteria (`DetA` delta `+0.107944 >= -0.30`) and fails `7/8` against strongest system baseline `C = MK3` (`HOTA=63.527089`), strongest equal-structure control `L = KEEP` (`HOTA=63.122654`, bit-identical to `MIX`), and overall reference `R = MK3`, triggering the protocol's mandatory `FAIL_CLOSE_S42_NO_RETUNE` stop.

---

## 1. R0 Read-Only Reuse, Immutability & Budget Accounting

| Check Item | Protocol Requirement | Independent Audit Observation | Status |
| --- | --- | --- | --- |
| `OLD_REPORT` Immutability | `reports/feasibility/s42_association_value_v1_20261215` unmodified; `artifacts.json` matches inherited hash | Verified `OLD_REPORT/artifacts.json` SHA-256 = `ccac232662c007dad7d117139906402d834ac90997769485d9f63483a9fabab5`; all `13/13` entries pass byte and SHA-256 verification. | **PASS** |
| `OLD_RUN` Immutability & Pre-Scoring State | `/media/imc/data/mot-data/runs/s42_association_value_v1_20261215` unmodified; zero prior Stage B scoring/locking/`dev8` GT | Verified latest `OLD_RUN` mtime is `2026-12-15T19:52:38.335832` (`stage_a/git_dirty.diff`), with `0` files modified after `19:53:00` (prior to `attempt_004` start `20:33:47+08:00`). None of the 9 forbidden Stage B post-stop outputs (`prediction_lock.json`, `stage_b11_scores.json`, `all_16_scores.json`, `official_eval_11`, `dev8_gt.npz`, `oracle_*`, `counterfactual_summary.json`, `stage_b_summary.json`) exist in `OLD_RUN`. `OLD_RUN/stage_b/predictions` contains strictly `['DET', 'MK3', 'MK4', 'MK5']`. | **PASS** |
| Inherited Hashes & Repair Diff | Inherited `v1` protocol/task, `stage_a_summary`, `training_curves`, `scripts/s42_run.py` (`401-402`), reused anchors/B4/models match | Verified exact SHA-256 matches: `v1` protocol (`627e2ef6...`), `v1` task (`0dd08700...`), `stage_a_summary.json` (`12efa624...`), `training_curves.csv` (`c60c1ae5...`), `scripts/s42_run.py` (`edd65545...`). `git diff bcf2e07..4b569a0 -- scripts/s42_run.py` confirms changes strictly to lines `401-402` (`float(bx[2]) - float(bx[0])`, `float(bx[3]) - float(bx[1])`). All `40` anchor `.txt` files, `32` B4 `.txt` files (copied to `NEW_RUN/predictions` with `0` byte/hash mismatches), and `5` model/scaler files (`shared_init.pt`, `scaler_stats.npz`, `model_E.pt`, `model_S.pt`, `model_V.pt`) match `evidence/stage_r0_lock.json`. | **PASS** |
| Zero Retraining | `0` new optimizer steps, `0` new training exposures | Verified `reused_model_meta` and `s42_resume_004.py`: `E/S/V` loaded read-only on CPU (`weights_only=True`, `strict=True`, `eval()`) with `updates=4632`, `samples_exposed=2368500` from `attempt_003`; `new_optimizer_steps = 0`, `new_training_exposures = 0`. | **PASS** |
| Cumulative Wall, Disk & CPU-Only Limits | Total wall `<= 21600s` (6h), Stage B wall `<= 10800s` (3h), total disk `<= 5 GiB`, Stage B disk `<= 4 GiB`, `0 GPUh`, zero GPU probing | Verified: prior conservative wall = `76.0s` (`attempt_001` est.) + `383.265s` (`attempt_002` exact) + `102.558s` (`attempt_003` mtime diff `102.557622s`) = `561.823s`; + `369.2981s` (`369.3s`) resume = `931.121s` (`931.1s <= 21600s`). Stage B cumulative = `102.558s + 369.2981s = 471.856s` (`471.9s <= 10800s`). Disk verified on disk: `OLD_RUN` `37,848,171` B (`OLD_RUN/stage_b` `15,931,693` B) + `NEW_RUN` `48,954,064` B = `86,802,235` B (`86.80 MB` / `82.78 MiB <= 5 GiB`); Stage B cumulative `64,885,757` B (`<= 4 GiB`). `CUDA_VISIBLE_DEVICES=""` set prior to ML imports (`s42_common.py:7`); zero GPU APIs/probes in `scripts/s42_*.py`; `gpu_hours = 0.0`, `max_rss_mib = 1114.266 MiB <= 16 GiB`. | **PASS** |

---

## 2. R1 Float32 Precision Regression (`stage_r1_regression.json`)

- **Synthetic Float32 Axis Test (`256 + 2^-15 .. 800`, width & height)**: Independently verified `old_err_w = old_err_h = 3.0517578125e-05` (`2^-15`), `new_err_w = new_err_h = 0.0`, and deliberate `+1e-4` perturbation rejected on both width and height axes under `1e-6` tolerance (`perturb_1e4_rejected_w = true`, `perturb_1e4_rejected_h = true`).
- **Archived `dancetrack0012` Frame `855` & All `78,549` `dev8` `MIX` Rows**: Independently verified across all `8` `dev8` sequences (`78,549` total rows). On `dancetrack0012` frame `855` (`row_idx=8707`, `tid=16`), the archived float32 subtraction error `3.0517578125e-05 > 1e-6` is reproduced and reduced to `0.0` under float64 endpoint subtraction (`new_max_err_w = 0.0`, `new_max_err_h = 0.0` across all `8` sequences).

---

## 3. R2 Decoder Completeness, Prefix Causality & Pre-Scoring Lock

| Check Item | Protocol Requirement | Independent Audit Observation | Status |
| --- | --- | --- | --- |
| 7 Block Decoders (`NEW..VALUE`) | All `7` decoders complete on `dev8`, preserving all `78,549` rows, unique `(frame, uid)`, finite boxes/scores | Independently verified all `56` prediction files (`7` arms x `8` sequences): exactly `78,549` rows per arm, `0` duplicate `(frame, uid)` keys, finite checks enforced in `s42_resume_004.py:452-460`. `KEEP` produces bit-identical `.txt` files (`sha256` & `bytes` match `MIX` on all `8/8` sequences). | **PASS** |
| Trained-Weight Prefix Truncation | Exact decision and UID parity at every completed block on `dancetrack0012` for all `7` decoders using trained weights | Verified `evidence/block_and_oracle_stats.json` (`trunc_trained`): `seq = dancetrack0012` (`seq_len = 1203`), `7` arms x `81` completed blocks (`567` checks) = `PASS`. | **PASS** |
| `128`-File Pre-Scoring Lock | Lock `40` Stage A + `32` Stage B4 + `56` block predictions prior to TrackEval scoring and `dev8` GT export | Verified `evidence/stage_r2_prediction_lock.json` (`locked_before_scoring = true`, `locked_files_count = 128`, `at = 2026-12-15T20:37:55.855768+08:00`) precedes `attempt_004_score_11_arms` (`started_at = 2026-12-15T20:37:55.858023+08:00`) and `attempt_004_export_dev8_gt` (`started_at = 2026-12-15T20:39:23.114142+08:00`). All `128` file sizes and SHA-256 hashes match files on disk. | **PASS** |

---

## 4. R3 TrackEval Completeness, Export Integrity, Counterfactuals & Gate Check

- **TrackEval Coverage & Export Parity**: Verified `aggregate_metrics.csv` (`16` data rows) and `per_sequence_metrics.csv` (`128` data rows) match `NEW_RUN/all_16_scores.json` (and underlying `OLD_RUN/stage_a/anchor_scores.json` + `NEW_RUN/stage_b11_scores.json`) with **`max_abs_diff = 0.000e+00`** (`< 1e-9`) across all float (`HOTA, DetA, AssA, IDF1, MOTA`) and integer (`IDSW, FP, FN, Frag`) columns.
- **Separate Offline `ORACLE`**: `evidence/oracle_metrics.csv` (`1 + 8` rows; `COMBINED_SEQ`: `HOTA=80.247450`, `DetA=82.784957`, `AssA=77.863050`, `IDF1=87.327120`, `IDSW=1052`) matches `NEW_RUN/oracle_scores.json` (`max_abs_diff = 0.000e+00`), preserves `78,549` rows with `0` duplicate keys, and is strictly excluded from the `16` deployable conditions.
- **Counterfactual Stratification (`evidence/counterfactual_strata.csv`, `evidence/counterfactual_cases.json`)**: Independently verified across `509` blocks (`VALUE` pre-decision states) vs `NEW, CONST, KEEP, EDGE, LENGTH, SIGN, ORACLE`:
  - `blocks_identical` separated cleanly (`8, 178, 345, 316, 319, 363, 204`); `blocks_changed = mixed + incomplete + pure` (`501, 331, 164, 193, 190, 146, 305`).
  - Priority order `mixed > incomplete > pure` strictly enforced (`s42_decoders.py`). `pure` has `0` changed blocks and `zero_blocks = 0` across all `7` comparisons.
  - `VALUE` vs `KEEP`: `total_delta_U = -72.733121` (`164` changed blocks: `mixed 141` [`+65/-76/0:0`], `incomplete 23` [`+9/-14/0:0`]); vs `EDGE`: `+446.309585`; vs `LENGTH`: `+344.866292`; vs `SIGN`: `+83.935822`; vs `ORACLE`: `-11147.031588`. `first3_pos`, `first3_neg`, and `first3_zero_changed` (empty where `zero_blocks = 0`, `first3_pos` empty for `VALUE_vs_ORACLE`) are exported per comparison.
- **Eight-Part Joint Gate Verification (`VALUE` HOTA `62.086964` vs `C = MK3` `63.527089`, `L = KEEP` `63.122654`, `R = MK3` `63.527089`)**:
  1. `VALUE_minus_C_HOTA >= +1.50`: `-1.440126` -> **`FAIL`**
  2. `VALUE_minus_C_AssA >= +2.50`: `-2.251706` -> **`FAIL`**
  3. `VALUE_minus_C_IDF1 >= +1.00`: `-3.234198` -> **`FAIL`**
  4. `VALUE_minus_L_HOTA >= +0.50`: `-1.035690` -> **`FAIL`**
  5. `VALUE_minus_L_AssA >= +0.50`: `-1.484329` -> **`FAIL`**
  6. `VALUE_vs_R_strict_wins >= 5/8`: `2/8` (`dancetrack0037`, `dancetrack0044`) -> **`FAIL`**
  7. `VALUE_minus_R_DetA >= -0.30`: `+0.107944` -> **`PASS`**
  8. `VALUE_minus_R_IDSW <= 0`: `+126` (`1030 - 904`) -> **`FAIL`**
  - **Result**: `1/8 PASS` -> **`FAIL_CLOSE_S42_NO_RETUNE`**.

---

## 5. Artifact Integrity, Reproduction Status & Caveats

- **`artifacts.json` Verification**: All `17/17` core bundle entries + `EXPERIMENT_AUDIT.md` & `CLAIMS_FROM_RESULTS.md` (`19/19` total after audit export) pass independent byte-size and SHA-256 verification.
- **Independent Reproduction Status**: **`NOT_RUN`** (`report.json`: `independent_reproduction_claimed: false`).
- **Disclosed Caveats**:
  1. **Untracked `s42_resume_004.py` (`git_dirty.diff` = `0` bytes)**: Because `scripts/s42_resume_004.py` (and the new report directory) is untracked (`git status`: `?? scripts/s42_resume_004.py`), `evidence/git_dirty.diff` is `0` bytes (`e3b0c442...`); exact SHA-256 hashes of `scripts/s42_resume_004.py` (`185bb7e5...`) and all `scripts/s42_*.py` files are recorded in `evidence/stage_r0_lock.json`.
  2. **Development Split & Detector Overlap**: Evaluation covers `motion_dev8` (`8` sequences, `7,565` frames) only, which overlaps `YOLOX-X` `train40` and was previously inspected during earlier development.
  3. **Single Seed & Protocol Stop**: Single training seed (`73`); `val25` and `test35` remain untouched per Round 1 and v1.1 protocol, and the route closes at `FAIL_CLOSE_S42_NO_RETUNE` without retuning.
  4. **Row-Count Asymmetry (`K3-K5` / `MK3-MK5` vs Block Decoders)**: System linkers drop rare negative-lag overlap frames during deduplication (`K3: 78,527`, `K4: 78,525`, `K5: 78,525`, `MK3: 78,531`, `MK4: 78,523`, `MK5: 78,520`), whereas all `7` block decoders and `ORACLE` preserve all `78,549` `MIX` rows (`0` dropped rows).
