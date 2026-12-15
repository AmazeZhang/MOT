# Experiment Audit: `s42_association_value_v1_20261215` (S42 Round 1)

- **Audit Target**: `reports/feasibility/s42_association_value_v1_20261215/` and `/media/imc/data/mot-data/runs/s42_association_value_v1_20261215/`
- **Protocol**: `manifests/protocols/s42_association_value_v1_20261215.yaml` (`version: 1`, `round: 1`)
- **Task Contract**: `docs/a2a/S42_ASSOCIATION_VALUE_TASK.md`
- **Split Manifest**: `manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml` (SHA-256 `dd0b7fefd353532e04fb36206c7a1cf624cc661054b198653173f23e320926ff`)
- **Audit Mode**: Independent read-only engineering/experiment audit (CPU-only; zero files modified; zero GPU probes).

---

## AUDIT VERDICT

**AUDIT VERDICT: `PASS_WITH_CAVEATS`** (Engineering & Stage A verification **PASS**; Stage B cleanly **STOPPED** at `STOPPED_STAGE_B_REPAIR_BUDGET_EXHAUSTED` prior to `dev8` prediction lock, TrackEval scoring, and `dev8` GT access; **zero** new scientific scores or gate claims produced.)

All Stage A provenance locks (`40/40` caches, `40/40` GT files, S40/S36/S36-rev2 upstream artifacts), S40 `MIX` `78,549`-row exact parity (`0.0` diff), 5-anchor official TrackEval parity (`M3, MIX, K3, K4, K5` with `max_abs_diff = 0.000e+00`), synthetic `phi/U` & 24-dim feature unit tests, and `dancetrack0012` `81`-block x `7`-decoder prefix truncation parity pass independently. Attempt lineage and single-retry budget (`compatibility_retry_total = 1`) were strictly respected: `attempt_001_stage_a_initial` is preserved `FAILED`, Stage A consumed the single allowed compatibility repair (`attempt_002_stage_a_repair` `PASS`), and Stage B (`attempt_003_stage_b_initial`) halted cleanly at `scripts/s42_run.py:402` on a float32-vs-float64 box height subtraction tolerance mismatch (`3.051758e-5 > 1e-6` at `dancetrack0012` frame `855`) without executing a second unauthorized repair or touching `dev8` TrackEval/GT. All files in `artifacts.json` pass byte and SHA-256 verification, CSV metric tables contain headers only (`0` data rows), and CPU-only / split isolation constraints (`0 GPUh`, zero `val25/test35/SportsMOT/MOT17` access) hold. Metadata cleanup (fixing `README.md` line 3 fallback header, removing the non-existent `evidence/stage_b_overview.json` reference in `checks.json`, and adding `evidence/source_hashes.json` for untracked `scripts/s42_*.py`) was applied before finalizing `artifacts.json`.

---

## 1. Stage A Verification (Provenance, Parity, Unit Tests & Truncation)

| Check Item | Protocol Requirement | Independent Audit Observation | Status |
| --- | --- | --- | --- |
| Provenance & Input Locks | Lock split, upstream hashes (`S40`, `S36`, `S36-rev2`), `40` caches, `40` GT files, `seqinfo.ini`, exact `clamped_alpha` before execution; `train32` GT only in Stage A | Verified `stage_a/provenance_lock.json` (`status = LOCKED_BEFORE_EXECUTION`, `at = 2026-12-15T19:44:31.053469+08:00`): split SHA-256 (`dd0b7fef...`), `s40_artifacts_sha256` (`25a80087...`), and `s40_fit_sha256` (`71a3abb1...`) match `manifests/protocols/s42_association_value_v1_20261215.yaml`. All `40/40` S36 `.npz` caches and `40/40` DanceTrack `train` `gt/gt.txt` SHA-256 hashes match files currently on disk. Exact `clamped_alpha = 0.9076528040395438` matches S40 `fit_summary.json`. `stage_a/train32_gt.json` confirms strictly the `32` `motion_train` sequences were exported. | **PASS** |
| S40 `MIX` 78,549-Row Parity | Exact `(frame, tid)` keys, boxes, and scores vs S40 `MIX` across `motion_dev8` (`78,549` rows) | Independently compared all `8` `stage_a/anchor_predictions/MIX/*.txt` files against `/media/imc/data/mot-data/runs/s40_m3_output_controls_v1_20261215/predictions/MIX/*.txt`: `78,549` rows total, exact `(frame, tid)` key equality per sequence, and `max_val_diff = 0.0` (`<= 1e-6`). | **PASS** |
| 5-Anchor TrackEval Parity | `M3, MIX` vs S40 (aggregate + per-video); `K3, K4, K5` vs S36-rev2 `dev8_internal_metrics.csv` (`abs <= 1e-5`, integer counts exact) | Independently verified `stage_a/anchor_scores.json` against S40 `score_summary.json` (`M3, MIX`) and `S36-rev2 dev8_internal_metrics.csv` (`A3_kin_035, A4_link_040, A5_split_045`): `max_abs_diff = 0.0` across all float metrics (`HOTA, DetA, AssA, IDF1, MOTA`) and `0` diff across all integer counts (`IDSW, FP, FN, Frag`), with `per_seq_ok = true` on `M3` and `MIX`. `anchor_system_stats` records `22/24/24` dropped overlap rows for `K3/K4/K5` and `0` for `M3/MIX`. | **PASS** |
| Synthetic `phi/U` & Feature Unit Tests | Pure same/diff (`U = +/-h`), mixed plurality ties, unmatched `0`, exhaustive payoff sum vs direct `Phi`, ties/forbidden edges/dummies, delayed returns, `21-24` bounds & missing cosines | Verified `s42_features_and_targets.py:524-683` and `stage_a_summary.json`: `all_checks_passed = true`, `pure_same_U_minus_h_abs = 8.881784197001252e-16`, `pure_diff_U_plus_h_abs = 8.881784197001252e-16`, `exhaustive_payoff_sum_max_diff = 6.661338147750939e-16` (`<= 1e-13`), `zero_unmatched_U = 0.0`, `synth_fv_21_24 = [0.4000000059604645, 1.0, 0.0, 0.0]`, `synth_gap_ratio_drift = 0.837837815284729`. | **PASS** |
| Prefix Truncation Parity (`dancetrack0012`) | Exact decision and UID parity under prefix truncation at every completed block on `dev8[0]` (`dancetrack0012`) for all 7 block decoders | Verified `stage_a_summary.json` (`prefix_truncation_stage_a`) and `s42_decoders.py:765-799`: `seq = dancetrack0012` (`seq_len = 1203`), `total_completed_blocks = 81`, all `7` decoders (`NEW, CONST, KEEP, EDGE, LENGTH, SIGN, VALUE`, evaluated with shared `seed=73` initial MLP) passed `81/81` blocks (`elapsed_seconds = 316.3119`). Stage B trained-weight truncation (`s42_run.py:440`) is `NOT_RUN` due to the Stage B stop at line 402. | **PASS** (Stage A) / **NOT_RUN** (Stage B) |

---

## 2. Attempt Preservation, Compatibility Repair Budget & Stage B Halt Audit

1. **Attempt Lineage & Single-Repair Budget (`compatibility_retry_total = 1`)**:
   - **`attempt_001_stage_a_initial` (`FAILED`, preserved)**: Logged at `/media/imc/data/mot-data/runs/s42_association_value_v1_20261215/attempts/attempt_001_failed_stage_a/task-2776.log`. Failed with `AssertionError` in `run_synthetic_unit_tests()` (`s42_features_and_targets.py`, line `659` pre-repair, line `665` post-repair): `synth_zero_ptr` only zeroed late indices of `p_drift`, leaving the averaged 6-row `last8` pointer norm `> 1e-8`, falsifying `early_late_missing is True`.
   - **`attempt_002_stage_a_repair` (`PASS`, consumed 1/1 repair)**: Repaired the synthetic fixture (`s42_features_and_targets.py:658-669`, setting `ptrs_zero[:] = 0.0`), consuming the protocol's single permitted compatibility repair (`limits.compatibility_retry_total: 1`). Stage A then completed cleanly (`383.265s`, `max_rss_mib = 1097.188 MiB`, `disk_bytes = 21,901,888`).
   - **`attempt_003_stage_b_initial` (`FAILED_STOPPED`)**: Logged at `/media/imc/data/mot-data/runs/s42_association_value_v1_20261215/attempts/attempt_002_failed_stage_b/task-2794.log`. Halted cleanly without executing a 2nd code repair because `compatibility_retry_total = 1` was already exhausted.
2. **Stage B Partial Execution & Exact Failure Mechanism (`s42_run.py:402`)**:
   - **Completed prior to stoppage**:
     - Emitted the 4 new system baseline prediction sets under `stage_b/predictions/`: `DET` (`8` files, `78,549` rows), `MK3` (`8` files, `78,531` rows), `MK4` (`8` files, `78,523` rows), and `MK5` (`8` files, `78,520` rows).
     - Built the `train32` teacher edge dataset (`197,375` candidate edges) and fitted `E`, `S`, and `V` (`3,713` trainable parameters verified in `model_E.pt`, `model_S.pt`, `model_V.pt`; `12` epochs, `4,632` optimizer updates, `2,368,500` sample exposures each; final epoch MSE `0.050326`, `0.057308`, `0.024488` matching `evidence/training_curves.csv`).
   - **Exact failure point**: During `NEW` decoder rollout on `dancetrack0012` at `scripts/s42_run.py:402`:
     ```python
     assert abs(r[5] - max(1.0, float(bx[3] - bx[1]))) <= 1e-6
     ```
     In `s42_decoders.py:55-56` (`_rows_from_arrays`), box dimensions are computed after converting elements to Python `float` (`float64`): `x1, y1, x2, y2 = map(float, boxes_xyxy[k])`, `max(1.0, y2 - y1)`. In contrast, `s42_run.py:401-402` subtracted `np.float32` elements `bx[2] - bx[0]` and `bx[3] - bx[1]` prior to `float(...)`. Independent verification on `dancetrack0012` `mix_boxes` confirms `12` frames exceed `1e-6` in height (`max diff = 3.0517578125e-05` at frame `855`) and `3` frames exceed `1e-6` in width (`max diff = 1.52587890625e-05`).
   - **Clean Pre-Lock / Pre-Scoring / Pre-GT Halt Confirmed**: Verified `/media/imc/data/mot-data/runs/s42_association_value_v1_20261215/stage_b/` contains **only** `models/`, `predictions/{DET,MK3,MK4,MK5}`, and `training_curves.csv`. None of `NEW..VALUE` trajectories, Stage B trained-weight truncation checks (`s42_run.py:440`), `prediction_lock.json` (`s42_run.py:451`), `official_eval_11` / `stage_b11_scores.json` / `all_16_scores.json` (`s42_run.py:454-484`), `dev8_gt.npz` (`s42_run.py:487-504`), `oracle_predictions`, or `counterfactual_summary.json` exist. Zero `dev8` TrackEval scoring and zero Stage B `dev8` GT access occurred.

---

## 3. Artifact Integrity, CSV Completeness & Safety Isolation

- **`aggregate_metrics.csv` and `per_sequence_metrics.csv`**: Headers only (`0` data rows), matching `completed_deployable_conditions: 0`, `completed_per_sequence_rows: 0`, `oracle_separate_rows: 0`.
- **CPU-Only & Prohibited-Split Isolation**: `scripts/s42_common.py:7` hard-sets `CUDA_VISIBLE_DEVICES=""` prior to ML imports; zero GPU API calls exist in `scripts/s42_*.py`; zero `SportsMOT`/`MOT17` references; zero `val25`/`test35` access. `report.json` records `cpu_only: true`, `gpu_hours: 0.0`, `disk_bytes_run: 37848171` (`0.0352 GiB <= 5 GiB`), `max_rss_mib: 1097.188` (`1.071 GiB <= 16 GiB`).

---

## 4. Independent Reproduction Status & Caveats

- **Independent Reproduction Status**: **`NOT_RUN`** (`report.json` `independent_reproduction_claimed: false`).
- **Disclosed Caveats**:
  1. `attempts.json` directory vs ID numbering offset: `attempt_003_stage_b_initial` links to `attempts/attempt_002_failed_stage_b/task-2794.log`.
  2. Untracked source scripts (`scripts/s42_*.py`): `git_dirty.diff` is `0` bytes; exact SHA-256 hashes of the five `scripts/s42_*.py` files are recorded in `evidence/source_hashes.json`.
  3. Protocol scope boundaries: `motion_dev8` (`8` seqs, `7,565` frames) overlaps `YOLOX-X train40`; single seed (`73`); `K3-K5` and `MK3-MK5` drop `22-29` overlap rows during deduplication whereas block decoders preserve all `78,549` rows; `0/16` deployable conditions and `0/8` `ORACLE` sequences were scored.

---

## 5. Recommended Next Action

Approve fixing `scripts/s42_run.py:401-402` to compute `float64` box differences (`float(bx[2]) - float(bx[0])` and `float(bx[3]) - float(bx[1])`, matching `_rows_from_arrays` in `s42_decoders.py:55-56`) and resuming Stage B cleanly under a new immutable attempt ID (keeping `attempt_001_failed_stage_a` and `attempt_002_failed_stage_b` preserved).
