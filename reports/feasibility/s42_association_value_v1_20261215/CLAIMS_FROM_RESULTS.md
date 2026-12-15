# Claims from Results — `s42_association_value_v1_20261215` (Round 1)

> **Audit Status:** `STOPPED` (`STOPPED_STAGE_B_REPAIR_BUDGET_EXHAUSTED`) · **Stage A:** `PASS` · **Stage B:** `INCOMPLETE / HALTED BEFORE SCORING` · **Compute:** CPU-only (`0.0 GPUh`, `CUDA_VISIBLE_DEVICES=""`) · **Independent Reproduction Claimed:** `false`

---

## 1. Strictly Supported Claims (Verified on Disk)

Only engineering provenance, Stage A historical/mathematical/truncation checks, and `train32` supervised fitting convergence are supported by the audited artifacts in `reports/feasibility/s42_association_value_v1_20261215/` and `manifests/protocols/s42_association_value_v1_20261215.yaml`.

### 1.1 Provenance & Input Locks (Stage A)
- **Check:** `provenance_and_40_cache_gt_locks` = `PASS` (`checks.json`, `evidence/stage_a_summary.json`).
- SHA-256 verification passed for the `train40` S36 caches, DanceTrack `train40` GT, S36 (`m3_train32.pt`) and S36-rev2 (`st_idc_train32.pt`) weights, split manifest (`dd0b7fefd353532e04fb36206c7a1cf624cc661054b198653173f23e320926ff`), S40 fit (`71a3abb16f711c4c1409f35ee25ee148a0aa1b056ba541cfac7eefcb8950fe0a`), and S40 artifacts (`25a800871aabd986ea256005d4ccf11c2c895924bc9b301f93fb6cdf9e848ac89`).
- Exact S40 MIX parameter `clamped_alpha = 0.9076528040395438` and exact `78,549`-row `motion_dev8` MIX key/box/score parity are verified (`evidence/stage_a_summary.json`).

### 1.2 Stage A 5-Anchor Historical TrackEval Parity (`motion_dev8`)
- **Check:** `stage_a_5_anchors_parity` = `PASS` (`checks.json`, `evidence/stage_a_summary.json`).
- All 5 historical anchors (`M3`, `MIX`, `K3` -> `A3_kin_035`, `K4` -> `A4_link_040`, `K5` -> `A5_split_045`) matched S40/S36-rev2 official TrackEval aggregate and per-sequence metrics on `motion_dev8` (`8` sequences, `7,565` frames) with `max_abs_diff = 0.0` across `HOTA`, `DetA`, `AssA`, `IDF1`, `MOTA` and `0` diff across integer counts `IDSW`, `FP`, `FN`, `Frag`.
- Upstream row-count accounting is confirmed: `M3` and `MIX` emit all `78,549` rows (`0` dropped overlaps), whereas `K3` drops `22` (`78,527` emitted), `K4` drops `24` (`78,525` emitted), and `K5` drops `24` (`78,525` emitted).

### 1.3 Mathematical Identity & Purity/Drift Feature Unit Tests
- **Check:** `unit_tests_and_prefix_truncation_parity` (`unit_tests`) = `PASS` (`evidence/stage_a_summary.json`).
- Following `attempt_002_stage_a_repair` (which fixed the synthetic zero-norm pointer test construction in `attempt_001_stage_a_initial`), all synthetic unit checks passed:
  - Pure same-identity merge payoff identity ($U = +h$): `pure_same_U_minus_h_abs = 8.881784197001252e-16`
  - Pure different-identity merge payoff identity ($U = -h$): `pure_diff_U_plus_h_abs = 8.881784197001252e-16`
  - Exhaustive small-assignment payoff-sum parity ($\sum U$ vs direct $\Delta \Phi$): `exhaustive_payoff_sum_max_diff = 6.661338147750939e-16`
  - Zero/unmatched control: `zero_unmatched_U = 0.0`
  - Boundedness/finiteness of features 21-24 (`synth_fv_21_24 = [0.4000000059604645, 1.0, 0.0, 0.0]`, `synth_gap_ratio_drift = 0.837837815284729`).

### 1.4 Stage A Causal Prefix-Truncation Parity (`dancetrack0012`)
- **Check:** `prefix_truncation_stage_a` = `PASS` (`evidence/stage_a_summary.json`).
- On `dancetrack0012` (`1,203` frames, `81` completed 15-frame blocks), all 7 block decoders (`NEW`, `CONST`, `KEEP`, `EDGE`, `LENGTH`, `SIGN`, `VALUE`) achieved `81/81` exact block-level decision parity under causal prefix truncation (`elapsed_seconds = 316.3119s`).
- **Scope qualifier:** This Stage A check verified decoder causality using Stage A initialization; Stage B trained-weight prefix truncation parity was `NOT_RUN` (`checks.json`).

### 1.5 `train32` Supervised Training Convergence (`E`, `S`, `V`) Without `dev8` GT Leakage
- In Stage B (`attempt_003_stage_b_initial`) prior to the row-assertion stop, the `train32` teacher dataset (`197,375` candidate edges) was constructed and three equal-architecture models (`E` on `y`, `S` on `sign_U`, `V` on `U_over_h`; `3,713` parameters each) were trained for `12` epochs (`386` batches/epoch, `4,632` cumulative optimizer steps, `2,368,500` cumulative sample exposures per model; `evidence/training_curves.csv`, `report.json`).
- Training MSE loss decreased monotonically from Epoch 1 to Epoch 12 with finite gradients (`evidence/training_curves.csv`):
  - `E` (`y`): `0.12730097` -> `0.05032555` (Epoch 12 `mean_grad_l2 = 0.100806`, `weight_l2_norm = 7.057555`)
  - `S` (`sign_U`): `0.13448691` -> `0.05730788` (Epoch 12 `mean_grad_l2 = 0.113803`, `weight_l2_norm = 7.006778`)
  - `V` (`U_over_h`): `0.04140330` -> `0.02448801` (Epoch 12 `mean_grad_l2 = 0.059020`, `weight_l2_norm = 7.974687`)
- **Zero `dev8` GT leakage:** Stage B halted before `dev8` prediction lock and before TrackEval scoring (`dev8_scoring_started = false`, `dev8_gt_accessed_in_stage_b = false`; `report.json`, `README.md`).
- **Scope qualifier:** Only `train32` training loss curves exist; no `dev8` closed-loop performance or validation loss can be inferred from these training curves.

---

## 2. Unsupported Claims & `NOT_RUN` Scope

Stage B halted at `scripts/s42_run.py:402` during the `NEW` decoder row-geometry assertion on `dancetrack0012` frame `855` (`float32(bx[3] - bx[1])` vs `float64(bx[3]) - float64(bx[1])`, observed `max diff = 3.051758e-5 > 1e-6`), because the single protocol-permitted compatibility repair (`compatibility_retry_total = 1`) had already been consumed in Stage A (`attempt_002_stage_a_repair`).

Consequently:
- **Zero `dev8` Stage B trajectories/metrics were locked or scored:**
  - `coverage.completed_deployable_conditions = 0 / 16` (`report.json`)
  - `coverage.completed_per_sequence_rows = 0 / 128` (`report.json`)
  - `coverage.oracle_separate_rows = 0` (`report.json`)
  - `aggregate_metrics.csv` and `per_sequence_metrics.csv` contain header rows only.
  - `checks.json`: `metric_export_matches_source = NOT_RUN`, `frozen_8_part_gate = NOT_RUN`, `stage_b_row_box_invariant = FAIL`.
  - Although `DET`, `MK3`, `MK4`, and `MK5` trajectories were emitted on the data disk before the crash (`partial_stage_b_artifacts.system_arms_emitted`), none of them were scored by TrackEval, and `NEW`, `CONST`, `KEEP`, `EDGE`, `LENGTH`, `SIGN`, `VALUE`, and `ORACLE` did not complete rollout (`report.json`).
- **Strictly NOT supported (no evidence exists):**
  1. **Any performance comparison** among `DET`, `MK3`, `MK4`, `MK5`, `NEW`, `CONST`, `KEEP`, `EDGE`, `LENGTH`, `SIGN`, or `VALUE` (or against `M3`, `MIX`, `K3`, `K4`, `K5` beyond Stage A historical parity).
  2. **Any claim on whether `VALUE` beats `C`, `L`, or `R`**, or satisfies any part of the frozen 8-part gate (`VALUE_minus_C`, `VALUE_minus_L`, `VALUE_minus_R`; `report.json: gate = null`).
  3. **Any `ORACLE` score or counterfactual delta-U / stratified `(pure, incomplete, mixed)` recovery or harm finding** (all `NOT_RUN`).
  4. **Any claim on Stage B trained-weight causal truncation parity** (only Stage A truncation ran; Stage B trained-weight truncation was `NOT_RUN`).

---

## 3. Exact Next Permitted Engineering Step

- **Authorization required before execution:** Under `manifests/protocols/s42_association_value_v1_20261215.yaml` (`compatibility_retry_total = 1`), the single allowed repair budget was exhausted by `attempt_002_stage_a_repair`. No further code edit or Stage B retry is permitted without explicit user authorization.
- **Permitted next action once authorized by the user:**
  1. Update the row-geometry invariant assertions in `scripts/s42_run.py:401-402` to cast endpoints before subtraction (`float(bx[2]) - float(bx[0])` and `float(bx[3]) - float(bx[1])`), matching `_rows_from_arrays`.
  2. Resume Stage B under the `S42` protocol (with documented user approval for the post-Stage-A repair / revised attempt budget) under a new immutable attempt ID, preserving `attempt_001`–`attempt_003` and completing rollout, prediction lock, `dev8` TrackEval scoring, trained-weight truncation check, and `ORACLE` counterfactual replay before enforcing the mandatory Round 1 stop.
