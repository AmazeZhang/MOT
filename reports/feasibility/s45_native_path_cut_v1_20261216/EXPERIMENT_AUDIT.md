# S45 Independent Read-Only Experiment Audit (`s45_native_path_cut_v1_20261216`)

- **Audit Verdict:** `PASS_WITH_CAVEATS`
- **Audit Mode:** Strict read-only inspection and independent hash/CSV/JSON/gate/table recomputation against [`docs/a2a/S45_NATIVE_PATH_CUT_TASK.md`](../../../docs/a2a/S45_NATIVE_PATH_CUT_TASK.md), [`manifests/protocols/s45_native_path_cut_v1_20261216.yaml`](../../../manifests/protocols/s45_native_path_cut_v1_20261216.yaml), and [`docs/experiment_reporting.md`](../../../docs/experiment_reporting.md).
- **Independent Reproduction:** `independent_reproduction: NOT_RUN` (verified persisted outputs, locks, source scripts, logs, raw TrackEval JSONs, CSVs, and ran [`scripts/s45_recompute_from_table.py`](../../../scripts/s45_recompute_from_table.py) against exported compressed tables without re-executing Stage A/B pipelines or TrackEval).

---

## 1. Stage A CPU-Only Locks, Fixtures & Blind Partition (`PASS`)

- **CPU-Only Execution (`evidence/stage_a_summary.json`):** `scripts/s45_stage_a.py` sets `CUDA_VISIBLE_DEVICES=""` and single-threaded BLAS before imports; `stage_a_summary.json` records `gt_read: false`, `gpu_probed: false`, `gpu_hours: 0.0`, `wall_seconds: 222.79` (`<= 7200s`), `run_disk_gib: 0.0137` (`<= 2.0 GiB`), `max_rss_mib: 1171.87` (`<= 32 GiB`), and `decision: "PASS_TO_B"`.
- **Provenance & Repository Locks (`evidence/stage_a_lock.json`):** Independently re-verified on disk:
  - **18/18 S45 locks:** exact match on working-tree bytes, LF-normalized bytes, and `git HEAD` SHA-256.
  - **23/23 S44 locks:** `21/23` exact working-tree byte match; `2/23` (`reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/{aggregate_metrics,per_sequence_metrics}.csv`) differ on disk by CRLF line endings while matching `git HEAD` and LF-normalized SHA-256 (`git_and_lf_match: true`), explicitly permitted under `provenance.upstream` in the protocol.
  - **40/40 `F` & 32/32 `R` prediction locks:** exact SHA-256 match against `s44_exchange_credit_v1_20261215/evidence/f_lock.json` (`264,279` `train32` + `78,531` `dev8` rows) and `per_sequence_graph_summary.csv` (`263,399` `train32` rows).
  - **External / Protocol Locks:** `protocol_sha256` (`bb0f731c...`), `task_sha256` (`324661a2...`), `fixture_sha256` (`a6291c4e...`), `split_sha256` (`dd0b7fef...`), `train_gt_npz_sha256` (`d0b92a12...`), TrackEval parent commit (`ffc0e905ac196a603027eca8d18fb0dff48c8bcc`), and `alpha = 0.9076528040395438` all match.
- **Unit Tests & Fixtures (`evidence/stage_a_summary.json`, `manifests/fixtures/s45_native_path_cut_v1.json`):** Persisted checks record `6` `integer_cut` fixtures, `3` `one_track` fixtures (`one_track_max_abs_err = 2.220e-16 <= 1e-10`), `300` `Random(73)` brute-force optimality/tie checks, `huge_int_non_overflow: true`, and `6` extra edge-case checks (`empty_side_fail_guard`, `extra_cell_empty_r`, `equidistant_earlier_tie`, `duplicate_term_additivity`, `uniform_byte_and_anchor_offset`, `fold_gt_and_scaler_isolation`) all `passed: true`.
- **Blind `train32` Partition & Feature Lock:** Verified `/media/imc/data/mot-data/runs/s45_native_path_cut_v1_20261216/stage_a/train32_blind_bundle.pkl` (`sha256 = d8b35e4054e1c664e21d5a83d39e7ce87e9fdae208740fdd2e724d2dc816e8b6` exact match; mtime `01:27:24.39` strictly preceding Stage B lock `01:28:33.81`) contains only `['parts_by_seq', 'terms_by_seq', 'feats_by_seq']` for all `32` sequences (`264,279` F rows, `263,399` R rows, `257,910` anchors, `1,158` cells [`1,155` anchored + `3` extra], `5,706` pair terms) with `gt_read: false`.

---

## 2. Stage B CPU-Only Fitting, Oracle Bounds, Parity, Table Recompute & Gate B (`PASS`)

- **CPU-Only Execution (`evidence/stage_b_summary.json`, `evidence/attempts.json`):** `scripts/s45_stage_b.py` enforces `CUDA_VISIBLE_DEVICES=""` and 1-thread BLAS; `stage_b_summary.json` records `gpu_hours: 0.0`, `wall_seconds: 502.27` (`<= 6300s`), `new_disk_gib: 0.1644` (`<= 3.0 GiB`), and `max_rss_mib: 1174.87`. All `13` subprocess entries in `evidence/attempts.json` are CPU-only `s42_score_helper.py` evaluations (`returncode = 0`, exact log SHA-256 match).
- **GT Pre-Quantization Oracle Bounds (`evidence/oracle_checks.json`):** Independently verified across all `32/32` `train32` sequences: `quant_bound == n_terms * 1e-6`, `lb_gt_split <= q_gt_split + tol_sum`, `lb_gt_cut <= q_gt_cut + tol_sum`, and `q_gt_cut >= max(q_f, q_r) - quant_bound - tol_sum` (`tol_sum = 1e-8 * (n_f_rows + n_r_rows)`).
- **4-Fold Quadratic Ridge Fits (`evidence/stage_b_summary.json`, `diagnostics.json`):** `4` folds (`fold 0..3`), each with `params_total = 300`, `params_nonintercept = 299`, `optimizer_steps = 0`, `rank = 201`, `n_samples == exposures` (`4653, 4253, 4391, 3821`), and `heldout_samples` summing to `1053 + 1453 + 1315 + 1885 = 5706`. `final_fit` is `null` (full-train32 refit cleanly skipped on Gate B failure).
- **Pre-Score Prediction Lock & Exact `F/R` Parity vs S44:** `stage_b_prediction_lock.json` (`01:28:33.817867+08:00`) precedes the first TrackEval run (`01:28:33.818951+08:00`). Independently compared `stage_b/scores/{F,R}.json` against S44 `stage_c/scores/{F,R}.json` on `COMBINED_SEQ` and all `32` sequences: `max_abs_diff = 0.000e+00`, exact integer equality on `IDSW/FP/FN/Frag` (`F = 81.272388 HOTA / 73.091614 AssA / 1027 IDSW`; `R = 81.659102 HOTA / 73.860854 AssA / 764 IDSW`).
- **Metric Table Coverage (`aggregate_metrics.csv`, `per_sequence_metrics.csv`):**
  - `aggregate_metrics.csv`: `24` rows (`13` `motion_train32_*` `COMPLETED` + `11` `motion_dev8_*` `NOT_RUN` with blank metrics and `missing_reason = NOT_RUN_STOPPED_AT_STAGE_B_STOP_TRAIN`), `0` duplicate keys.
  - `per_sequence_metrics.csv`: `504` rows (`416` `COMPLETED` + `88` `NOT_RUN`), `0` duplicate keys.
- **Compressed Table Recompute Check (`scripts/s45_recompute_from_table.py`):** Verified `evidence/train32_unit_decisions.csv.gz` (`1,158` unit rows) and `evidence/train32_terms_compressed.csv.gz` (`5,706` term rows); executed `CUDA_VISIBLE_DEVICES="" /media/imc/data/mot-data/envs/s01-motip/bin/python /home/imc/yzy/MOT/scripts/s45_recompute_from_table.py`, returning `{"status": "PASS", "checked_sequences": 32, "checked_cells": 1158}` (exact bit-for-bit match on `VIDEO`, `GROUP`, `SPLIT`, `FLAT`, `CUT`, `GT_SPLIT`, `GT_CUT`).
- **Gate B 5-Part Conjunctive Check -> `STOP_TRAIN`:** Independently recomputed directly from `aggregate_metrics.csv` and `evidence/train32_unit_decisions.csv.gz`:
  - Best parent: `R` (`81.659102 > 81.272388`); best native control: `VIDEO` (`81.678116`).
  - `G1` (`CUT - best_parent HOTA >= +0.25`): `81.166792 - 81.659102 = -0.492311` -> **FAIL**
  - `G2` (`CUT - best_parent AssA > 0`): `72.797441 - 73.860854 = -1.063412` -> **FAIL**
  - `G3` (`CUT - SPLIT HOTA >= +0.15`): `81.166792 - 80.841070 = +0.325722` -> **PASS**
  - `G4` (`CUT HOTA > max(6 native controls)`): `81.166792 - 81.678116 = -0.511324` -> **FAIL**
  - `G5` (`mixed anchored-cell videos >= 4`): `30/32` videos -> **PASS**
  - Result: `2/5` passed -> **`STOP_TRAIN`**.

---

## 3. Stage C Strictly `NOT_RUN` (`PASS`)

- Confirmed `/media/imc/data/mot-data/runs/s45_native_path_cut_v1_20261216/stage_c` and `/media/imc/data/mot-data/runs/s45_native_path_cut_v1_20261216/stage_b/final_model_train32.pkl` do not exist.
- Confirmed `evidence/attempts.json` contains only the `13` `train32` CPU `stage_b_score_*` commands (`0.0000 GPUh`, zero `nvidia-smi` / GPU preflight artifacts, zero `s44_sam_reverse.py` calls, zero `dev8` sequence evaluations, zero `dev8` GT access, physical GPUs `0` and `5` completely untouched).
- `omissions.json` (`not_run_stages: ["C"]`), `aggregate_metrics.csv` (`11/11` `motion_dev8_*`), and `per_sequence_metrics.csv` (`88/88` `motion_dev8_*`) consistently record `NOT_RUN` (`NOT_RUN_STOPPED_AT_STAGE_B_STOP_TRAIN`).

---

## 4. Artifact Manifest (`artifacts.json`) & Read-Back CSV Parity (`PASS`)

- **`artifacts.json` (`20/20`):** Verified all `20` listed files under `reports/feasibility/s45_native_path_cut_v1_20261216/` for exact byte size and SHA-256 (`missing_artifacts: []`, `0` unlisted files).
- **`evidence/source_hashes.json` (`10/10`):** Verified all `10` `scripts/s45_*.py` files match exact byte size and SHA-256 on disk.
- **Read-Back CSV-to-JSON Parity:** Independently verified all `3,861` populated numeric cells across `aggregate_metrics.csv` (`13 x 9`) and `per_sequence_metrics.csv` (`416 x 9`) against `/media/imc/data/mot-data/runs/s45_native_path_cut_v1_20261216/stage_b/scores/*.json`: `max_abs_diff = 0.000e+00`, exact integer match on `IDSW/FP/FN/Frag`.

---

## 5. Caveats & Disclosures

1. **`independent_reproduction: NOT_RUN`:** Audit relies on persisted Stage A/B outputs, lock files, logs, TrackEval JSONs, and table recomputation (`scripts/s45_recompute_from_table.py`) rather than re-running Stage A/B training or TrackEval from raw inputs.
2. **Untracked S45 Code & `git_dirty.diff`:** Because all `10` `scripts/s45_*.py` files are untracked (`??`) relative to `HEAD` (`5a95a86fff424e5d0cd4fd3e2e83dbe1a4a3e0a7`), `evidence/git_dirty.diff` is `0` bytes; `stage_a_lock.json` captures the `6` scripts present at Stage A start (`01:23:41`), while `evidence/source_hashes.json` records all `10` scripts at export (`01:36:38`). Protocol YAML `base_commit` (`e373025a...`) and `status: DESIGN_READY_NOT_RUN` predate the handoff commit `5a95a86f...` recorded in `run_manifest.json`.
3. **Minor Reporting Schema / Completeness Divergences vs `docs/experiment_reporting.md` & Task Doc:**
   - `README.md` is an 8-line summary without the full 13-arm metrics table, per-video W/T/L breakdown, or explicit "verified vs unverified" checklist (full values are in `aggregate_metrics.csv`, `findings.json`, and `evidence/per_sequence_partition_and_actions.csv`).
   - `cases.json` is JSON (not `cases.jsonl`) and lists `train32_cut_vs_split_strata` (`18 + 13 + 0 + 1 = 32`) top-3 sequences with `first_unit_*` fields, omitting per-case adjacent track/GT correspondence lists (though unit/term tables are exported).
   - `run_manifest.json` uses `"status": "STOPPED"` (instead of `PARTIAL` / `COMPLETED`), separates `not_run_stages` into `omissions.json`, and omits nested `inputs`/`configurations`/`environment`/`attempts` blocks (stored in `evidence/{stage_a_lock,stage_b_arm_provenance,attempts}.json`); `diagnostics.json` and `checks.json` use compact summary schemas rather than per-metric `numerator/denominator` objects and per-check `PASS/FAIL` status entries.
   - `2/23` S44 CSV locks match via `git HEAD` + LF-normalized SHA-256 (`exact_disk_match: false`) due to working-tree CRLF line endings, as permitted by the protocol.
   - Global handoff indices (`reports/README.md`, `docs/progress_log.md`, `docs/a2a/LATEST.md`) remain to be updated after this audit.
