# S44 Independent Read-Only Experiment Audit (`s44_exchange_credit_v1_20261215`)

- **Audit Verdict:** `PASS_WITH_CAVEATS`
- **Audit Mode:** Strict read-only inspection and independent hash/CSV/JSON/gate recomputation against [`docs/a2a/S44_EXCHANGE_CREDIT_TASK.md`](../../../docs/a2a/S44_EXCHANGE_CREDIT_TASK.md), [`manifests/protocols/s44_exchange_credit_v1_20261215.yaml`](../../../manifests/protocols/s44_exchange_credit_v1_20261215.yaml), and [`docs/experiment_reporting.md`](../../../docs/experiment_reporting.md).
- **Independent Reproduction:** `independent_reproduction: NOT_RUN` (verified persisted artifacts, source scripts, logs, TrackEval JSONs, and lock checksums without re-executing Stage A/B/C pipelines).

---

## 1. Stage A Provenance, F Parity, Unit Tests & 96f Smoke (`PASS`)

- **23/23 Repository Locks (`evidence/stage_a_lock.json`):** Independently verified all 23 locked files against `manifests/protocols/s44_exchange_credit_v1_20261215.yaml` via `git show HEAD:<path>` and LF-normalized SHA-256 (`23/23` exact match). `21/23` match working-tree bytes directly; `2/23` (`reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/{aggregate_metrics,per_sequence_metrics}.csv`) differ on disk only due to CRLF working-copy line endings while matching `git HEAD` and LF-normalized SHA-256 (`6f46c191...` and `a1d062b7...`), properly disclosed in `run_manifest.json` (`protocol.deviations`).
- **External / Data Locks:** Verified `protocol_sha256`, `task_sha256`, `fixture_sha256`, `split_sha256`, SAM 2.1 Large weights (`898,083,611` B, `2647878d...`), `s40` `fit_summary.json` (`71a3abb1...`, `clamped_alpha = 0.9076528040395438`), `train32_gt.npz` (`d0b92a12...`), TrackEval parent commit `ffc0e905ac196a603027eca8d18fb0dff48c8bcc`, and 40-sequence S26 (`gt_read=false`) / S36 / `img1` locks.
- **40/40 F Replay Parity (`evidence/f_lock.json`):** Independently verified SHA-256 of all 40 replayed `F` prediction files on `/media/imc/data/mot-data/runs/s44_exchange_credit_v1_20261215/predictions/F/`:
  - `motion_train32` (`32/32` sequences, `264,279` rows): exact SHA-256 match against `s43_stage_a_evidence_addendum_v1/source_hashes_post_hoc.json` (`BASE`).
  - `motion_dev8` (`8/8` sequences, `78,531` rows): exact SHA-256 match against `s42_stage_b_resume_004_v1_1_20261215/evidence/stage_r2_prediction_lock.json` (`MK3`).
- **Unit Tests (`evidence/stage_a_summary.json`):** `8` toy fixtures (`53` Q values, `max_abs_err = 4.441e-16 <= 1e-10`), `100` `Random(73)` exhaustive permutation tests (`max_abs_err = 2.220e-16 <= 1e-11`), `fit_and_count` (`W` reproducibility, 4-fold isolation, `OFF` and `COUNT` tie-breaks), and `extra_edge_cases` (`m>8` reproducibility, empty frames, port separation, out-of-order `R` canonicalization) all recorded `passed: true`.
- **Isolated 96f Reverse Smoke (`dancetrack0001`, frames `703..608` -> `t=1..96`):** Independently verified all 96 entries of `stage_a/smoke_96f/smoke_trace.json` byte-for-byte against `S26` `index.npz`/`boxes.bin` and `img1/*.jpg`, confirmed `smoke_96f/cache/dancetrack0001.npz` has `frames` in `[1, 96]` and `reverse_range=[608, 703]`, `672` rows, `9.98 FPS`, `2.79 GiB` VRAM, `gt_read=false`, and `budget_projection_ok: true`.

---

## 2. Stage B Blind Lock & Targeted GPU Preflight (`PASS`)

- **GPU Safety & Targeted Preflight (`evidence/gpu_preflight_stage_{a,b}.json`):** Both preflights probed ONLY allowed physical UUIDs `{1, 2, 3, 4, 6, 7}` in order (`forbidden_never_probed = [0, 5]`), confirming physical GPUs `0` and `5` were never touched or probed. Both `stage_a_smoke_96f` and `stage_b_reverse_train32` ran on physical GPU `1` (`0000:35:00.0`, `GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e`) with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and single-UUID `CUDA_VISIBLE_DEVICES`.
- **Stage B Execution & Blind Graph/Feature Lock (`evidence/stage_b_summary.json`, `evidence/per_sequence_graph_summary.csv`):**
  - `32/32` `train32` sequences reversed (`1.0734 GPUh <= 2.50`, `4009.3s <= 9900s`, `0.1428 GiB <= 5.0`), yielding `1,350` switches (`386` true-gap `dt>=2` B candidates) and `max_weak_m = 251 >= 3`, with nonempty training switches in all 4 folds (`1113 / 890 / 1043 / 1004` switches across `24 / 23 / 23 / 23` nonempty videos).
  - Verified `/media/imc/data/mot-data/runs/s44_exchange_credit_v1_20261215/stage_b/train32_blind_bundle.pkl` (`sha256 = 0144724d...` exact match) contains only `['features_by_seq', 'graphs_by_seq', 'smooth_by_seq']` (`32` seqs, `74`-dim `float64` finite), `gt_read = false`, and has mtime strictly preceding Stage C outputs (`1797352334.7 < 1797353117.7`).

---

## 3. Stage C CPU-Only Calibration, Parity, Gate C & Stage D Skip (`PASS`)

- **CPU-Only Execution:** `scripts/s44_stage_c.py` enforces `CUDA_VISIBLE_DEVICES=""` and single-threaded BLAS (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`), `stage_c` recorded `gpu_hours = 0.0`, and `attempts.json` contains 21 CPU-only `s42_score_helper.py` scoring runs (`stage_c_score_*`).
- **Metric Table Coverage & Missingness (`aggregate_metrics.csv`, `per_sequence_metrics.csv`):**
  - `aggregate_metrics.csv`: exactly `32` rows (`20` `motion_train32_cal` + `1` `motion_train32_witness` + `11` `motion_dev8` with `missing_reason = NOT_RUN_STOPPED_AT_STAGE_C_STOP_CAL` and blank metric cells).
  - `per_sequence_metrics.csv`: exactly `760` rows (`640` `motion_train32_cal` + `32` `motion_train32_witness` + `88` `motion_dev8` with `missing_reason = NOT_RUN_STOPPED_AT_STAGE_C_STOP_CAL` and blank metric cells).
- **Exact S43 `BASE` Parity:** Independently compared `stage_c/scores/F.json` against `/media/imc/data/mot-data/runs/s43_shared_view_cycles_v1_20261215/stage_a/train32_base_scores.json` (`COMBINED_SEQ` + all `32` sequences): `max_abs_diff = 0.000e+00`, exact integer match on `IDSW/FP/FN/Frag` (`HOTA = 81.272388`, `DetA = 90.401530`, `AssA = 73.091614`, `IDF1 = 83.240683`, `IDSW = 1027`).
- **Closed-Form Fits & Weak Components (`evidence/stage_c_fits_and_weak_diag.json`, `evidence/train32_switches_compressed.csv.gz`):** `20` fold fits (`4 folds x 5 heads`, `587` coefficients, `0` gradient steps, shared `W` sha256 `e6fb16eb...`, `1,350` total OOF samples) and `61` weak components (`max_m = 251`, `efficiency_abs_err <= 9.095e-13`, `max_perm_sum_err <= 2.274e-13`); `train32_switches_compressed.csv.gz` contains `1,350` rows matching `cases.json` `train32_label_strata` sum (`129 + 80 + 283 + 858 = 1,350`).
- **Gate C 4-Part Conjunctive Check -> `STOP_CAL`:** Independently verified calibration selection and Gate C on `aggregate_metrics.csv`:
  - All 5 heads selected `OFF` (`F` = `81.272388` HOTA; `PHI` at `-0.10 / 0 / +0.10` = `79.892999 / 80.201316 / 80.933428`).
  - Gate C checks: (1) `PHI != OFF` (`False`, `PHI_OFF`); (2) `PHI OOF HOTA >= F + 0.20` (`False`, `+0.000000`); (3) `PHI OOF AssA > F` (`False`, `+0.000000`); (4) `PHI != END` on `>= 2` videos (`False`, `0/32` videos) -> **`STOP_CAL`**, `final_fits = []`, `final_models_train32.pkl` not created.
- **Stage D `NOT_RUN` & Zero `dev8` GT Reads:** Confirmed `/media/imc/data/mot-data/runs/s44_exchange_credit_v1_20261215/stage_d` does not exist, zero `*dev8*gt*` files exist under the run directory, `attempts.json` has zero Stage D / `dev8` GT commands, and `run_manifest.json` records `dev8_gt: NEVER_ACCESSED`.
- **Budgets (`run_manifest.json`):** Total wall `4803.4s` (`1.334h <= 10.50h`), total GPU `1.0776 GPUh <= 3.70 GPUh`, run disk `0.422 GiB <= 16 GiB`, peak RSS `1171.3 MiB <= 32 GiB`.

---

## 4. Manifest Integrity (`artifacts.json`) & Read-Back CSV Parity (`PASS`)

- **`artifacts.json`:** `23/23` files inside `reports/feasibility/s44_exchange_credit_v1_20261215/` verified for exact byte size and SHA-256 (`0` missing, `0` unlisted).
- **`evidence/source_hashes.json` & `evidence/attempts.json`:** `11/11` `scripts/s44_*.py` files match exact byte size and SHA-256; `23/23` attempt log files under `RUN/attempts/` exist with exact SHA-256 match.
- **Read-Back CSV-to-JSON Parity:** Independently verified all `6,237` populated metric cells across `aggregate_metrics.csv` and `per_sequence_metrics.csv` directly against `/media/imc/data/mot-data/runs/s44_exchange_credit_v1_20261215/stage_c/scores/*.json` (`max_abs_diff = 0.000e+00`, exact integer match).

---

## 5. Caveats & Disclosures

1. **`independent_reproduction: NOT_RUN`:** Verification relies on persisted outputs, logs, and hashes rather than re-running Stage A/B/C code.
2. **Minor Schema / Naming Divergences vs `docs/experiment_reporting.md`:**
   - Case table exported as `cases.json` (containing `train32_label_strata` top-3 by SHA-256 and `train32_sequence_idsw_summary`) rather than `cases.jsonl`, and per-switch `affected_f_ids` / `affected_gt_ids` were only implemented in `s44_stage_d.py` (`dev8` `NOT_RUN`).
   - `diagnostics.json` stores compact stage summaries (`smoke_96f`, `stage_b_summary`, `stage_c_summary`, `stage_d_summary: null`) rather than flat `name/definition/value/unit/numerator/denominator/scope/gt_role/source` objects; detailed per-sequence and weak-component breakdowns reside in `evidence/per_sequence_graph_summary.csv`, `evidence/stage_c_fits_and_weak_diag.json`, and `evidence/train32_switches_compressed.csv.gz`.
   - Metric CSVs use `scope` and `frames` column names and omit a `seed` column (single fixed `seed=73` in protocol/manifest); `run_manifest.json` separates omissions into `omissions.json`, records `protocol.frozen_at` as `"2026-12-15"` (date-only), and records actual `code.commit: 8926fc1a...` (one commit ahead of protocol YAML `base_commit: 89bc0129...`, where S44 protocol/task docs were committed).
3. **Working-Tree CRLF Normalization:** `2/23` S42 CSV locks differ on disk by CRLF normalization (`exact_disk_match: false`, `git_and_lf_match: true`), disclosed in `run_manifest.json`.
4. **Index Handoff Pending:** `reports/README.md`, `docs/progress_log.md`, and `docs/a2a/LATEST.md` have not yet been updated with the completed S44 `STOP_CAL` handoff (expected after audit review).
