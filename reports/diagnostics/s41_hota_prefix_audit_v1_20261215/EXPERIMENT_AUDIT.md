# Experiment Audit: `s41_hota_prefix_audit_v1_20261215` (S41-B)

- **Audit Target**: `reports/diagnostics/s41_hota_prefix_audit_v1_20261215/` and `/media/imc/data/mot-data/runs/s41_hota_prefix_audit_v1_20261215/`
- **Protocol**: `manifests/protocols/s41_hota_prefix_audit_v1_20261215.yaml` (`version: 1`, SHA-256 `3ddeaed286b573de8b2b141473da4152795469af9561f1eda3e8f9e1660b72fa`)
- **Task Contract**: `docs/a2a/S41_HOTA_PREFIX_AUDIT_TASK.md` (Section B)
- **Research Design**: `docs/research/s41_icml_evaluation_novelty_20261215.md`
- **Split Manifest**: `manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml` (SHA-256 `dd0b7fefd353532e04fb36206c7a1cf624cc661054b198653173f23e320926ff`)
- **Audit Scope**: Independent read-only audit of CPU-only enforcement, resource & single-retry lineage, non-regression of `S21–S40` / `S41-A` and prohibited splits, `32` generated prediction `.txt` files, TrackEval resolution, `B1` unit/positive-witness controls, `B2` S40 & 684-row 19-threshold parity, `B3` negative controls, `prefix_pairs.csv` (`342` rows), `leave_one_out.csv` (`16` rows), `certificates.csv` (`18` rows), `cases.jsonl` (`6` rows), and `artifacts.json` SHA-256 integrity.

---

## AUDIT VERDICT

**AUDIT VERDICT: `PASS_WITH_CAVEATS`**

All frozen CPU-only & budget constraints, single-retry lineage (`s41b_b2_r1` preserved `FAILED` -> matcher `float32` fix -> `s41b_b1_r2`/`s41b_b2_r2`/`s41b_b3_r1`/`s41b_b4_export_r2` `COMPLETED`), historical asset non-regression (`S21–S40`, `S41-A` SHA-256 `3c837d04...`, zero prohibited split access), exact prefix/suffix generation across `32/32` prediction `.txt` files (`78,549` rows/condition), exact `B2` parity (`R0 == S40 A0`, `R3 == S40 M3`, `684/684` threshold rows with `0` TP/FN/FP diff and `0.0` ratio diff), `B1` (`6/6` fixtures + 2-frame witness) & `B3` (`4/4` negative controls = `0` changes), `prefix_pairs.csv` (`342/342` rows), `leave_one_out.csv` (`16/16` rows), `certificates.csv` (`18/18` sum & zero-violation checks), `cases.jsonl` (`6/6` raw GT/prediction checks), and `18/18` `artifacts.json` SHA-256 checksums independently pass verification.

The frozen scientific gate decision **`STOP_PREFIX_CLAIM_NO_RETUNING`** (`0 / 36,154` strict prefix switches at `alpha = 0.50` for `R0_vs_X0`, `0 / 8` sequences, `|delta_prefix_AssA| = 0.004668 < 0.10`; `R3_vs_X3` also `0 / 37,897` at `alpha = 0.50`) is fully substantiated within S41-B's scope, subject to the explicit caveats in Section 3—most notably a cosmetic `"sequence"` field bug in `certificates.csv` (per-sequence rows 2–9 and 11–18) and `cases.jsonl` where `pair_id` was written instead of `seq`, plus scope/independence disclosures.

---

## 1. Verified Invariants (`B0` / `B1` / `B2` / `B3` / `B4`)

| Check Item | Protocol / Standard Requirement | Independent Audit Observation | Status |
| --- | --- | --- | --- |
| CPU-Only Enforcement | `CUDA_VISIBLE_DEVICES=""`, `gpu_probed=False`, `0.0 GPUh`, threads `<= 8`, zero CUDA init/probes | `s41b_common.py` hard-sets `CUDA_VISIBLE_DEVICES=""`, BLAS/OMP thread caps `"4"` (`max_total_cpu_threads: 8`), and `enforce_cpu_only()`. `environment_summary.json` records `cpu_only_enforced: true`, `gpu_probed: false`; `run_manifest.json` records `gpu_device_hours: 0.0`, `peak_vram_mib: 0.0`, `physical_gpu_ids: []`. | **PASS** |
| Resource & Retry Bounds | `wall <= 240m` (`14,400s`), per-stage `peak_ram <= 16 GiB`, `extra_disk <= 3 GiB`; max `1` non-scientific retry preserving failed attempt | Active stage wall time `210.249s` (`3.50m`; full clock span `359.161s` / `5.99m` incl. repair interval `<= 240m`), max stage peak RAM `1.0529 GiB` (`B0=0.1448, B1=0.0886, B2=0.1235, B3=0.2323, B4=1.0529 <= 16.0`), disk = `16,668,782` bytes (`0.0155 GiB <= 3.0`). Single retry preserved: `s41b_b2_r1` (`FAILED`, `max_tp_fp_fn=1`, `max_ratio=0.014198` due to `float64` vs TrackEval `float32` box/similarity arithmetic) -> `s41b_b1_r2` (`COMPLETED`, patched `s41b_matcher.py`) -> `s41b_b2_r2` (`COMPLETED`) -> `s41b_b3_r1` (`COMPLETED`) -> `s41b_b4_export_r2` (`COMPLETED`, supersedes `s41b_b4_export_r1`). | **PASS** |
| Non-Regression & Scope Isolation | `S21–S40` and `S41-A` (`3c837d04...`) untouched; zero touching of `val25`, `test35`, `SportsMOT`, `MOT17` | `git diff HEAD -- scripts/ reports/ manifests/ docs/ tests/ third_party/` is empty (`git status` shows only untracked `scripts/s41b_*.py` and `reports/diagnostics/s41_hota_prefix_audit_v1_20261215/`). Verified `S41-A artifacts.json` (`12/12` files, SHA-256 `3c837d042d90ecbaa6db42eec223d5d622c8d0ae3c3ca726f9c8418c2b287b9c`), `S40 artifacts.json` (`17/17` files, SHA-256 `25a80087...`), `score_summary.json` (`4a3284a2...`), `fit_summary.json` (`71a3abb1...`), and `split` (`dd0b7fef...`) unchanged. All 3 `seqmap.txt` files (`b0_preproc_check`, `official_dev8`, `b3_preproc_eval`) contain strictly the 8 `motion_dev8` sequences. | **PASS** |
| Prediction Construction (`32` Files) | Exact prefix (`1..floor(T/2)`) equality vs `A0`/`M3`; suffix (`floor(T/2)+1..T`) cols 3–6 from `MIX` without re-rounding; `78,549` rows/arm | Independently checked all `4 x 8 = 32` `.txt` files under `/media/imc/data/mot-data/runs/s41_hota_prefix_audit_v1_20261215/predictions/`: `32/32` SHA-256 & byte sizes match `b0_summary.json`, `R0 == A0` and `R3 == M3` byte-for-byte, `X0`/`X3` prefix lines are byte-identical to `A0`/`M3`, suffix lines have exact string identity on cols `3..6` (`idx 2..5`) with `MIX` and exact string identity on `(frame, id, score, tail)` with `A0`/`M3`, `78,549` rows per condition. | **PASS** |
| TrackEval Resolution | Resolve commit, dirty status, and file hashes matching S40 | Verified `MOTIP/TrackEval` (`HEAD = ffc0e905ac196a603027eca8d18fb0dff48c8bcc`, only `__pycache__`/compiled ops untracked) and `third_party/TrackEval` (`12c8791b303e0a0b50f753af204249e622d0281a`) file sizes and SHA-256 checksums for `eval.py`, `mot_challenge_2d_box.py`, `hota.py`, `clear.py`, and `identity.py` match `b0_summary.json` & `run_manifest.json` (`10/10` exact). | **PASS** |
| Official `B2` & `684`-Row Parity | `R0 == S40 A0` and `R3 == S40 M3` (`<= 1e-5` ratio, `0` count diff); `684/684` rows in `threshold_parity.csv` (`0` count diff, `<= 1e-5` ratio diff) | `aggregate_metrics.csv` (`4` rows) and `per_sequence_metrics.csv` (`32` rows) match `b2_summary.json` with `0.0` diff, and `R0 == S40 A0`, `R3 == S40 M3` across `COMBINED_SEQ` + `16` per-sequence rows with `max_ratio_diff = 0.0` and `max_count_diff = 0` (checked against both `S40 score_summary.json` and S40 Git CSVs). `threshold_parity.csv` (`684/684` rows = `4 x 9 x 19`) has `passed = True`, `max_count_diff = 0`, `max_ratio_diff = 0.0`. | **PASS** |
| `B1` & `B3` Controls | `B1` synthetic fixtures + 2-frame strict witness flip; `B3` 4 negative controls = `0` changes | Verified `controls.json` & `b1_summary.json`: `empty_frame`, `exact_tie` (`gap=0.0`), `rectangular_2x3_3x2` (`gap=0.7`), `duplicate_id_error`, `infeasible_1x1_exclusion` (`+inf`), and `positive_witness_2frame` (`strict_diff_id=1`, weighted `GS` values `0.27642756016989145` / `0.24762946754194018` match exact fractions in `tests/test_s41_evidence.py` to `~1e-16`). Verified `B3` `identity_copy`, `prefix_only`, `frozen_global_alignment` (`max_diff_matches_all_alphas = 0`), and `clear_prefix` (`0 / 40,734` mismatched GT frames) across both pairs. | **PASS** |
| `prefix_pairs`, `LOO`, `certificates`, `cases`, `artifacts` | Exact partition sums, pooled `rate_per_1000`, `prefix_AssA`, `LOO` (`16`), `certificates` (`18`, `0` violations), `cases.jsonl`, `artifacts.json` SHA-256 | All mathematical checks pass (`342/342` `prefix_pairs.csv`, `16/16` `leave_one_out.csv`, `18/18` `certificates.csv` sums & `0` violations, `6/6` `cases.jsonl` vs raw GT/pred files, `18/18` `artifacts.json` SHA-256, `6/6` `dirty_source_record.json` SHA-256), with the cosmetic `"sequence"` field bug in `certificates.csv` & `cases.jsonl` documented in Section 3. | **PASS_WITH_CAVEATS** |

---

## 2. Independent Check Summary

### 2.1 `prefix_pairs.csv` (`342` Rows = `2 x 9 x 19`), `leave_one_out.csv` (`16` Rows), and Primary Gate
- **Partition & Pooling Invariants (`342/342` rows)**:
  - Verified `same_id + diff_id + ref_only_matched + int_only_matched + both_unmatched == gt_frames_prefix` (`40,734` pooled prefix GT object-frames), `both_accepted == same_id + diff_id`, and `diff_id == strict_diff_id + ambiguous_diff_id` on every one of the `342` rows (`0` violations).
  - Verified `COMBINED_SEQ` rows equal the exact sum of the 8 per-sequence rows across all `2 x 19 = 38` `(pair, alpha)` combinations, `rate_per_1000 == 1000 * strict_diff_id / both_accepted` (`max_err = 0.00e+00`), and TP-weighted `prefix_AssA` / `delta_prefix_AssA == intv_prefix_AssA - ref_prefix_AssA` (`max_err = 0.00e+00`).
- **Primary & Sensitivity Results (`alpha = 0.50`)**:
  - **`R0_vs_X0` (Primary)**: `strict_diff_id = 0`, `ambiguous_diff_id = 0`, `both_accepted = 36,154`, `rate_per_1000 = 0.0`, `sequences_with_strict_change = 0 / 8`, `ref_only_matched = 1`, `int_only_matched = 4`, `both_unmatched = 4,575`, `ref_prefix_AssA = 67.19560463783836`, `intv_prefix_AssA = 67.19093700677732`, `delta_prefix_AssA = -0.004667631061039401` (`|-0.004668| < 0.10`). Fails all 3 scientific gates -> **`STOP_PREFIX_CLAIM_NO_RETUNING`**.
  - **`R3_vs_X3` (Sensitivity)**: `strict_diff_id = 0`, `ambiguous_diff_id = 0`, `both_accepted = 37,897`, `rate_per_1000 = 0.0`, `sequences_with_strict_change = 0 / 8`, `ref_only_matched = 2`, `int_only_matched = 4`, `both_unmatched = 2,831`, `ref_prefix_AssA = 68.6068722903468`, `intv_prefix_AssA = 68.6007778577386`, `delta_prefix_AssA = -0.006094432608193756`.
  - **All 19 Thresholds Check**: Across all 19 thresholds (`0.05..0.95`), `R0_vs_X0` has `0` `diff_id` / `strict_diff_id` everywhere (with small entrant/exit counts at `0.05..0.75`); `R3_vs_X3` has `0` switches at `alpha >= 0.45`, and `1–2` strict switches exclusively in `dancetrack0044` at low thresholds `alpha in {0.05..0.40}` (`2` at `0.05..0.20`, `1` at `0.25..0.40`).
- **Leave-One-Out (`16/16` rows)**:
  - Recomputed all 16 rows in `leave_one_out.csv` from `prefix_pairs.csv` (`alpha = 0.50`): `strict_diff_id = 0`, `seqs_with_strict_change_of_7 = 0`, `rate_per_1000 = 0.0` across all held-out sequences; `R0_vs_X0` `|delta_prefix_AssA|` ranges in `[0.0, 0.006150]` and `R3_vs_X3` in `[0.003986, 0.006825]`.

### 2.2 `certificates.csv` (`18` Rows) & `cases.jsonl` (`6` Rows)
- **Certificate Accounting (`18/18` rows)**:
  - Across both pairs (`R0_vs_X0` and `R3_vs_X3`) and all 8 per-sequence rows + 2 `COMBINED_SEQ` rows:
    - `certified + uncertified == ref_accepted_edges`
    - `s1_total + s2_total == ref_accepted_edges`, `s1_certified + s1_uncertified == s1_total`, `s2_certified + s2_uncertified == s2_total`, `s1_certified + s2_certified == certified`
    - `switched_edges + lost_match_edges == changed_edges`, `s1_changed + s2_changed == changed_edges`
    - `violations == 0`, `s1_violations == 0`, `s2_violations == 0`
  - Confirmed `ref_accepted_edges` on every per-sequence row (`R0_vs_X0`: `5731, 7860, 2207, 3004, 4089, 6193, 2892, 4179`, sum `36,155`; `R3_vs_X3`: `5940, 8592, 2234, 3031, 4116, 6669, 2935, 4382`, sum `37,899`) equals `both_accepted + ref_only_matched` at `alpha = 0.50` in `prefix_pairs.csv` (`36,154 + 1 = 36,155` and `37,897 + 2 = 37,899`).
  - Certified totals: `R0_vs_X0` = `20,825 / 36,155` (`57.60%`; `s1: 19,855/33,240`, `s2: 970/2,915`, `changed=1` lost-match in `s2`); `R3_vs_X3` = `21,468 / 37,899` (`56.65%`; `s1: 20,240/34,131`, `s2: 1,228/3,768`, `changed=2` lost-matches, `1` in `s1` + `1` in `s2`). Zero certified edges changed or lost their match.
- **`cases.jsonl` Raw Grounding (`6/6` rows)**:
  - Non-zero strata at `alpha = 0.50` (`entrant`, `exit`, `unchanged_same_id`) for both `R0_vs_X0` and `R3_vs_X3` (zero strata `strict_switch` and `non_strict_diff_id` explicitly recorded in `diagnostics.json`).
  - All 6 cases match raw DanceTrack `gt/gt.txt` boxes (`exact`), locked prediction `.txt` boxes (`< 1e-4`), and recomputed local IoU (`< 1e-5`), with `frame <= prefix_cutoff_k`.

### 2.3 Artifact Ledger & Report Consistency
- `artifacts.json`: `18/18` registered files (`14` Git report bundle files + `4` server `b{0..3}_summary.json`) exist on disk and match exact byte sizes and SHA-256 checksums (`0` discrepancies).
- `dirty_source_record.json`: `6/6` source/protocol/split files (`scripts/s41b_{common,matcher,stages,run}.py`, protocol YAML, split YAML) match exact byte sizes and SHA-256 checksums (`0` discrepancies).
- `README.md`, `diagnostics.json`, `checks.json`, `run_manifest.json`, `b2_threshold_parity.json`, and `b3_tables.json` are mutually consistent with all CSV tables.

---

## 3. Caveats & Limitations

1. **Cosmetic `"sequence"` Field Bug in `certificates.csv` (Rows 2–9, 11–18) and `cases.jsonl`**:
   - In `scripts/s41b_stages.py` lines `593` and `597`, `stage_b3()` passes `pair_id` (`"R0_vs_X0"` / `"R3_vs_X3"`) instead of `seq` as the first positional argument to `audit_pair_sequence(seq, ...)` (`scripts/s41b_matcher.py` L250, L372) and `certify_prefix_edges(seq, ...)` (`scripts/s41b_matcher.py` L432, L537).
   - **Impact**:
     - In `certificates.csv`, rows 2–9 and 11–18 contain `"R0_vs_X0"` / `"R3_vs_X3"` in the `sequence` column instead of `dancetrack0012..dancetrack0086` (`COMBINED_SEQ` rows 10 and 19 are unaffected). Row ordering (`SEQS` order: `0012, 0020, 0024, 0033, 0037, 0044, 0053, 0086`) and `ref_accepted_edges == both_accepted + ref_only_matched` against `prefix_pairs.csv` (`alpha=0.50`) unambiguously map every row to its true sequence, and no numeric calculation or certificate check uses that string field.
     - In `cases.jsonl`, all 6 JSON lines carry `"sequence": "R0_vs_X0"` or `"R3_vs_X3"` instead of the real sequence name; however, `case_id` (`s41b_<pair>_<stratum>_<seq>_f<fr>_gt<gid>`) and `source_locators` (`predictions/<cond>/<seq>.txt`, `datasets/dancetrack/train/<seq>/gt/gt.txt`) unambiguously identify the true sequence, and all 6 cases were verified against raw GT and predictions.
   - Note: Modifying `s41b_stages.py` or regenerating `certificates.csv` / `cases.jsonl` post-hoc is **not** required for the scientific verdict; this bug is disclosed transparently here and left untouched to preserve artifact immutability (`artifacts.json` SHA-256).
2. **`motion_dev8` Scope, Repeated Inspection, and Shared Upstream Tracker IDs**:
   - `motion_dev8` (`8` sequences, `7,565` frames) overlaps `YOLOX-X train40` fine-tuning and was repeatedly inspected across `S35–S40`; `A0`, `M3`, and `MIX` share identical upstream `SAM 2.1` tracking IDs rather than independent tracker families. Results establish a bounded negative finding under this intervention/split and do not generalize beyond `motion_dev8` / fixed-ID box updates.
3. **Retry Wall-Time Accounting & Intermediate Server Artifacts**:
   - `run_manifest.json` reports `wall_seconds = 210.249` (`3.50m`), which sums active stage execution durations (`B0 + B1_r1 + B2_r1 + B4_r1 + retry[B1_r2 + B2_r2 + B3_r1 + B4_r2]`), excluding the `148.91s` inter-attempt code-repair gap between `s41b_b2_r1` failure and `s41b_b1_r2` start; the full end-to-end clock span (`359.161s` / `5.99m`) remains far under the `240m` limit.
4. **Independent Re-Execution & Handoff Index Status**:
   - Full TrackEval and `stage_b3` matching/certification subprocesses were not re-executed from scratch (`independent_reproduction: NOT_RUN` for full B2/B3 pipelines; all hashes, 32 predictions, S40/TrackEval parity tables, 342-row `prefix_pairs.csv` partitions/rates/AssA, 16-row `leave_one_out.csv`, 18-row `certificates.csv` sums, `6/6` `cases.jsonl` raw GT/prediction IoUs, and `S40`/`S41-A` non-regression were independently verified).
   - At audit time, `docs/a2a/LATEST.md`, `reports/README.md`, and `docs/progress_log.md` still reflect S41-A status and `EXPERIMENT_AUDIT.md` is not yet registered in `artifacts.json`; these handoff updates remain to be completed cleanly at final bundle closure without re-running or changing scientific settings.

---

## 4. Audit Provenance

- **Reviewer Role**: S41-B Independent Experiment Audit Reviewer (read-only; zero files created, modified, or deleted; zero GPU access or probes).
- **Files Inspected**:
  - Protocol, task, research design, and reporting policy: `manifests/protocols/s41_hota_prefix_audit_v1_20261215.yaml`, `docs/a2a/S41_HOTA_PREFIX_AUDIT_TASK.md`, `docs/research/s41_icml_evaluation_novelty_20261215.md`, `docs/experiment_reporting.md`, `tests/test_s41_evidence.py`.
  - Report bundle (`15` files): `reports/diagnostics/s41_hota_prefix_audit_v1_20261215/{README.md,aggregate_metrics.csv,per_sequence_metrics.csv,threshold_parity.csv,prefix_pairs.csv,certificates.csv,leave_one_out.csv,controls.json,cases.jsonl,diagnostics.json,checks.json,run_manifest.json,environment_summary.json,dirty_source_record.json,artifacts.json}`.
  - Scripts & server summaries/attempts: `scripts/s41b_{common,matcher,stages,run}.py`, `/media/imc/data/mot-data/runs/s41_hota_prefix_audit_v1_20261215/{b0_summary.json,b1_summary.json,b2_summary.json,b3_summary.json,b2_threshold_parity.json,b3_tables.json}`, and all 8 attempt directories under `attempts/*/{result.json,stdout.log}`.
- **Read-Only Commands Executed**:
  - `git -C /home/imc/yzy/MOT status --short`, `git diff HEAD -- scripts/ reports/ manifests/ docs/ tests/ third_party/`, `git -C /media/imc/data/mot-data/third_party/MOTIP status --short`, `git -C /home/imc/yzy/MOT/third_party/TrackEval status --short`.
  - Directory/seqmap inspection on `/media/imc/data/mot-data/runs/` and `s41_hota_prefix_audit_v1_20261215/*/seqmap.txt`.
  - Read-only Python verification (`CUDA_VISIBLE_DEVICES="" /media/imc/data/mot-data/envs/s01-motip/bin/python`) independently verifying protocol/split/`S41-A`/`S40` locks, `18/18` `artifacts.json` SHA-256/bytes, `6/6` `dirty_source_record.json` hashes, `10/10` TrackEval file hashes, `32/32` generated prediction `.txt` files (`78,549` rows/arm, exact prefix bytes, exact suffix cols 3–6), `4/4` aggregate + `32/32` per-sequence + `S40 A0/M3` parity (`0.0` diff), `684/684` `threshold_parity.csv` rows, `342/342` `prefix_pairs.csv` partitions/pooling/rates/AssA, `16/16` `leave_one_out.csv` rows, `18/18` `certificates.csv` sums & `ref_accepted_edges` correspondence, `6/6` `cases.jsonl` raw GT/pred boxes and IoUs, `S41-A` (`12/12`) & `S40` (`17/17`) non-regression, and `0.0155 GiB` disk usage.
