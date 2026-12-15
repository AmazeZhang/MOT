# Experiment Audit: `s40_m3_output_controls_v1_20261215` (S40)

- **Audit Target**: `reports/diagnostics/s40_m3_output_controls_v1_20261215/` and `/media/imc/data/mot-data/runs/s40_m3_output_controls_v1_20261215/`
- **Protocol**: `manifests/protocols/s40_m3_output_controls_v1_20261215.yaml` (`version: 1`, SHA-256 `faa95ac73c24826390af274e64f2515c92df7f02fe42f0f2fa936664553bdb7a`)
- **Task Contract**: `docs/a2a/S40_M3_OUTPUT_CONTROLS_TASK.md`
- **Split Manifest**: `manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml` (SHA-256 `dd0b7fefd353532e04fb36206c7a1cf624cc661054b198653173f23e320926ff`)
- **Audit Scope**: Independent read-only verification of CPU-only enforcement, resource bounds, single-retry lineage, `S21–S39` & `s36_amodal.py` / `m3_train32.pt` immutability, anchor parity, fixed `S0` `(frame, tid, score)` row-order identity, analytic & `NO_CONTEXT` parameter/input checks, per-GT-frame CLEAR reconciliation identity, CSV/JSON/case consistency, and `artifacts.json` SHA-256 integrity.

---

## AUDIT VERDICT

**AUDIT VERDICT: `PASS_WITH_CAVEATS`**

All frozen scientific gates, CPU-only & budget constraints, historical asset immutability, exact `M3` anchor parity, fixed `S0` row-order identity (`78,549` rows × 7 arms), analytic fits, `NO_CONTEXT` active gradient parameter count (`11,812 / 12,292`) and 7 constant input columns, per-GT-frame CLEAR event reconciliation identities (`81,099` GT frames), `0.0` CSV-to-source parity, and `15/15` `artifacts.json` SHA-256 checksums independently pass verification. The frozen decision **`STOP_MECHANISM_ROUTE_NO_RETUNING`** is fully supported within S40's bounded scope, subject to the explicit caveats documented in Section 3 (including `dev8`/`train40` overlap, single seed `73`, `--export-only` `ru_maxrss` measurement scope, retrospective `s40_export_r1` metadata, and pending handoff-index updates).

---

## 1. Verified Invariants (`LOCK` / `FIT` / `SCORE` / `EXPORT`)

| Check Item | Protocol / Standard Requirement | Independent Audit Observation | Status |
| --- | --- | --- | --- |
| CPU-Only Enforcement | `CUDA_VISIBLE_DEVICES=""`, `0 GPUh`, `max_cpu_threads_total <= 8`, zero CUDA init/probing | `s40_common.py` hard-sets `CUDA_VISIBLE_DEVICES=""`, thread caps `4` (`MAX_CPU_THREADS = 8`), `enforce_cpu_only()` verified; `environment_summary.json` & `run_manifest.json` record `gpu_device_hours = 0.0`, `physical_gpu_ids = []` | **PASS** |
| Resource & Retry Bounds | `wall <= 240m`, `new_disk <= 5 GiB`, max 1 retry preserving failed attempt & prior stages | `LOCK (56.32s) + FIT (105.066s) + SCORE (157.656s) + EXPORT_r1 (0.1s FAILED, uv env lacks pip) + EXPORT_r2 (0.277s COMPLETED)` = `319.402s` (`5.32m`; end-to-end clock span `399.28s` / `6.65m` `<= 240m`); disk = `28,110,243` bytes (`0.026180 GiB <= 5.0`); `s40_export_r2` supersedes `s40_export_r1` while preserving `LOCK/FIT/SCORE` outputs | **PASS_WITH_CAVEATS** |
| Historical Asset Immutability | `S21–S39`, `s36_amodal.py`, `m3_train32.pt` untouched; zero prohibited splits (`val25`, `test35`, `SportsMOT`, `MOT17`) | `git diff HEAD -- scripts/ reports/ manifests/ docs/` is empty (only untracked `scripts/s40_*.py` and `reports/diagnostics/s40_m3_output_controls_v1_20261215/`); `m3_train32.pt` unchanged (`mtime 2026-12-13 11:28:59`, `53,538` bytes, SHA-256 `a6aa813b...0623`); `official_dev8/seqmap.txt` contains only the 8 `motion_dev8` sequences | **PASS** |
| Anchor Parity (`M3` vs `S36-rev2`) | 5 ratio metrics within `<= 1e-5` of `A2_S0_M3_ONLINE`; `IDSW/FP/FN/Frag` exact (`HOTA = 61.92665100097656`, `IDSW = 814`) | Recomputed against `dev8_internal_metrics.csv`: `max_ratio_abs_diff = 0.0`, `count_diffs = {'IDSW': 0, 'FP': 0, 'FN': 0, 'Frag': 0}` | **PASS** |
| Fixed `S0` Prediction Key & Order Parity | Identical `(frame, tid, score)` order & row counts across all 7 arms; zero duplicate `(frame, tid)` keys | Independently verified across all `7 × 8 = 56` prediction `.txt` files on disk (`78,549` rows per arm, 0 duplicate keys, 0 key/order/score mismatches, 0 SHA-256 mismatches vs `fit_summary.json`) | **PASS** |
| Coverage & Gate Evaluation | `7/7` aggregate rows, `56/56` per-sequence rows, frozen unrounded gate against strongest `C in {A0,A1,SCALE,MIX,LIN22}` | `7/7` agg & `56/56` per-seq unique keys; strongest `C = MIX` (`63.122654` vs `M3` `61.926651`); all 5 gates fail (`ΔHOTA = -1.196003`, `ΔAssA = -0.254658`, `ΔIDF1 = -0.281870`, `wins = 0/8`, `M3 - NO_CONTEXT = -0.060833`) -> `STOP_MECHANISM_ROUTE_NO_RETUNING` | **PASS** |

---

## 2. Independent Check Summary

### 2.1 Analytic Fits, `NO_CONTEXT` Capacity & Training Curves
- **Train32 Pairing & Analytic Controls (`fit_summary.json` independently recomputed)**:
  - Verified `N = 259,811` matched `train32` pairs (`16,385` non-clean, `258,786` `has_det`) via `build_train32_aligned_pairs`.
  - **`SCALE`**: recomputed `raw_median_w_ratio = 1.027956989247312`, `raw_median_h_ratio = 1.0023854362837414` (clamped unchanged in `[1, 2]`), difference `< 1e-12` vs `fit_summary.json`.
  - **`MIX`**: recomputed `numerator = 111.0854109048151`, `denominator = 122.38755877845053`, `raw_alpha = 0.9076528040395438` (clamped unchanged in `[0, 1]`), difference `< 1e-12` vs `fit_summary.json`.
- **`NO_CONTEXT` Constant Columns & Active Gradient Parameters**:
  - Verified on both `train32` (`259,811` rows) and `dev8` (`78,549` rows) that exactly **7** input columns have zero variance when `roll_wh=(0,0)` and `nbr_box=None`:
    - 2 constant-`1.0` columns (`15: mw_over_rw = 1.0`, `16: mh_over_rh = 1.0`) — still yield non-zero weight gradients (`2 × 96 = 192` weights act as bias-like terms).
    - 5 constant-`0.0` neighbor columns (`17: has_nbr`, `18: nbr_dx_rw`, `19: nbr_dy_rh`, `20: nbr_w_rw`, `21: nbr_h_rh`) — yield exact zero gradient on the first linear layer (`5 × 96 = 480` weights).
  - Verified `12,292 - 480 = 11,812` active gradient parameters on `no_context_train32.pt` via a forward/backward pass on a real `NO_CONTEXT` batch (`nz = 11,812`), and verified `lin22_train32.pt` (`92` params, `epochs=16`, `optimizer_steps=8,128`, `samples_exposed=4,156,976`).
- **Prediction Spot-Check & Learning Curves**:
  - Spot-checked `SCALE`, `MIX`, and `NO_CONTEXT` prediction `.txt` outputs on `dev8` (`dancetrack0012`, `dancetrack0020`) against saved formulas/checkpoint: box differences `< 0.015 px` (purely `:.2f` MOT text rounding).
  - `learning_curves.csv` (`192` rows = `3` checkpoints × `16` epochs × `4` metrics) matches source CSVs (`lin22_train32_curve.csv`, `no_context_train32_curve.csv`, and S36 `m3_train32_curve.csv`) with `0` discrepancies (`< 1e-12`).

### 2.2 Per-GT-Frame CLEAR Event Reconciliation & Case Grounding
- **CLEAR Partition & Identity (`score_summary.json`, `diagnostics.json`, `README.md`)**:
  - Verified `total_gt_frames == both_matched + baseline_only_matched + m3_only_matched + both_unmatched == 81,099` across all 8 individual sequences (`13,032 + 20,174 + 4,512 + 6,237 + 8,305 + 13,389 + 5,954 + 9,496`) and combined totals.
  - Verified `new_idsw - removed_idsw == official_idsw_delta` across **all 8 sequences** and combined totals on both pairs:
    - **`M3 vs A0`**: `390 - 206 = +184` (`814 - 630 = +184`), `both_matched = 71,114`, `baseline_only = 422`, `m3_only = 4,232`, `both_unmatched = 5,331`, `shared_idsw = 424`.
    - **`M3 vs C (MIX)`**: `120 - 231 = -111` (`814 - 925 = -111`), `both_matched = 75,070`, `baseline_only = 1,042`, `m3_only = 276`, `both_unmatched = 4,711`, `shared_idsw = 694`.
  - Verified `diagnostics.json` `per_sequence_statistics` metric deltas match `per_sequence_metrics.csv` (`max_delta_err = 0.0`).
  - Verified `reconciliation_id_maps.json` contains `internal_to_original_gt_id` and `internal_to_original_tracker_id` maps for `A0`, `MIX`, and `M3` across all 8 sequences.
- **`cases.jsonl` Raw Evidence Grounding**:
  - Verified all `6/6` cases (`M3_vs_A0` and `M3_vs_C` × `{new_idsw, removed_idsw, same_correct_continuation}`) against raw DanceTrack `gt/gt.txt` (`atol <= 1e-4`) and locked prediction `.txt` files (`atol <= 0.02`, matching `:.2f` formatting).

### 2.3 CSV / JSON Consistency & Artifact Ledger
- `aggregate_metrics.csv` (`7` rows) and `per_sequence_metrics.csv` (`56` rows) match `score_summary.json` with `max_abs_diff = 0.0`.
- `dirty_source_record.json` matches `scripts/s40_{common,controls,run,score}.py` (`4/4` byte counts and SHA-256).
- `artifacts.json` (`15/15` entries: `10` report bundle files + `5` server artifacts) all exist on disk and match recorded byte counts and SHA-256 checksums (`0` errors). All report bundle files other than `artifacts.json` itself are registered.

---

## 3. Identified Caveats & Limitations

1. **`motion_dev8` Reuse & Detector Training Overlap (Scope Boundary)**:
   - `motion_dev8` (`8` sequences, `7,565` frames) is a subset of DanceTrack `train40` used during `YOLOX-X` fine-tuning and has been repeatedly inspected across `S35–S39` (`4` sequences are pre-selected G2 difficult anchors). Accordingly, S40 yields no fresh holdout or statistical significance claim.
2. **Single Seed (`73`) & Joint Context Ablation**:
   - Only seed `73` was evaluated (descriptive round-1 screen; no multi-seed variance or significance interval).
   - `NO_CONTEXT` simultaneously zeroes `roll_wh=(0,0)` and `nbr_box=None`, so it does not isolate the individual contributions of temporal rolling size vs. neighbor box context.
   - All 7 arms share frozen `S0` `(frame, tid, score)` outputs (`xyxy_only`); results isolate output-box refinement under fixed linking and do not test closed-loop re-association feedback.
3. **`--export-only` `peak_ram_gib_children_maxrss` Measurement Scope**:
   - `run_manifest.json` records `peak_ram_gib_children_maxrss = 0.021 GiB` with `peak_ram_note = "export_process_children_only (separate --export-only invocation)"`. Because `s40_export_r2` ran via `--export-only`, `resource.getrusage(RUSAGE_CHILDREN)` did not capture peak RAM of the earlier `LOCK`, `FIT`, or `SCORE` subprocesses (the `24 GiB` RAM cap for those stages is not directly attested by a saved per-stage maxrss metric).
4. **Retry Accounting & Minor Reporting Polish**:
   - `s40_export_r1` failed (`python -m pip list` in `uv`-provisioned `sam2` env) and was succeeded by `s40_export_r2` (`--export-only`). `s40_export_r1/result.json` was materialized retrospectively during `--export-only` (`started_at == ended_at`, `elapsed_seconds = 0.1`), and `wall_seconds = 319.402` sums attempt durations rather than including the `~79.7s` inter-attempt repair interval (actual wall span `399.28s` / `6.65m`, well within `240m`). `README.md` states `0 失败` (meaning 0 failed arm/sequence evaluations) without mentioning the `s40_export_r1 -> s40_export_r2` export retry documented in `run_manifest.json`.
   - `learning_curves.csv` leaves `elapsed_seconds` blank (`""`) for `M3_historical` rows (absent in S36 `m3_train32_curve.csv`) while `missing_reason` is empty (`""`).
5. **Independent Re-Execution & Handoff Index Status**:
   - Full `FIT` training (`16` epochs × 2 arms) and full `TrackEval` subprocess scoring were not re-executed from scratch (`independent_reproduction: NOT_RUN` for full training/TrackEval; analytic fits, `NO_CONTEXT` gradient mask/constant columns, prediction spot-checks, CLEAR identities, CSV/JSON parity, and SHA-256 integrity were independently recomputed).
   - At audit time, `docs/a2a/LATEST.md`, `reports/README.md`, and `docs/progress_log.md` still reflect pre-run status, and `EXPERIMENT_AUDIT.md` is not yet registered in `artifacts.json`; these must be updated after writing `EXPERIMENT_AUDIT.md` to complete the handoff contract.

---

## 4. Audit Provenance

- **Reviewer Role**: S40 Independent Experiment Audit Reviewer (read-only; zero files created, modified, or deleted).
- **Commands & Checks Executed**:
  - Read-only inspection of protocol, task contract, split manifest, S36 anchor CSV & source (`s36_amodal.py`, `s36_engine.py`), S40 source scripts (`s40_common.py`, `s40_controls.py`, `s40_score.py`, `s40_run.py`), disk stage summaries (`lock_summary.json`, `fit_summary.json`, `score_summary.json`), attempt records (`s40_{lock,fit,score}_r1`, `s40_export_{r1,r2}`), and all 11 report bundle files.
  - Read-only `git status`, `git log -n 3`, `git diff HEAD -- scripts/ reports/ manifests/ docs/`, and `ls -la --time-style=full-iso` on `m3_train32.*`.
  - Read-only Python verification (`CUDA_VISIBLE_DEVICES="" /media/imc/data/mot-data/envs/sam2/bin/python`) verifying `15/15` `artifacts.json` SHA-256/bytes, `4/4` `dirty_source_record.json` hashes, protocol/split/checkpoint/anchor hashes, `0.026180 GiB` run disk usage, `0.0` anchor parity, `0.0` CSV-to-`score_summary.json` parity, `78,549 × 7` fixed-`S0` prediction key/score/order/SHA-256 parity, `192/192` learning curve parity, `92` / `11,812` (`12,292` nominal) parameter & gradient checks, analytic `SCALE` & `MIX` recomputation (`< 1e-12`), `81,099`-frame CLEAR event reconciliation across all 8 sequences + combined, and `6/6` `cases.jsonl` raw GT/prediction checks.
