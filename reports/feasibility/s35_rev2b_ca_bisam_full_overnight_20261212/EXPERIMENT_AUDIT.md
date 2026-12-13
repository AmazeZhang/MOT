# S35-rev2b Independent Read-Only Experiment Audit (`s35_rev2b_ca_bisam_full_overnight_20261212`)

- **Audit Target:** `reports/feasibility/s35_rev2b_ca_bisam_full_overnight_20261212/`
- **Protocol:** `manifests/protocols/s35_rev2b_ca_bisam_full_overnight_20261212.yaml` (`version: 3`, `sha256: 060ceffa9249938aeaa159564489ecb614f0720c745ef0b377393ad4aa6913b7`)
- **Task Document:** `docs/a2a/S35_REV2B_CA_BISAM_FULL_OVERNIGHT_TASK.md`
- **Split Manifest:** `manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml` (`sha256: dd0b7fefd353532e04fb36206c7a1cf624cc661054b198653173f23e320926ff`)
- **Final Audit Verdict:** **PASS**

---

## 1. Scope & Non-Reproduction Disclosure

- `independent_reproduction: NOT_RUN` — This audit directly verified all on-disk report files, server artifacts, SHA-256 digests, byte counts, full-precision TrackEval JSON-to-CSV exports, calibration locks, telemetry aggregations, learning curves, guard logs, environment snapshots, and split/safety invariants read-only; no tracking, training, or TrackEval processes were re-executed.
- **Post-Audit Exporter Reconciliation Verified:** Both previously flagged report-exporter discrepancies (`cal6` duplicate `(run_id, condition, seed, scope_id, sequence)` key on `S2_ds005_st052`, and `dt0033: -5.357` vs full-precision `-5.358`) were resolved solely in `scripts/s35r2b_report.py` (`37,100` B, SHA-256 `d7d64522e7772479baad80a488fa9d878360c5117064154a729f6f0175fa52b9`) and re-exported at `2026-12-13T00:44:15+08:00` with zero GPU jobs re-run. All 10 execution/training/scoring scripts remain hash-identical to `stage_a0_lock.json`, `stage_a1_lock.json`, and `stage_b_lock.json`.

---

## 2. Detailed Verification Checklist

1. **Cryptographic & Source Integrity (`artifacts.json`, `dirty_source_record.json`, Locks) — PASS**
   - All **19** entries in `artifacts.json` (12 `git` bundle files including regenerated `README.md` `4,121` B, `aggregate_metrics.csv` `9,225` B, `checks.json` `1,655` B, `dirty_source_record.json` `1,746` B, `environment_summary.json` `769` B, `run_manifest.json` `65,858` B, plus 7 `server` artifacts `stage_a0.json`, `stage_a0_parity.json`, `stage_a1.json`, `stage_b.json`, `stage_b/dev8/official/metrics_summary.json`, `sam2.1_hiera_large.pt` `898,083,611` B, `dinov2_vitb14_reg4_pretrain.pth` `346,393,545` B) exist on disk and match exact byte counts and SHA-256 digests (`0` mismatches).
   - All **11** `scripts/s35r2b_*.py` files match exact byte counts and SHA-256 digests in `dirty_source_record.json` (`HEAD = e0fe181e8295426eb18410c00e97fc323dc11a33`).
   - `runtime_lock.json` matches protocol SHA-256 `060ceffa...` and frozen S35 v1 `m3_train32.pt` SHA-256 `c3e977bd2642055d04d7722b4ff25c946cb130c4a75a015b5d2416496079e132`.

2. **Full-Precision Numeric Parity & Key Uniqueness (`max_abs_diff < 1e-9`) — PASS**
   - `aggregate_metrics.csv`: **34** data rows (`4` Stage A1 `dancetrack0020`, `18` `cal6` across disambiguated `run_id`s `..._cal6_s0`, `..._cal6_s1`, `..._cal6_s2_swap`, `..._cal6_s2_stitch`, `6` Stage B `motion_dev8`, `6` `val25_blind` `SKIPPED`), **0 duplicate keys** on `(run_id, condition, seed, scope_id, sequence)`, **252** completed metric cells checked against `stage_a1.json`, `calibration_lock.json`, and `stage_b/dev8/official/metrics_summary.json` with **`max_abs_diff = 0.000e+00`**.
   - `per_sequence_metrics.csv`: **52** data rows (`4` Stage A1 + `48` Stage B `6 arms × 8 seqs`), **0 duplicate keys**, **468** metric cells checked with **`max_abs_diff = 0.000e+00`**.
   - `learning_curves.csv`: **48** rows (`16 epochs × 3 metrics`), **`max_abs_diff = 0.000e+00`** vs `/media/imc/data/mot-data/runs/s35_rev2b_ca_bisam_full_overnight_20261212/stage_b/m3_train32_curve.csv`.
   - `diagnostics.json` & `cases.jsonl`: exact match with `stage_a1.json`, `stage_a1/official/metrics_summary.json`, all 48 raw `stage_b/dev8/meta/<arm>/*.json` telemetry files (`13,527 / 80,955 = 0.167093` M1 quarantine rate; `11 swap + 30 stitch = 41 / 860` M2 interventions; `0` deleted surviving tracks), and `stage_b/dev8/official/metrics_summary.json`.

3. **Completeness & Stage B Stop-Gate Compliance — PASS**
   - Stage A0 (`t_pos` 297-step diff `0.0` masks/obj_ptr, 3 closed-bijection unit tests pass) and Stage A1 (`dancetrack0020`, GPU 1: `S1_M3_ONLINE = 61.195 >= 58.0`, `modal max = 53.459 >= 52.0`, `M2 actions = 4`, `deleted = 0`, VRAM `8.275 <= 18.0 GiB`, projected 6-GPU `val25` `0.731h <= 1.5h`) passed.
   - Stage B (`motion_dev8`, 8 seqs / 7,565 frames) evaluated all 6 controlled arms with `best_arm = S1_M3_ONLINE` (`60.205805` HOTA `< 66.0` gate, `passed = false`), halting cleanly per `on_fail: STOP_BEFORE_VAL25_AND_CLOSE_SAM21_YOLOX_ROUTE`.
   - All 6 `val25_blind` rows (`25,508` frames) are `SKIPPED` with empty metric cells; `stage_c.json` does **not** exist; `stage_d.json` does **not** exist; `/media/imc/data/mot-data/submissions/s35_rev2b` does **not** exist (zero files).

4. **GPU Safety, Environment Immutability, History Preservation, & Inference Invariants — PASS**
   - **GPU Safety:** Across all **155** `guards/*/result.json` files (`155/155 COMPLETED`, `exit_code = 0`) and all `run_manifest.json` attempts, only physical GPUs **`{1, 2, 3, 4, 6, 7}`** were used; physical GPUs **`0` and `5` NEVER appear** across all 680 run JSON files. `hardware_preflight.json` confirms `kernel_gpu_errors = []`.
   - **Base `mot-det` Environment:** Live `importlib.metadata` query on `/home/imc/anaconda3/envs/mot-det/bin/python` returned **310** packages matching `/media/imc/data/mot-data/runs/s34_thesis_paper_supplement_and_backup_20261212/base_mot_environment_before.json` (`exact match = True`).
   - **`S35 v1` & `S35-rev2` Untouched:** Verified all **21** `S35 v1` and **18** `S35-rev2` `artifacts.json` entries (`0` mismatches).
   - **Runtime Invariants:** Across all 680 run JSONs and all 52 inference metadata files (`4` Stage A1 + `48` Stage B `dev8`), `m2_deleted_surviving_tracks == 0`, `non_finite_events == 0`, and `gt_read == False`. Split disjointness (`cal6 ⊆ motion_train32`, `cal6 ∩ motion_dev8 = ∅`, `m3_train32 ∩ motion_dev8 = ∅`) verified.

5. **`README.md` Line-by-Line Numerical Verification — PASS**
   - All resource figures (`2.599h <= 9.0h`, `9.188 GPUh <= 45.0 GPUh`, `0.121 GiB` non-symlink `129,927,587` B `<= 25.0 GiB`), Stage A0/A1/B table cells, CLEAR High-Overlap / After-Gap counts, and prose deltas (`S0` vs S35 v1 `+6.602 HOTA / +9.232 AssA / +9.356 IDF1`; `S1 - S0 = -1.700`; `S2 - S1 = -0.948`; `dt0033 S2 - S1 = -5.358`; `S3 - S1_M3 = -1.112`; `S1_M3 - S1 = +5.463 HOTA / +9.046 DetA / +10.048 MOTA`; `S1_M3 - T2_TH040 = +2.634`; `occ_giou_loss 0.2254 -> 0.1460`) match full-precision source values cleanly.
