# S35-rev2 Independent Read-Only Experiment Audit (`s35_rev2_ca_bisam_persistent_sam21_20261212`)

- **Audit Target:** `reports/feasibility/s35_rev2_ca_bisam_persistent_sam21_20261212/`
- **Protocol:** `manifests/protocols/s35_rev2_ca_bisam_persistent_sam21_20261212.yaml` (`version: 2`, `sha256: 54692a5b1e1ea28e6bc508f953a3ab324298db6dec6976b7ea1d9a0b99730e71`)
- **Task Document:** `docs/a2a/S35_REV2_CA_BISAM_PERSISTENT_SAM21_TASK.md`
- **Split Manifest:** `manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml` (`sha256: dd0b7fefd353532e04fb36206c7a1cf624cc661054b198653173f23e320926ff`)
- **Final Audit Verdict:** **PASS**

---

## 1. Checked Invariants

1. **Cryptographic & Source Integrity (`artifacts.json`, `dirty_source_record.json`, Locks)**
   - **PASS:** All `git` report bundle files and `server` files (`stage_a0.json`, `stage_a0_parity.json`, `stage_a1.json`, `sam2.1_hiera_large.pt`, `dinov2_vitb14_reg4_pretrain.pth`) exist on disk and match their recorded byte counts and SHA-256 digests (`0` mismatches).
   - **PASS:** All 11 `scripts/s35r2_*.py` files match their exact set, byte counts, and SHA-256 digests in `dirty_source_record.json` (`HEAD = 3b072af51f938007eea15a5c2080a1b31a6d98f5`).
   - **PASS:** `runtime_lock.json`, `run_manifest.json`, and `/media/imc/data/mot-data/runs/s35_rev2_ca_bisam_persistent_sam21_20261212/protocol_snapshot.yaml` match the exact SHA-256 of the frozen protocol YAML (`54692a5b...`); `run_manifest.json` matches the exact SHA-256 of the frozen split YAML (`dd0b7fef...`).

2. **S35 v1 Immutability (Zero Overwrite)**
   - **PASS:** All 10 `scripts/s35_*.py` files and all S35 v1 `artifacts.json` entries remain completely untouched (`0` mismatches).

3. **GPU Safety Policy (Physical GPUs 0 and 5 Exclusion)**
   - **PASS:** `scripts/s35r2_common.py` and `scripts/s35r2_preflight.py` enforce `GPU_FORBIDDEN = (0, 5)`, `GPU = (1, 2, 3, 4, 6, 7)`, UUID-only `CUDA_VISIBLE_DEVICES`, and `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
   - **PASS:** All 11 guard records under `/media/imc/data/mot-data/runs/s35_rev2_ca_bisam_persistent_sam21_20261212/guards/` ran exclusively on physical GPU `1` (`UUID = GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e`), and all 10 completed runs passed `postflight.json` (`status = PASS`).

4. **Base Environment Immutability & `gt_read=False` Boundary**
   - **PASS:** `base_mot_environment.json` (`/home/imc/anaconda3/envs/mot-det/bin/python`, `310` packages) matches `/media/imc/data/mot-data/runs/s34_thesis_paper_supplement_and_backup_20261212/base_mot_environment_before.json` package-for-package.
   - **PASS:** `SeqDetections` enforces `gt_read == False`, and all 3 Stage A1 metadata JSONs record `gt_read = False`.

5. **Stage A0 Parity Unit Test & Stage A1 Stop Gate Compliance**
   - **PASS:** `stage_a0_parity.json` verifies `_batched_propagate_tracks` against official `sam.track_step` across `297` object-steps (`t=2..100` after `t=1` init) per suite (`S0_fifo`, `M1_chronological`): `max_pred_masks_abs_diff = 0.0`, `max_obj_ptr_abs_diff = 0.0`, `max_logit_abs_diff <= 9.09e-7`.
   - **PASS:** Stage A1 (`dancetrack0020`, `583` frames, GPU 1) met VRAM (`8.267 <= 18.0 GiB`), projected 6-GPU `val25` time (`0.683 <= 1.5h/arm`), `non_finite_events = 0`, and non-zero M2 interventions (`1 swap + 2 stitch = 3` across `89` evaluated islands), while `max(S0, S1) = 53.459 HOTA` failed the frozen `>= 56.0` gate.
   - **PASS:** Per protocol `on_fail: STOP_AND_REPORT_DIAGNOSTIC`, execution halted cleanly before Stage B/C/D; `stage_b`, `stage_c`, `stage_d`, and `/media/imc/data/mot-data/submissions/s35_rev2` do not exist.

6. **CSV <-> JSON Numeric Parity & Resource Limits**
   - **PASS:** `aggregate_metrics.csv` (15 rows: 3 `COMPLETED`, 12 `SKIPPED`) and `per_sequence_metrics.csv` (3 `COMPLETED` rows) match `stage_a1.json` with `max_abs_diff = 0.000e+00`. CLEAR overlap counts (`194 / 357 / 317` IDSW; `142 / 280 / 248` high-overlap; `169 / 239 / 215` after-gap) match `metrics_summary.json` exactly.
   - **PASS:** Resource usage: wall clock `3,079.31s = 0.855h <= 10.0h`, total GPU time `2,839.108s = 0.789 GPUh <= 48.0 GPUh`, extra non-symlink disk `0.005 GiB <= 25.0 GiB`.

---

## 2. Caveats, Preserved Repairs, & Post-Audit Text Reconciliation

1. **Post-Audit Prose & Label Reconciliation:** Reviewers flagged a hardcoded `72` vs exact `76` `persistent_sam2_recoveries` count in `README.md`, `0.682h` vs `0.683h` rounding, `"Stage B dt0020"` vs `"Stage A1 dt0020"` in `cases.jsonl` line 1 `arm_a`, and phrasing claiming all 4 fixes rather than Fixes 1–3 (`S1_M3_ONLINE` & `cal6` sit in skipped Stage B). All were reconciled in `scripts/s35r2_report.py` and `s35r2_report.py` + `artifacts.json` were re-exported cleanly right after review.
2. **Stage A1 Scope & Uncalibrated Defaults:** `dancetrack0020` is a `train40` sequence evaluated at Stage-A1 uncalibrated defaults (`tau_det=0.50, tau_reid=0.68`). Two protocol-allowed engineering repairs were exercised (`a1_s2_ca_bi_island_r3` `KeyError: 3` preserved in `guards/` and `run_manifest.json`, resolved in `r4`). `learning_curves.csv` is header-only and `cpu_core_hours` is `null`. `independent_reproduction: NOT_RUN`.
