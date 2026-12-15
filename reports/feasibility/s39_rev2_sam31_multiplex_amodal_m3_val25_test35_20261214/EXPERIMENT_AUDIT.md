# Experiment Audit: `s39_rev2_sam31_multiplex_val25_and_test35_20261214` (S39-rev2)

- **Audit Target**: `reports/feasibility/s39_rev2_sam31_multiplex_amodal_m3_val25_test35_20261214/` and `/media/imc/data/mot-data/runs/s39_rev2_sam31_multiplex_val25_and_test35_20261214/`
- **Protocol**: `manifests/protocols/s39_rev2_sam31_multiplex_val25_and_test35_20261214.yaml` (`version: 2`, SHA-256 `6003a692657afa30340f44f7363982c78b3972582b2f3e6daa43920d6f2c56e8`)
- **Task Contract**: `docs/a2a/S39_REV2_SAM31_MULTIPLEX_VAL25_AND_TEST35_TASK.md`
- **Audit Scope**: Independent read-only verification of protocol compliance, stopping gate enforcement, GPU/environment/asset immutability, Stage A1 completeness, numeric CSV-to-source parity, and engineering repair provenance.

---

## 1. Protocol Compliance & Stopping Gate Verification

| Check Item | Requirement / Source | Observed On Disk | Status |
| --- | --- | --- | --- |
| Stage A0 Preflight | Asset, env, GPU, and threshold-propagation lock | `stage_a0.json`: `"status": "PASS"`, `"passed": true` | **PASS** |
| Stage A1 Dense VRAM Gate | `dense_crowd_peak_vram_gib <= 22.0` | `12.285 GiB` (`dancetrack0020`, `bs=2`); max `dev8` VRAM `14.101 GiB` (`dancetrack0044`, `th_060`) | **PASS** |
| Stage A1 OOM Gate (Locked Run) | `dense_crowd_oom_count == 0` (or fallback `bs=1`) | `dense_vram_stress.json`: `locked_safe_batch_size = 2`, `dense_crowd_oom_or_fail_attempts = 0` (see Disclosures §5) | **PASS_WITH_DISCLOSURES** |
| Stage A1 Runtime Projection Gate | `projected_6gpu_train40_val25_hours <= 4.0` | `1.3572493330879714 h` | **PASS** |
| Stage A1 `motion_dev8` Quality Gate | `winning_motion_dev8_M31_A0_HOTA >= 57.827` (`S36_A0_dev8 56.827 + 1.00`) | `winning_prob_thresh = 0.70`, `HOTA = 31.99251890182495` (`-24.834` vs `S36_A0_dev8`, `-25.834` vs gate) | **GATE_FAIL (Expected Stop Trigger)** |
| `on_fail` Action Enforcement | `STOP_AFTER_A1_AND_EXPORT_DIAGNOSTIC_REPORT` | `run_manifest.json`: `"status": "STOPPED_AT_STAGE_A1_DIAGNOSTIC"`; Stages B/C/D skipped; `stage_b/`, `stage_c/`, `stage_d/`, `/media/imc/data/mot-data/submissions/s39_rev2/` absent | **PASS** |
| Resource Caps | `<= 9.5h` wall, `<= 45.0 GPUh`, `<= 25.0 GiB` disk | `9995.31s` (`2.776h`) wall, `5.490 GPUh`, `0.215 GiB` extra disk | **PASS** |
| No Auto-Upload / Auto-Commit | `auto_upload_codabench: false`, no git commit/push | `test35_packaging_manifest.json`: `"status": "SKIPPED_STAGE_A1_GATE_FAIL"`, `"auto_upload_executed": false`; working tree uncommitted | **PASS** |

- `stage_a1.json` confirms `"status": "GATE_FAIL"` and `"passed": false`.
- `metrics.json`, `diagnostics.json`, `val25_per_seed.csv` (7 `SKIPPED` placeholder rows), `val25_aggregate_3seed.csv` (header only), `val25_per_seq.csv` (header only), `learning_curves.csv` (header only), `case_samples.csv` (header only), `st_idc_calibration_lock.json` (`{"status": "SKIPPED"}`), and `test35_packaging_manifest.json` consistently reflect clean termination after Stage A1 without entering Stage B, C, or D.

---

## 2. Safety, GPU Exclusion & Environment / Asset Immutability

### 2.1 GPU Safety (`gpu_guard_summary.json`, `hardware_preflight.json`, `run_manifest.json`)
- **Physical GPUs Allowed**: `[1, 2, 3, 4, 6, 7]` (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, UUID-pinned).
- **Physical GPUs Forbidden**: `[0, 5]`.
- **Verified Usage**: `gpu_guard_summary.json` records `total_guard_runs = 35`, `physical_gpu_ids_used = [1, 2, 3, 4, 6, 7]`, and `gpu_0_or_5_touched = false`.
- **Hardware State**: `hardware_preflight.json` (`boot_id: 660f2f27-7b01-4e92-b2e5-7cf5a0f717fe`) confirms all 6 allowed GPUs were idle (`18 MiB` used, `0%` utilization, `compute_apps: []`) with `kernel_gpu_errors: []`.
- *Note on Subprocess Log Labels*: PyTorch CUDA OOM stack traces in `guards/a1_stress_*` and `guards/a1_th_050_g4_r1` print `GPU 0` because `CUDA_VISIBLE_DEVICES` maps the single allowed physical UUID (`GPU-767ac2de-...` for physical GPU 1, `GPU-ba5ab136-...` for physical GPU 4) to logical `cuda:0` inside the isolated worker process.

### 2.2 Four-Environment & Upstream Asset Immutability (`environment_summary.json`, `runtime_lock.json`, `stage_a0.json`)
- **`mot-det`**: `310` packages (`matches_s34_baseline: true`) — untouched.
- **`sam2`**: `38` packages (`matches_s36_baseline: true`) — untouched.
- **`dfine`**: `59` packages (`matches_s37_baseline: true`) — untouched.
- **`sam31`**: `70` packages (`matches_s39_v1_baseline: true`) — untouched.
- **`third_party/sam3`** (`/media/imc/data/mot-data/third_party/sam3`): Verified at commit `e5c4f025d249bee7882e25251e6c331f3830d101` with clean `git status --porcelain` (`""`).
- **Weights & Reused Read-Only Assets**:
  - `sam3.1_multiplex.pt` (`/media/imc/data/mot-data/facebook__sam3.1_main/sam3.1_multiplex.pt`): `3,502,755,717` bytes, SHA-256 `0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`.
  - Frozen `SAM 2.1` `12K M3` (`m3_train40.pt`): SHA-256 `804b3dd847cb893170ebfdcd266e30b962fb093e6249e999c332425e10ad3776`.
  - `19/19` S39 v1 report artifacts verified intact; `100/100` S26/S27 YOLOX caches verified `gt_read == false`; all `scripts/s39_*.py` files remain untouched.
- **License & Causality Disclosures**: Recorded explicitly in `environment_summary.json`, `runtime_lock.json`, `causality_checks.json`, and `README.md` (`Meta_SAM_License_User_Approved_Gated_Weights`; native `SAM 3.1 Object Multiplex` uses `hotstart_delay=15` and `recondition_every_nth_frame=16`).

---

## 3. Stage A1 Completeness, Zero-Leakage & Metric Parity

### 3.1 Zero `val25` / `test35` Leakage & Sequence Coverage
- **Zero Leakage**: Cache directory `/media/imc/data/mot-data/runs/s39_rev2_sam31_multiplex_val25_and_test35_20261214/cache/` contains only `dev8_cal/`. No `val25` or `test35` rollouts, caches, or submissions exist on disk. All `24` Stage A1 rollout metadata files (`stage_a1/dev8_rollouts/th_{050,060,070}/meta/M31_A0_NATIVE_SAM31/*.json`) record `gt_read == false`.
- **Sequence Coverage**: `8/8` `motion_dev8` sequences (`dancetrack0012`, `dancetrack0020`, `dancetrack0024`, `dancetrack0033`, `dancetrack0037`, `dancetrack0044`, `dancetrack0053`, `dancetrack0086`; `7,565` frames total) completed across all three thresholds `{0.50, 0.60, 0.70}` (`24/24` rollouts).

### 3.2 `obj_ptr` & Numerical Telemetry Across Stage A1
- **Dense-Crowd Stress (`dancetrack0020`, `bs=2`, `prob_thresh=0.50`)**: `583` frames, `peak_vram_gib = 12.285`, `max_obj_tracked_frame = 68`, `obj_ptr_found_count = 20,345`, `obj_ptr_zero_padded_count = 0`, `non_finite_events = 0`, `num_obj_dropped_total = 0`.
- **24 `motion_dev8` Rollouts (`{0.50, 0.60, 0.70}` × 8 sequences)**:
  - `obj_ptr_found_count = 293,173` total (`100%` real 256-dim demuxed `obj_ptr`).
  - `obj_ptr_zero_padded_count = 0` across all `24/24` rollouts.
  - `non_finite_events = 0` across all `24/24` rollouts.
  - `num_obj_dropped_total = 215` (`61` on `dancetrack0044` at `th_050` and `154` on `dancetrack0044` at `th_060`, both hitting `max_obj_tracked_frame = 128`, the `max_num_objects=128` cap; `0` dropped at `th_070`).

### 3.3 Exact CSV-to-Source Numeric Parity
Independent Python verification against `stage_a1/dev8_official/metrics_summary.json` and `stage_a1.json` confirms exact bit-level numeric parity (`max_abs_diff = 0.0 < 1e-9`):
- `dev8_prob_thresh_calibration.csv` (`6` rows = `3` thresholds × `2` arms): `max_abs_diff = 0.0` across `HOTA, DetA, AssA, IDF1, MOTA, IDSW, FP, FN, Frag`.
- `dev8_per_seq_calibration.csv` (`48` rows = `6` conditions × `8` sequences): `max_abs_diff = 0.0` across `HOTA, DetA, AssA, IDF1, MOTA, IDSW, FP, FN, Frag`.
- `checks.json` records `status = "PASS"` (`max_abs_diff=0.000e+00 < 1e-9`).

---

## 4. Engineering Repairs Audit

Comparing `sources/stage_a0/` against final `scripts/s39r2_*.py` and inspecting `guards/*/result.json` + worker logs confirms that all modifications were strictly isolated runtime/reporting engineering repairs in `scripts/s39r2_sam31_engine.py`, `scripts/s39r2_worker.py`, and `scripts/s39r2_report.py`. No scientific inputs, splits, weights, `scripts/s39_*.py`, or `third_party/sam3` files were altered.

1. **Dense-Crowd VRAM OOM & CPU Offload Fix** (`s39r2_worker.py`, `s39r2_sam31_engine.py`):
   - *Failure Evidence*: `a1_stress_bs2_0020_g1_r1` (exit `1`, GPU 1) and `a1_stress_bs1_0020_g1_r1` (exit `1`, GPU 1) OOMed in `_apply_object_wise_non_overlapping_constraints` (`>23.2 GiB` used); subsequently `a1_th_050_g4_r1` (`dancetrack0044`, exit `1`, GPU 4) OOMed in `_suppress_object_pw_area_shrinkage` (cancelling 4 running siblings with exit `-15`).
   - *Applied Fix*: Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in `s39r2_worker.py`; enabled `inner_tracker.offload_output_to_cpu_for_eval = True`; offloaded `raw_masks_by_frame` unconditionally to CPU; and added `_offload_old_frames(..., cutoff=fidx_target - 10)` in `s39r2_sam31_engine.py` to move cached `maskmem_features`, `maskmem_pos_enc`, `pred_masks*`, `image_features`, `image_pos_enc`, and `mask_inputs_per_obj` older than 10 frames to CPU.
   - *Verification*: Post-fix stress run `a1_stress_bs2_0020_g1_r3` (`12.285 GiB`) and `a1_th_050_g*_r2` (`6/6` GPUs, `14.098 GiB` peak on `dt0044`) completed with exit `0`.

2. **Pre-Removal `obj_ptr` Capture Hook** (`s39r2_sam31_engine.py`):
   - *Mechanism*: Added a temporary hook on `model.run_tracker_update_execution_phase` (`_observed_exec_phase`) to extract demuxed 256-dim `obj_ptr` into `pre_exec_ptrs` *before* tracker object removal/eviction runs during the execution phase, merging with post-step `_extract_ptrs` in `_observed_run_single` and cleanly restoring original hooks in `finally`.
   - *Verification*: Eliminated missing `obj_ptr` entries after mid-sequence removals (`0 / 293,173` zero-padded in Stage A1; `0 / 20,345` zero-padded in `dt0020` stress).

3. **`_safe_remove_objects` Upstream Bug Guard** (`s39r2_sam31_engine.py`):
   - *Failure Evidence*: `a1_th_060_g4_r1` (`dancetrack0044`, exit `1`, GPU 4) crashed with `RuntimeError: No points are provided; please add points first` inside upstream `video_tracking_multiplex_demo.py:3414` (cancelling 5 running siblings with exit `-15`). Upstream `remove_objects` clears all `cond_frame_outputs` and triggers `_reset_tracking_results` even when surviving objects remain in the multiplex bucket.
   - *Applied Fix*: Wrapped `inner_tracker.remove_objects` with `_safe_remove_objects` so that when `surviving` objects remain, `_reset_tracking_results` is temporarily suppressed and the earliest `non_cond_frame_outputs` frame (preferring input frames) is promoted back into `cond_frame_outputs`.
   - *Verification*: `a1_th_060_g*_r2` (`6/6` GPUs) and `a1_th_070_g*_r1` (`6/6` GPUs) completed with exit `0`.

4. **Stage E Report Export Extensions** (`s39r2_report.py`):
   - Added explicit `SKIPPED_STAGE_A1_GATE_FAIL` status propagation, `dev8_per_seq_calibration.csv` export, and Stage A1 `sweep_rows` vs `dev8_official/metrics_summary.json` parity assertion (`max_abs_diff < 1e-9`).

---

## 5. Artifact Ledger & Disclosures

### 5.1 `artifacts.json` Integrity
- All `23/23` currently registered artifacts in `reports/feasibility/s39_rev2_sam31_multiplex_amodal_m3_val25_test35_20261214/artifacts.json` exist on disk and match their recorded byte counts and SHA-256 checksums (`sam3.1_multiplex.pt` verified at `3,502,755,717` bytes and previously locked SHA-256 `0567debe...`).
- **Pending Registration**: `EXPERIMENT_AUDIT.md` (this audit) and `CLAIMS_FROM_RESULTS.md` will be registered in `artifacts.json` immediately after saving.

### 5.2 Explicit Disclosures
1. **`dense_vram_stress.json` vs `gpu_guard_summary.json` OOM Counter**: `dense_vram_stress.json` reports `dense_crowd_oom_or_fail_attempts = 0` because the final `s39r2_stage_a1.py` pass reused the existing post-offload `dancetrack0020` stress metadata from `a1_stress_bs2_0020_g1_r3`. The two earlier pre-offload OOM attempts (`a1_stress_bs2_0020_g1_r1`, `a1_stress_bs1_0020_g1_r1`) and the two `dev8` retry waves (`a1_th_050_g*_r1`, `a1_th_060_g*_r1`) are fully preserved in `gpu_guard_summary.json` and `run_manifest.json`.
2. **Runtime Monkeypatches**: `s39r2_sam31_engine.py` applies runtime wrappers (`_safe_remove_objects`, `_observed_exec_phase`, `_observed_run_single`, `_offload_old_frames`) and synchronizes `predictor.model.score_threshold_detection` and `new_det_thresh` (because `runtime_lock.json` Stage A0 AST inspection verified upstream `propagate_in_video` ignores `output_prob_thresh`) while keeping `third_party/sam3` unmodified on disk.
3. **Threshold Insensitivity on Two `dev8` Sequences**: `dancetrack0024` (`HOTA = 86.769`) and `dancetrack0037` (`HOTA = 30.155`) produced identical scores across `{0.50, 0.60, 0.70}` (due to `new_det_thresh = max(0.65, th)` and/or high-confidence detections on `dt0024`), while dense/noisy `dev8` sequences suffered heavy open-vocabulary `"person"` FP inflation (`43,177` to `53,990` FP across `dev8`).
4. **Causality & License**: Native `SAM 3.1 Object Multiplex` is gated under Meta SAM License (`Meta_SAM_License_User_Approved_Gated_Weights`) and uses a 15-frame streaming buffer (`hotstart_delay=15`, `recondition_every_nth_frame=16`).

---

## AUDIT VERDICT

**AUDIT VERDICT: `PASS_WITH_DISCLOSURES`**

All protocol guardrails, GPU `0/5` exclusion, 4-environment and upstream asset immutability, Stage A1 `motion_dev8` completeness (`8/8` sequences × `3` thresholds, `0` zero-padded `obj_ptr`, `0` non-finite events, `0` `val25`/`test35` leakage), exact `0.0` CSV-to-source parity, and clean `STOP_AFTER_A1_AND_EXPORT_DIAGNOSTIC_REPORT` termination are independently verified on disk, subject to the four factual disclosures documented in Section 5.2.
