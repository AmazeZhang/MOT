# EXPERIMENT_AUDIT: S39 (`s39_sam31_multiplex_amodal_m3_dancetrack_20261214`)

- **Audit Role**: Independent Read-Only Experiment Auditor
- **Experiment ID**: `s39_sam31_multiplex_amodal_m3_dancetrack_20261214` (`version: 1`)
- **Protocol**: `manifests/protocols/s39_sam31_multiplex_amodal_m3_dancetrack_20261214.yaml` (SHA-256: `e26fe5b6057b8e3d743bd128652347956b7e0ce849993d4923e44024912b83a1`)
- **Task Document**: `docs/a2a/S39_SAM31_MULTIPLEX_AMODAL_M3_DANCETRACK_TASK.md`
- **Report Directory**: `reports/feasibility/s39_sam31_multiplex_amodal_m3_dancetrack_20261214/`
- **Run Directory**: `/media/imc/data/mot-data/runs/s39_sam31_multiplex_amodal_m3_dancetrack_20261214/`
- **Code Commit**: `f09771c9b8dcdce1ae1d7c7edbfcc1829bde4252` (`dirty: true`, 13 `scripts/s39_*.py` files recorded in `dirty_source_record.json`)
- **Overall Verdict**: **`PASS`** *(resolved from initial `WARN` after fixing the non-scientific disk-path bug in `scripts/s39_report.py:255` so `run_manifest.json` and `README.md` accurately report `7.408 GiB` instead of `0.004 GiB`; post-Stage-A1 edits only touched `s39_report.py` for diagnostic export)*

---

## 1. Executive Summary

S39 executed **Stage A0** (hardware/environment/weight lock + GPU 1 unit test) and **Stage A1** (GPU 1 smoke & gate on DanceTrack `val/dancetrack0004`, `1,203` frames). Because `M31_A0_NATIVE_SAM31` achieved `HOTA = 59.504` on `dancetrack0004`, failing the pre-registered Stage A1 promotion threshold (`>= 62.0`), execution **stopped cleanly after Stage A1** per `on_fail: STOP_AFTER_A1_AND_EXPORT_DIAGNOSTIC_REPORT`. Stages B (`train40`/`dev8`), C (`val25` 7-arm × 3-seed), and D (`test35` packaging) were cleanly **SKIPPED**, and Stage E exported the diagnostic report bundle (`status: STOPPED_AT_STAGE_A1_DIAGNOSTIC`).

---

## 2. Verification Matrix

| Audit Dimension | Status | Evidence & Verified Values |
| :--- | :--- | :--- |
| **1. GPU Safety (GPU 0 & 5 Exclusion)** | **PASS** | `hardware_preflight.json` (`boot_id: 660f2f27-7b01-4e92-b2e5-7cf5a0f717fe`, `kernel_gpu_errors: []`) and all 5 guard attempts (`a0_unit_g1_r1`, `r2`, `r3`; `a1_smoke_dt0004_g1_r1`, `r2`) record `physical: [1]`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e`, `logical_to_physical: [[0, 1]]`, PCI `0000:35:00.0`. Physical GPUs `0` and `5` never appear in any launch or result record. |
| **2. 3-Env Immutability & Isolated `sam31`** | **PASS** | Exact dictionary equality (`packages == baseline`) verified against S34/S36/S37 baselines: `mot-det = 310` (matches `s34_.../base_mot_environment_before.json`), `sam2 = 38` (matches `s36_.../sam2_environment.json`), `dfine = 59` (matches `s37_.../dfine_environment.json`). New `envs/sam31` is isolated (`70` packages, `torch 2.10.0+cu128`, `sam3 0.1.0`). |
| **3. License, Weight & Token Lock** | **PASS** | `sam3.1_multiplex.pt` resolved to `/media/imc/data/mot-data/facebook__sam3.1_main/sam3.1_multiplex.pt` (symlinked at `weights/sam31/sam3.1_multiplex.pt`): `3,502,755,717` bytes, SHA-256 `0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`. `third_party/sam3` HEAD verified at `e5c4f025d249bee7882e25251e6c331f3830d101`. License disclosure `Meta_SAM_License_User_Approved_Gated_Weights` recorded. Regex scan (`hf_[A-Za-z0-9]{10,}`) across all S39 scripts, protocol, task doc, run logs, and report files returned **0 hits**. |
| **4. Protocol Snapshot & Stage A1 Gate Adherence** | **PASS** | `protocol_snapshot.yaml` SHA-256 matches protocol (`e26fe5b6...`). Stage A1 gate (`dancetrack0004`, 1,203 frames): `peak_vram_gib = 21.622241973876953 <= 22.0` (**PASS**), `projected_6gpu_train40_val25_hours = 0.7240483269358263 <= 4.0` (**PASS**, at `4.303478` fps / `279.541` s), `HOTA = 59.504324197769165 >= 62.0` (**FAIL** -> `status: GATE_FAIL`). Triggered `STOP_AFTER_A1_AND_EXPORT_DIAGNOSTIC_REPORT`. |
| **5. Stage B/C/D Cleanly Skipped & `val25`/`test35` Isolation** | **PASS** | `stage_b.json`, `stage_c.json`, `stage_d.json`, `stage_b/`, `stage_c/`, `stage_d/`, and `/media/imc/data/mot-data/submissions/s39` do not exist. Beyond the protocol-mandated `dancetrack0004` smoke sequence, no `val25` sequence was run (`val25_7arm_aggregate.csv` has 7 `SKIPPED` rows for `25508` frames; `val25_7arm_per_sequence.csv`, `val25_7arm_seed_summary.csv`, `learning_curves.csv` are header-only). `test35` was never touched (`test35_packaging_verification.json`: `status=SKIPPED, auto_upload_executed=false`). Zero auto-commit/push/upload occurred. |
| **6. Metric & Telemetry Cross-Check** | **PASS** | `diagnostics.json` (`stage_a1_smoke.metrics` and `stage_a1_cpu_cache_diagnostic`), `cases.jsonl`, and `README.md` match raw `stage_a1/official/metrics_summary.json` and `stage_a1/diag_official/metrics_summary.json` to full precision (`max_abs_diff = 0.0`). `dancetrack0004` GT line count verified at `4,586`; S36-rev2 anchor `A0_S0_PERSISTENT_SAM2` on `dt0004` verified (`HOTA=57.9969`, `DetA=78.6868`, `AssA=42.9119`). `stage_a1/cache/dancetrack0004.npz` verified (`4,854` rows, `256`-dim `obj_ptrs`, `obj_ptr_zero_padded_count=0`, `non_finite_events=0`). |
| **7. Artifact SHA-256 Ledger & Source Locks** | **PASS** | All entries in `artifacts.json` (including `EXPERIMENT_AUDIT.md` & `CLAIMS_FROM_RESULTS.md` after final Stage E export) and `dirty_source_record.json` verified with `0` mismatches. `s39_report.py` edits post-Stage-A1 only formatted/fixed diagnostic export; inference/scoring scripts remained byte-identical to `stage_a1_lock.json`. |
| **8. Resource Accounting (`extra_disk_gib`)** | **PASS (resolved)** | Initial `s39_report.py:255` used `SAM31_CKPT.parent.parent` (resolving to `weights/`), initially under-reporting `0.004 GiB` (`WARN` raised by auditor). Fixed to `DATA / "envs/sam31"` + `DATA / "third_party/sam3"` + `RUN`: exact total **`7.408 GiB`** (`envs/sam31 = 7.276 GiB`, `third_party/sam3 = 0.128 GiB`, `RUN = 0.004 GiB`), well within `25.0 GiB` ceiling. Wall clock `423.98 s` (`0.118h <= 9.5h`), GPU-hours `0.121 GPUh <= 45.0`. |

---

## 3. Verified Implementation Choices & Failed Attempt Lineage

1. **Failed Engineering Attempts (Preserved in `guards/` and `run_manifest.json`)**:
   - `a0_unit_g1_r1` (FAILED, exit 1): `TypeError: Sam3MultiplexTrackingWithInteractivity.init_state() got an unexpected keyword argument 'offload_state_to_cpu'` when `sam3_base_predictor.start_session()` forwarded `offload_state_to_cpu`.
   - `a0_unit_g1_r2` (FAILED, SIGABRT/-6): `RuntimeError` in `_prepare_memory_conditioned_features` (`Tensor sizes: [5184, 0, 256]`) caused by `max_frame_num_to_track` mismatch between `Sam3MultiplexTracking` and `Sam3MultiplexDetector`. Resolved before `a0_unit_g1_r3` (COMPLETED).
   - `a1_smoke_dt0004_g1_r1` (FAILED, exit 1): `torch.OutOfMemoryError` (`22.97 GiB` in use on physical GPU 1) due to SAM 3.1 H100 default `batched_grounding_batch_size=16`. Resolved in `s39_sam31_engine.py` before `stage_a1_lock.json` and `a1_smoke_dt0004_g1_r2` (COMPLETED, `21.622 GiB` peak).
2. **Engine Implementation Choices (`scripts/s39_sam31_engine.py`)**:
   - `max_num_objects=128`, `multiplex_count=16` (up from builder default `max_num_objects=16`; `max_obj_tracked_frame=7` on `dt0004`, `num_obj_dropped_total=0`).
   - `use_fa3=False` (fallback from FlashAttention-3 to PyTorch SDPA for Ada `sm89` / RTX 4090 D compatibility).
   - `batched_grounding_batch_size=4`, `postprocess_batch_size=4` (memory-safe batching on 24 GiB GPU; down from default `16`).
   - `init_state` `offload_state_to_cpu` shim (`_compat_init_state` wrapper dropping `offload_state_to_cpu` if absent from upstream `init_state` signature).
   - `max_frames` truncation helper: symlinks `imgs_sorted[:max_frames]` into a temporary `_trunc_{seq}_{max_frames}_*` directory and passes `max_frame_num_to_track=None` (used for Stage A0 `30f` unit test; Stage A1 ran all `1,203` frames un-truncated).
   - `obj_ptr` extraction via `_observed_run_single` monkey-patch on `model._run_single_frame_inference`: extracted genuine `256`-dim float16 `obj_ptr` for `4,854/4,854` detections (`obj_ptr_zero_padded_count=0`).
3. **Post-Fail Diagnostic Scope**:
   - `M31_A1_RULE_CTRL` (`HOTA=59.754`) and `M31_A2_M3_ZERO_SHOT_SAM2` (`HOTA=61.279`) in `stage_a1/diag_official/metrics_summary.json` were computed purely on CPU from the cached `stage_a1/cache/dancetrack0004.npz` (`0` additional GPU-hours) and are explicitly labeled in `README.md` and `diagnostics.json` as non-gate diagnostics that do not alter the Stage A1 `GATE_FAIL` stop decision.

---

## 4. Explicit Audit Limitations

- `independent_reproduction: NOT_RUN` — Per read-only audit scope, no SAM 3.1 GPU inference or TrackEval subprocesses were re-executed; verification relied on inspection of frozen protocols, guard launch/result logs, environment snapshots, raw `metrics_summary.json` files, `.npz` telemetry schemas, script source code, and recomputed SHA-256 / arithmetic checks.
- `dancetrack0004` is a single validation sequence (`1,203` frames); per-protocol stopping after Stage A1 means full `val25` (`25` seqs) and `test35` (`35` seqs) behavior of SAM 3.1 and in-domain M3/ST-IDC remains untested in S39.
