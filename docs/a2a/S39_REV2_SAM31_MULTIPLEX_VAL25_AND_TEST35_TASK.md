# S39-rev2 Server Experiment Task: Calibrated `SAM 3.1 Object Multiplex` + Plug-in `12K M3` & `478K ST-IDC` (`DanceTrack val25` 7-Arm × 3-Seed + Conditional Blind `test35`)

- **Protocol**: [`manifests/protocols/s39_rev2_sam31_multiplex_val25_and_test35_20261214.yaml`](../../manifests/protocols/s39_rev2_sam31_multiplex_val25_and_test35_20261214.yaml) (`version: 2`)
- **Status**: `DESIGN_READY_NOT_RUN`（**Round 2 of 2 · 终局轮**）
- **Predecessors**:
  - S39 v1 Diagnostic Stop (`AUDIT = PASS`): [`reports/feasibility/s39_sam31_multiplex_amodal_m3_dancetrack_20261214/README.md`](../../reports/feasibility/s39_sam31_multiplex_amodal_m3_dancetrack_20261214/README.md)
  - S36-rev2 Blind `test35` Milestone (Apache 2.0 `SAM 2.1`): [`docs/milestones/dancetrack_test35_s36_rev2_codabench_20261213.md`](../milestones/dancetrack_test35_s36_rev2_codabench_20261213.md) (`A0 69.6 -> A2 72.8 -> A5 73.5`)
  - S37 3-Seed Confirmation & `SportsMOT`: [`reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/README.md`](../../reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/README.md) (`val25 A0 64.057 -> A2 66.970 -> A3 68.525 / A5 68.435`)
- **Report Directory**: `reports/feasibility/s39_rev2_sam31_multiplex_amodal_m3_val25_test35_20261214/`
- **Run Output Directory**: `/media/imc/data/mot-data/runs/s39_rev2_sam31_multiplex_val25_test35_20261214/`
- **Test35 Submissions Directory**: `/media/imc/data/mot-data/submissions/s39_rev2/`

---

## 1. Scientific Question & Why S39-rev2 Fixes S39 v1

S39 v1 (`0.118h`, `AUDIT = PASS`) already proved three major engineering & scientific facts on `dancetrack0004`:
1. Official Meta `SAM 3.1 Object Multiplex` runs cleanly on 24 GiB RTX 4090 D (`4.303 FPS`, 6-GPU `train40+val25` projection `0.724h`), with **`4,854 / 4,854` real 256-dim demuxed `obj_ptr`** extracted (`0` zero-padded, `0` non-finite events).
2. Raw `M31_A0_NATIVE_SAM31` scored **`59.504 HOTA`** on `dancetrack0004` — already **`+1.507 HOTA / +4.048 AssA / +5.468 IDF1 / -83 FN`** above S36 `SAM 2.1 A0 (57.997)`. The v1 stop happened because the hardcoded `>= 62.0` single-sequence gate did not account for `dancetrack0004` being a low-HOTA video, and default `default_output_prob_thresh=0.5` produced `528` open-vocabulary `"person"` FPs (vs S36 `212`).
3. Zero-shot plug-in of our frozen `SAM 2.1`-trained `12K M3` (`m3_train40.pt`) immediately lifted `M31_A0` from `59.504` → **`61.279 HOTA (+1.775 HOTA / +3.737 DetA / +4.710 MOTA, 0 extra IDSW, Frag 117->65)`**.

**S39-rev2 (`Round 2 of 2`) makes exactly two targeted protocol fixes before running the full benchmark**:
1. **Dense-Crowd VRAM Safety (`batch_size=2`, auto-fallback `1`)**: Because `dt0004` (`max_obj=7`) peaked at `21.622 GiB` with `batch_size=4`, S39-rev2 lowers `batched_grounding_batch_size=2, postprocess_batch_size=2` (fallback `1` if `peak_vram_gib > 21.0` or OOM) and stress-tests the densest `train40` crowd sequence (`dancetrack0020` + max-concurrent-GT `train40` sequence if different) on GPU 1 first.
2. **Zero-Leakage `motion_dev8` Threshold Calibration & Gate**: Replace the single-video `dt0004 >= 62.0` gate with a 6-GPU sweep of `default_output_prob_thresh in {0.50, 0.60, 0.70}` strictly on `motion_dev8` (`8` seqs, `7,565` frames, **ZERO `val25` peeking**). Lock the winning threshold by highest `M31_A0` HOTA (tie-breaker: `AssA`, then lowest `FP`), gated on `winning_dev8_M31_A0 >= 57.827` (`S36_A0_dev8 56.827 + 1.00`).

**License & Separation Disclosure**:
- Phase 1 (`B2_PAFPN_RT`, `61.80 test35`) and Phase 2A (100% Apache 2.0 `SAM 2.1`, `DanceTrack test35 = 73.5 / SportsMOT val45 = 78.63`) remain **100% frozen & untouched**.
- `SAM 3.1` is explicitly recorded as **Phase 2B Foundation-Model Scaling (`Meta_SAM_License_User_Approved_Gated_Weights`)**.
- **Causality Transparency**: Disclose explicitly in all tables/reports that native `SAM 3.1 Object Multiplex` uses `hotstart_delay=15` and `recondition_every_nth_frame=16` (15-frame streaming buffer), whereas our plug-in `12K M3` is strictly `0`-frame online and `478K ST-IDC` is strictly `<= 60`-frame causal (verified by `200f` vs `260f->200f` truncation parity).

---

## 2. Non-Negotiable Hardware, Environment & Asset Guardrails

1. **Physical GPU Allowlist**: **NEVER** touch physical GPU `0` or GPU `5`. Strictly use `CUDA_DEVICE_ORDER=PCI_BUS_ID` and verified allowed UUIDs `{1, 2, 3, 4, 6, 7}`:
   - GPU 1: `GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e`
   - GPU 2: `GPU-b8d12ea9-892d-6e5f-5db3-1784f847830d`
   - GPU 3: `GPU-120d2ed1-8ca8-bf58-b410-dd9c5d310e3b`
   - GPU 4: `GPU-ba5ab136-89eb-3b82-55a1-17e92e46ec05`
   - GPU 6: `GPU-0d86baf6-7b43-a8cf-34ca-8473d5e48a5d`
   - GPU 7: `GPU-b6a16d76-c59c-a1f0-3557-2026e1aca68c`
   - Immediate stop on any new Xid, PCIe Link Down, Card not present, GPU disappearance, or non-finite state.
2. **4-Environment Immutability (Zero Package Installs)**:
   - `/home/imc/anaconda3/envs/mot-det` (`310` pkgs) — **DO NOT MUTATE**
   - `/media/imc/data/mot-data/envs/sam2` (`38` pkgs) — **DO NOT MUTATE**
   - `/media/imc/data/mot-data/envs/dfine` (`59` pkgs) — **DO NOT MUTATE**
   - `/media/imc/data/mot-data/envs/sam31` (`70` pkgs, verified in S39 v1) — **REUSE READ-ONLY, DO NOT MUTATE**
3. **Immutable Historical Assets & Scripts**:
   - **NEVER** overwrite `S21–S39 v1` runs, reports, backups, or `scripts/s39_*.py`.
   - Implement all S39-rev2 runner scripts cleanly under isolated `scripts/s39r2_*.py` (you may import pure read-only helpers from `scripts/s39_common.py`, `scripts/s36_amodal.py`, `scripts/s37_st_idc.py`, or copy & extend `s39_sam31_engine.py` into `s39r2_sam31_engine.py` without modifying any `s39_*.py` file).
4. **Verified Read-Only Reused Assets**:
   - `SAM 3.1` checkpoint: `/media/imc/data/mot-data/weights/sam31/sam3.1_multiplex.pt` (resolved `/media/imc/data/mot-data/facebook__sam3.1_main/sam3.1_multiplex.pt`, `3,502,755,717` bytes, SHA-256 `0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`)
   - `third_party/sam3`: `/media/imc/data/mot-data/third_party/sam3` (commit `e5c4f025d249bee7882e25251e6c331f3830d101`)
   - Frozen `SAM 2.1` `12K M3` (`seed=73`): `/media/imc/data/mot-data/runs/s36_amodal_sam2_st_idc_mot_20261213/models/m3/m3_train40.pt` (SHA-256 `804b3dd847cb893170ebfdcd266e30b962fb093e6249e999c332425e10ad3776`)
   - `YOLOX-X` caches (for `M31_A1_RULE_CTRL` and `M3` detector-context features): S26 `train/val` + S27 `test35` (`gt_read=false`).
5. **Security & Submission Hygiene**: **NEVER** log/commit HF tokens; **NEVER** read `test35` GT; **NEVER** auto-upload to CodaBench; **NEVER** auto `git commit/push` or launch S40.

---

## 3. Execution Stages & Exact Auto-Continue Gates

All stages below **continue automatically** upon passing their predeclared gates within the resource caps (`<= 9.5h` wall / `<= 45.0 GPUh` / `<= 25.0 GiB` new disk / `<= 22.0 GiB` VRAM/GPU; max `2` engineering repair attempts per stage, preserving all failed attempts).

### Stage A0 — Preflight & Read-Only Asset Lock
- Verify GPU `0/5` exclusion & 6-GPU UUID allowlist; verify `mot-det (310)`, `sam2 (38)`, `dfine (59)`, `sam31 (70)` package counts unchanged; verify `sam3.1_multiplex.pt` SHA-256 & `third_party/sam3` commit & `m3_train40.pt` SHA-256.
- Inspect `build_sam3_multiplex_video_predictor(..., default_output_prob_thresh=...)` in `third_party/sam3` to confirm whether `default_output_prob_thresh` directly controls detection/output thresholding (or if `score_threshold_detection` on `predictor.model` must also be synchronized); record exact effective threshold behavior in `runtime_lock.json`.

### Stage A1 — Dense-Crowd VRAM Stress Test & `motion_dev8` Threshold Calibration (`ZERO val25 peeking`)
1. **Dense-Crowd VRAM Stress Test (GPU 1)**:
   - Scan `train40` GT manifests (purely for selecting the stress-test sequence) to identify the sequence with maximum concurrent dancers; run `dancetrack0020` (and that densest `train40` sequence if different) on physical GPU 1 with `batched_grounding_batch_size=2, postprocess_batch_size=2` (`default_output_prob_thresh=0.50`).
   - If `peak_vram_gib > 21.0` or OOM occurs, automatically retry with `batched_grounding_batch_size=1, postprocess_batch_size=1` (preserving the failed/high-VRAM attempt).
   - Lock the verified safe batch size (`2` or `1`). **Gate**: `dense_crowd_peak_vram_gib <= 22.0`, `dense_crowd_oom_count == 0`, `non_finite_events == 0`, real `256d` `obj_ptr` extracted.
2. **`motion_dev8` Threshold Sweep (`6` GPUs parallel)**:
   - Run `SAM 3.1 Object Multiplex` (`text_prompt="person"`, safe batch size) across `default_output_prob_thresh in {0.50, 0.60, 0.70}` on `motion_dev8` (`8` seqs: `0012, 0020, 0024, 0033, 0037, 0044, 0053, 0086`; `7,565` frames, `gt_read=false` during rollout).
   - Evaluate `M31_A0` (and diagnostic `M31_A2_ZERO_SHOT_SAM2`) for each threshold via CPU TrackEval, saving `dev8_prob_thresh_calibration.csv`.
   - Lock winning `prob_thresh` strictly by highest `motion_dev8` `M31_A0` HOTA (tie-breaker: highest `AssA`, then lowest `FP`).
   - **Stage A1 Gate**:
     - `dense_crowd_peak_vram_gib <= 22.0` and `0` OOM;
     - `projected_6gpu_train40_val25_hours <= 4.0`;
     - `winning_motion_dev8_M31_A0_HOTA >= 57.827` (`S36_A0_dev8 56.827 + 1.00`).
   - **On Fail**: Stop cleanly after Stage A1 and jump directly to Stage E diagnostic export & audit (`SKIP Stage B/C/D`).
   - **On Pass**: Reuse the winning `prob_thresh`'s `8` `motion_dev8` `.npz` caches directly in Stage B!

### Stage B — `train40` Cache & 3-Seed `{13, 37, 73}` `M3` + `ST-IDC` Training
- Run `SAM 3.1 Object Multiplex` (locked `prob_thresh` & safe batch size) across 6 allowed GPUs on `motion_train32` (`32` seqs, `34,231` frames, `gt_read=false`), combining with the Stage A1 winning `motion_dev8` caches to form full `train40` (`40` seqs, `41,796` frames).
- Verify `100%` real 256-dim `obj_ptr` coverage (`obj_ptr_zero_padded_count` logged explicitly).
- For each seed in `{13, 37, 73}`:
  1. Fit internal `12K M3` (`AmodalRefinerMLP`, `16` ep) on `motion_train32` -> calibrate `M31_A3_KIN`, `M31_A4_ST_IDC`, `M31_A5_ST_IDC_SPLIT` thresholds strictly on `motion_dev8` (**ZERO `val25` peeking**);
  2. Fit final `12K M3` (`16` ep) and `478K ST-IDC` (`24` ep, using real 256d `SAM 3.1` demuxed `obj_ptr`, with 2-cycle deadloop guard) on full `train40`, saving learning curves and calibration lock JSON.

### Stage C — Authoritative Unseen `DanceTrack val25` 7-Arm × 3-Seed Evaluation
- Run `SAM 3.1 Object Multiplex` (locked `prob_thresh` & safe batch size) across 6 allowed GPUs on unseen `DanceTrack val25` (`25` seqs, `25,508` frames, `gt_read=false`, **ZERO `val25` tuning**), caching compact `.npz` telemetry once.
- Evaluate all **7 arms × 3 seeds `{13, 37, 73}`** via unified CPU TrackEval + CLEAR (`HOTA, DetA, AssA, IDF1, MOTA, IDSW, FP, FN, Frag`):
  1. `M31_A0_NATIVE_SAM31` (raw modal mask boxes, `0` extra params)
  2. `M31_A1_RULE_CTRL` (analytic modal-to-YOLOX rule control, `0` extra params)
  3. `M31_A2_M3_ZERO_SHOT_SAM2` (**ZERO-SHOT** plug-in of frozen `SAM 2.1` `12K M3` `m3_train40.pt`)
  4. `M31_A2_M3_INDOMAIN` (`12K M3` trained on `train40` `SAM 3.1`, 3 seeds)
  5. `M31_A3_KIN_LINK_CTRL` (zero-param `W<=60f` kinematic linking on `M31_A2_INDOMAIN`, 3 seeds)
  6. `M31_A4_ST_IDC_LINK` (`478K ST-IDC` `W<=60f` linking on `M31_A2_INDOMAIN`, 3 seeds)
  7. `M31_A5_ST_IDC_SPLIT_LINK` (`478K ST-IDC` collision-split + linking `W<=60f`, 3 seeds)
- **Efficiency & Causality**:
  - Measure GPU 1 batch=1 FPS & peak VRAM on `dancetrack0004` (`1,203` frames);
  - Verify `200f` vs `260f->200f` downstream truncation parity (`0` coordinate/ID diffs) for `M3` (`0f`) and `ST-IDC` (`<=60f`) on cached rollouts, transparently disclosing native `SAM 3.1` `hotstart_delay=15`.
- **Stage C Promotion Gate to Stage D**:
  - `M31_A2_M3_INDOMAIN (3-seed mean) >= M31_A0_NATIVE_SAM31 + 1.00`; AND
  - `max(M31_A0..M31_A5)_val25_HOTA >= 72.00`.
  - **On Fail**: Skip Stage D and proceed directly to Stage E.

### Stage D — Conditional Blind `DanceTrack test35` Packaging (`NEVER auto-upload`)
- Runs **iff** Stage C passes.
- Run `SAM 3.1 Object Multiplex` (locked `prob_thresh` & safe batch size) across 6 allowed GPUs on blind `DanceTrack test35` (`35` seqs, `38,551` frames, `gt_read=false`).
- Package **4 verified CodaBench ZIPs** under `/media/imc/data/mot-data/submissions/s39_rev2/` using locked `seed=73`:
  1. `M31_A0_NATIVE_SAM31_test35.zip`
  2. `M31_A2_M3_ZERO_SHOT_SAM2_test35.zip`
  3. `M31_A2_M3_INDOMAIN_test35.zip`
  4. `<BEST_LINKED_ARM>_test35.zip` (selected strictly by highest `val25` 3-seed mean HOTA among `M31_A3_KIN`, `M31_A4_ST_IDC`, `M31_A5_ST_IDC_SPLIT`).
- Verify `35/35` sequences, `38,551` frames, valid MOT format, `gt_read=false`, SHA-256 hashes, and `dancetrack0003` prefix parity. **NEVER auto-upload to CodaBench!**

### Stage E — Full Report Bundle & Independent Dual Read-Only Audit
- Export full-precision CSVs/JSONs under `reports/feasibility/s39_rev2_sam31_multiplex_amodal_m3_val25_test35_20261214/`:
  - `README.md`, `metrics.json`, `runtime_lock.json`, `artifacts.json` (SHA-256 ledger), `gpu_guard_summary.json`, `dev8_prob_thresh_calibration.csv`, `dense_vram_stress.json`, `val25_aggregate_3seed.csv`, `val25_per_seed.csv`, `val25_per_seq.csv`, `learning_curves.csv`, `st_idc_calibration_lock.json`, `causality_checks.json`, `case_samples.csv`, and `test35_packaging_manifest.json` (if Stage D ran).
- Run independent read-only **`EXPERIMENT_AUDIT.md`** and **`CLAIMS_FROM_RESULTS.md`** (verify all CSVs against source results, SHA-256s, GPU `0/5` exclusion, 4-env immutability, zero token leaks, and causality/license disclosures).
- Update `reports/README.md`, `docs/progress_log.md`, and `docs/a2a/LATEST.md`.
- **STOP cleanly** without auto `git commit/push`, without CodaBench upload, and without launching S40.
