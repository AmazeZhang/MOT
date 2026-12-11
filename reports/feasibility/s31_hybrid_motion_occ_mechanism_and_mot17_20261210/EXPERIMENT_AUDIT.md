# Experiment Integrity Audit: S31 (`s31_hybrid_motion_occ_mechanism_and_mot17_20261210`)

- **Audit Timestamp:** `2026-12-11` (Independent Read-Only Audit)
- **Run Status:** `STOPPED_PARTIAL` (terminated `2026-12-11T02:38:01.264955+08:00`; user archived without MOT17 rerun)
- **Overall Audit Verdict:** **`WARN` — Partial Run Integrity Verified (Tracks 1 & 2 `PASS` with Disclosed Caveats; Track 3 MOT17 `INCOMPLETE / UNSCORED`; `independent_reproduction: NOT_RUN`)**
  - **Provisional Acceptance Status:**
    1. **Track 1 (`Hybrid-OC`) & Track 2 (`SAM2_OCC_ONLY`) Scientific & Engineering Integrity:** **ACCEPTED (Verified).** All `14,175` official TrackEval metric cells, `540` seed summary cells, `204,390` training steps across 6 OCC fits, same-input quality diagnostics, efficiency profiles, and negative gate determinations match raw artifacts with zero mismatches.
    2. **Track 3 (`MOT17`) Empirical Claims:** **REJECTED / BLOCKED.** `0/26` planned groups produced official TrackEval scores; 6 plain transfer trajectory sets exist without official scoring, 6 Hybrid transfer calibration jobs failed/cancelled on `Nonfinite Hybrid-OC Kalman prediction`, and 14 remaining groups (in-domain fits and shared controls) were never launched. No MOT17 tracking performance claim is permitted.
    3. **Governance, GPU Safety, & Non-Mutation:** **PASS.** All `55/55` CUDA launches strictly excluded physical GPUs `0` and `5` via exact UUIDs; base `mot-det` environment (`310` packages) was unchanged; no detector retraining or online SAM2 inference occurred; post-stop CPU forensics (`0` GPUs, `0` scores) installed no runtime repair.

---

## 1. Structured Verification Summary

| Audit Domain | Check Scope & Raw Evidence Inspected | Verified Result | Status |
|---|---|---|---|
| **Protocol & Revision Lock** | `S31_HYBRID_MOTION_OCC_MECHANISM_AND_MOT17_TASK.md`, `manifests/protocols/...yaml`, `protocol_runtime_v2.yaml`, `protocol_snapshot.yaml`, `track3_v2_authorization_lock.json`, `d_mot17_runtime_lock.json` | Git protocol, `protocol_runtime_v2.yaml`, and `protocol_snapshot.yaml` share exact SHA-256 `565042ecce2ff56ca0bf6bddf2d7bc19635221eaae02ecab9b46a0c9b5de4310`; `d_mot17_runtime_lock.json` matches all 15 working-tree `s31_*.py` scripts; v2 Track 3 amendment frozen before Track 3 GPU work | **PASS** |
| **Split Disjointness & Leakage Boundaries** | `preflight.json`, `occ_only_target_audit.json`, `mot17_runtime_lock.json`, `input_inventory.json` (Dance/Sports/MOT17), `scripts/s31_occ.py`, `scripts/s31_prepare.py` | Dance `train=40`/`val=25` (0 overlap), Sports `train=45`/`val=45` (0 overlap), MOT17 half-split `2,657` train (`[1, floor(N/2)]`) / `2,659` val (`[floor(N/2)+1, N]`) across 7 FRCNN seqs (5,316 total, 0 overlap); `sam2_calls=0`, `gt_read=false` on proposals/rollouts; `test35_submissions.json` = `NOT_TRIGGERED` (`uploaded=false`) | **PASS** |
| **Calibration Tail & Provenance Disclosure** | `scripts/s26_trackers.py:824`, `mot17_failure_summary.json`, `mot17_provenance_issue.json`, `mot17_availability*.json`, `guards/s31_d_transfer_B1_s13_v1/stdout.log` | Dance/Sports tails = `640` frames (`train40[::8]`, `train45[::9]`); MOT17 tail = `402` frames (last 15% of train-half). Legacy hardcoded `640` console print in `s26_trackers.py:824` is explicitly disclosed. Forbidden `bytetrack_x_mot17.pth.tar` excluded; approved `bytetrack_ablation.pth.tar` (`26cb8d28...`) verified via strict CPU load | **PASS (with disclosed console discrepancy & documentary caveats)** |
| **GPU 0/5 Exclusion** | `hardware_preflight.json`, all `55` `guards/*/launch.json` + `result.json` | `55/55` launches (`49 COMPLETED`, `6 FAILED`) used `CUDA_DEVICE_ORDER=PCI_BUS_ID` and exact UUIDs for physical GPUs `{1,2,3,4,6,7}` only; `0` occurrences of physical GPU `0` or `5` in `physical`, `CUDA_VISIBLE_DEVICES`, `gpu_states`, or `logical_to_physical` | **PASS** |
| **Base Env Invariance** | `base_mot_environment_check.json`, `base_mot_environment_{before,after}.json` | `310` base packages before/after equal (`torch 2.6.0+cu124`, `numpy 1.26.4`, etc.); S26 `python_deps` overlay separately disclosed | **PASS (package metadata only)** |
| **Compute & Disk Accounting** | `execution_terminal.json`, `guards/*/result.json` | Wall-clock `3.853813467489 h` (`<= 8.0 h`; guard span `3.760426 h`); summed guard `gpu_seconds/3600 = 14.168566638165 GPUh` (matches `execution_terminal.json`, `<= 35.0 GPUh`); extra disk `15,608,549,121` bytes = `14.536594 GiB` (`<= 25.0 GiB`). Original 8h window (`22:46:47`–`06:46:47 +08`) expired | **PASS** |
| **Official Metric & Seed Recomputations** | Raw `official/{occ,hybrid}/{dance,sports}/bundle.json`, S30 `official/{dance,sports}/bundle.json`, `aggregate_metrics.csv`, `per_sequence_metrics.csv`, `seed_summary.csv`, `decision.json`, `track2_decision.json` | `14,175/14,175` metric cells (`945` aggregate + `13,230` per-sequence across `105` completed aggregate rows / `1,470` completed video rows) exact match (`0` mismatches); `540/540` `seed_summary.csv` cells exact match (`abs_tol=1e-12`); `26` MOT17 rows (`6 PARTIAL`, `6 FAILED`, `14 NOT_RUN`) and `182` seq rows retain blank metrics; all gate booleans verified | **PASS** |
| **Diagnostics, Curves & Efficiency** | `quality_same_inputs.json`, `paired_video_diagnostics.json`, `efficiency_frontier.csv`, `checkpoint_selection.json`, `students/*/OCC/seed*/pair_fit/B2_PAFPN_RT/steps.jsonl` | Pooled QSI means exact (`Dance: OCC 0.783404 vs SAM2 0.339440, Y2 0.661704`; `Sports: OCC 0.954005 vs SAM2 0.386824, Y2 0.934976`); all `8` paired-video comparisons verified; `4/4` efficiency rows exact; `204,390/204,390` step records across 6 OCC fits finite & consecutive | **PASS** |
| **Post-Stop CPU Forensics** | `poststop_cpu_forensics.json`, `scripts/s31_cpu_forensics.py`, `forensics/s31_poststop_cpu_nan_replay_v1/{result.json,candidate_acceptance_v2.json}`, `scripts/s31_hybrid.py` | Unchanged fault replayed (`REPRODUCED` in `19.946447 s`, `853` steps): `MOT17-02-FRCNN` train frame `298` (`cfg=[0.55,0.35,0.30]`) yielded `area=-896.176689`, `aspect=0.335902`, causing `NaN` `sqrt` at frame `299`. `gpu_workloads=0`, `optimizer_steps=0`, `tracking_scores_computed=0`, `repair_applied=false` (`s31_hybrid.py` still raises unchanged). Detached candidate passed pure-state check only (`candidate_acceptance_v2.json`) | **PASS (engineering forensics only)** |
| **Artifact Indexing & Case Evidence** | `post_execution_checks.json`, `initial_index_verification.json`, `report_revisions.json`, `evidence_precheck.json`, `cases.jsonl`, `case_coverage.json` | `post_execution_checks.json` flagged `PASS_WITH_STALE_INITIAL_INDEX` due to 3 Stage E report edits (`aggregate_metrics.csv`, `per_sequence_metrics.csv`, `cases.jsonl`); `initial_index_verification.json` (`11:00:11`) reconciled all `7,373` entries against the immutable initial snapshot (`0` errors). `evidence_precheck.json` checked `315` cited numeric tokens via local fallback (ARIS helper unresolved). `4` descriptive cases (`0` unchanged) use lexicographic sampling | **PASS (with stale-index sequence & sampling caveats)** |
| **MOT17 Official Evaluation** | `coverage.json`, `mot17_failure_summary.json`, `execution_terminal.json` | `0/26` official scored groups; user archived without rerun (`本轮就此归档，不补跑 MOT17`) | **INCOMPLETE / NOT_RUN** |
| **Independent Experiment Reproduction** | `checks.json`, `post_execution_checks.json`, `report_verification.json` | Neither training, inference, nor TrackEval was independently re-executed | **NOT_RUN** |

---

## 2. Detailed Audit Findings

### 2.1 Frozen Protocol, Revisions, and Terminal State
- **Protocol Integrity:** `manifests/protocols/s31_hybrid_motion_occ_mechanism_and_mot17_20261210.yaml` (`version: 2`), `protocol_runtime_v2.yaml`, and `protocol_snapshot.yaml` are byte-identical (`SHA-256: 565042ecce2ff56ca0bf6bddf2d7bc19635221eaae02ecab9b46a0c9b5de4310`).
- **Track 3 Amendment Scope:** `mot17_provenance_issue.json` blocked unreviewed use of `bytetrack_x_mot17.pth.tar` (full-MOT17 test detector) on `MOT17-val-half`. `track3_v2_authorization_lock.json` (`2026-12-10T23:12:38+08`, commit `7f5cb1d27b1198f1e21f3728be0370d49178ed1c`) recorded explicit user authorization for `bytetrack_ablation.pth.tar` with `COCO_ONLY_ZERO_MOT17_DETECTOR` (`yolox_x_coco.pth`, `6ad4cc40...`) as fallback, leaving Track 1/2 protocols, splits, losses, and budgets untouched.
- **Terminal State:** `execution_terminal.json` confirms `STOPPED_PARTIAL` at `2026-12-11T02:38:01.264955+08:00` when `s31_mot17.py execute` failed in `s31_mot17_worker.py head --lane transfer --target B1 --seed 13 --physical 1`. Because the user opted to archive S31 without rerunning MOT17, `local/s31_mot17_runtime_repair_v3/proposal.yaml` remains unexecuted and was not applied.

### 2.2 Split Hygiene, Provenance, and Calibration Boundaries
- **Dataset Splits & Disjointness:**
  - **DanceTrack:** `40` `dance_train` / `25` `dance_val` sequences (`0` sequence overlap).
  - **SportsMOT:** `45` `sports_train` / `45` `sports_val` sequences (`0` sequence overlap).
  - **DanceTrack `test35`:** `test35_submissions.json` confirms `status: NOT_TRIGGERED`, `uploaded: false`, `0/5` packages built.
  - **MOT17:** Official `MOT17.zip` (`SHA-256: 7b486bb2af5cfedbfabc020511ff933a3edbf12182ce4985eec1a210f20f9e06`) acquired after resumptive v2 download; 7 FRCNN sequences totaling `5,316` frames split contiguously per sequence into `2,657` `train-half` frames (`[1, floor(N/2)]`) and `2,659` `val-half` frames (`[floor(N/2)+1, N]`) with zero overlap (`mot17_runtime_lock.json`).
- **SAM2 & Detector Provenance:**
  - `scripts/s31_occ.py` reads archived S30 v2 `masks.npz` (`28x28` uint8 exclusive crops) with `sam2_calls: 0` and `gt_read: false` on detector boxes (`occ_only_target_audit.json` PASS on 5 diagnostic sequences: `17,339` boxes, unoccluded `9,910` mean `0.998537`, high-occlusion `2,620` mean `0.761906`, all finite).
  - MOT17 used primary `bytetrack_ablation.pth.tar` (`SHA-256: 26cb8d2808664e5068a4c812d53becbc948b47fd6eacf2b45db049ab40c48b1a`, strict CPU load `PASS` in `mot17_availability.json`); COCO fallback was not triggered.
- **Calibration Tail Boundaries & Console Discrepancy:**
  - DanceTrack (`train40[::8]`, 5 seqs) and SportsMOT (`train45[::9]`, 5 seqs) used `640` held-out training tail frames.
  - MOT17 calibrated on the last `15%` of all 7 `train-half` sequences = **`402` frames** (`mot17_0000` `[256,300]`, `mot17_0001` `[447,525]`, `mot17_0002` `[356,418]`, `mot17_0003` `[223,262]`, `mot17_0004` `[278,327]`, `mot17_0005` `[383,450]`, `mot17_0006` `[319,375]`).
  - `scripts/s26_trackers.py:824` hardcodes the console string `"Calibrated {arm} strictly on 640 train40 suffix frames."` (visible in `guards/s31_d_transfer_B1_s13_v1/stdout.log`). Raw calibration receipts (`mot17_heads/transfer/B1/seed13/plain/calibration/B1_PAFPN_RT/summary.json`, `actual_frames: 402`) and `mot17_failure_summary.json` correctly record `402` frames and disclose the legacy console string.

### 2.3 GPU 0/5 Exclusion, Environment Invariance, and Compute Accounting
- **GPU Isolation (`55/55` Launches):** Direct inspection of all `55` guard directories under `/media/imc/data/mot-data/runs/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/guards/` confirms `49 COMPLETED` and `6 FAILED` (MOT17 transfer wave), with **0** violations: every launch enforced `CUDA_DEVICE_ORDER=PCI_BUS_ID` and mapped `CUDA_VISIBLE_DEVICES` exclusively to verified UUIDs from physical GPUs `{1,2,3,4,6,7}` (`hardware_preflight.json`). Physical GPUs `0` and `5` never appeared in any launch record.
- **Compute & Disk Totals:**
  - Wall-clock: `3.853813467489 h` (`<= 8.0 h` budget; guard span `2026-12-10T22:52:23` to `2026-12-11T02:38:00` = `3.760426 h`). Note: the original 8h window (`2026-12-10 22:46:47` to `2026-12-11 06:46:47 +08`) is expired.
  - GPU-hours: exact sum of `gpu_seconds / 3600` across all 55 `result.json` files is **`14.168566638165 GPUh`**, matching `execution_terminal.json` (`<= 35.0 GPUh`).
  - Extra data disk: **`15,608,549,121` bytes (`14.536594 GiB` / `14.537 GiB`)**, matching `execution_terminal.json` (`<= 25.0 GiB`).
- **Base Environment:** `base_mot_environment_check.json` confirms `310` identical base package names/versions before and after execution, with S26 `python_deps` `PYTHONPATH` overlay disclosed separately.

### 2.4 Recomputed Metrics, Gates, Training Curves, and Post-Stop CPU Forensics
- **Official TrackEval & Seed Recomputations:**
  - `14,175 / 14,175` cells (`945` aggregate cells across `105` `COMPLETED` rows + `13,230` per-sequence cells across `1,470` `COMPLETED` rows) match raw `official/` `bundle.json` files (S31 + reused S30 baselines) with `0` mismatches.
  - `540 / 540` `seed_summary.csv` cells (`30` rows × 9 metrics × mean/sample SD) recomputed from `aggregate_metrics.csv` with `0` mismatches (`abs_tol=1e-12`).
  - `26` MOT17 aggregate rows (`6 PARTIAL`, `6 FAILED`, `14 NOT_RUN`) and `182` per-sequence rows have empty metric cells (`""`), never zeros.
- **Frozen Gate Outcomes (`decision.json`, `track2_decision.json`):**
  - **Track 1 (`Hybrid-OC`):** `track1_pass = false`, `test35_trigger = false`. Dance `val25` `B2_HYBRID_PAFPN_RT` 3-seed mean HOTA = `60.270590 ± 0.722408` (`< 60.40` FAIL; `+0.663263` vs `B2_PAFPN_RT_Y2` `< +0.80` FAIL, with seed 73 at `-0.808120`). Beats `B1_HYBRID_PAFPN_RT` by `+1.573326` (`>= +1.50` PASS) and beats `B0/B1` in `3/3` seeds (PASS); GPU 1 batch=1 decode-excluded FPS = `19.081 / 19.155 / 19.169` (`>= 17.0` PASS). On SportsMOT `val45`, `B2_HYBRID_PAFPN_RT` HOTA = `58.754385 ± 0.575670` (`-0.820730` vs `B2_Y2`, losing `3/3` seeds despite `AssA +1.177305`, due to `DetA -3.374418` and `FP +18,413.333`).
  - **Track 2 (`SAM2_OCC_ONLY`):** `mechanism_numerical_gate_pass = false`, `volleyball_bonus_pass = false`, `hybrid_occ_trigger = false`. Dance OCC vs Silhouette: `-0.538514` HOTA (`-0.741290` AssA); Sports OCC vs Silhouette: `+0.168876` HOTA (`+2.110472` AssA). OCC vs `B2_Y2`: `-1.025297` HOTA (Dance), `-0.462729` HOTA (Sports), `-0.338153` HOTA (Volleyball, `0/3` wins). Same-input `det_quality` (`quality_same_inputs.json`) was restored (`Dance: 0.783404 vs 0.339440`; `Sports: 0.954005 vs 0.386824`), falsifying the hypothesis that restoring `det_quality` scale alone recovers closed-loop HOTA/AssA.
- **Training Curves & Diagnostics:**
  - All `6` OCC fits (`356,482` trainable params, fixed epoch-6 checkpoints, no per-epoch validation curve) completed with `204,390 / 204,390` finite consecutive steps (`40,710 × 3` Dance + `27,420 × 3` Sports).
  - All `8` comparisons in `paired_video_diagnostics.json` and all `4` rows in `efficiency_frontier.csv` match raw sources.
  - All `90` Sports ROI digest receipts in `post_execution_checks.json` match S30 v2 `summary.json` SHA-256 digests (raw anonymous RAM bytes released on exit).
- **Post-Stop CPU Forensics (`poststop_cpu_forensics.json`):**
  - `s31_cpu_forensics.py` replayed the exact failure on CPU (`REPRODUCED` in `19.946447 s`, `853` steps, `0` GPUs, `0` optimizer steps, `0` tracking scores, `repair_applied: false`). At `MOT17-02-FRCNN` train frame `298` (`cfg=[0.55,0.35,0.30]`), `OC-SORT` Kalman real update after a 21-frame gap drove state area to `-896.176689` (`aspect=0.335902`), triggering `np.sqrt` `NaN` on frame `299`.
  - `scripts/s31_hybrid.py` remains untouched (`RuntimeError('Nonfinite Hybrid-OC Kalman prediction')` still present). Detached candidate check (`candidate_acceptance_v2.json`) verified `actual_invalid_retained: {original: 0, candidate: 0}` and bitwise-identical valid predictions on captured states only; runtime repair was not installed and GPU acceptance was `NOT_RUN`.

---

## 3. Disclosed Caveats & Methodological Boundaries

1. **Pre-Exposed Validation Benchmarks & Calibration Contamination:** DanceTrack `val25` and SportsMOT `val45` were previously exposed in S24–S30 (no new val tuning occurred in S31, but they are not unseen test sets). S27 Dance `seed13` retains its historical S26 non-strict calibration. Teacher GT prompts used to build archived `masks.npz` chunks can cross the `640`-frame train-tail calibration boundaries, so calibration tails are not independent of teacher target generation.
2. **Historical Upstream Detector Exposure:** DanceTrack PAFPN features came from S26's detector with historical full-MOT17 pretraining (`mot17_runtime_lock.json`); SportsMOT uses `CROSS_TRACKING_DETECTOR_TRANSFER` (S21 MOT17+CrowdHuman detector); MOT17 `bytetrack_ablation.pth.tar` provenance (`MOT17-train-half + CrowdHuman`) is documentary rather than cryptographically attested at frame level, and the MOT17 transfer lane calibrates on `402` MOT17 train-tail GT frames (calibrated transfer, not zero-label transfer).
3. **Non-Orthogonal Comparisons & Pseudo-Mask Scope:** `SAM2_OCC_ONLY` uses quantized `28×28` SAM2 pseudo-masks (not human depth/occlusion GT) and changes both full training target distributions and independently fitted heads/calibrations (`B1` has `356,353` vs `B2`'s `356,482` parameters). `PolicyTracker` already inherited native OC-SORT ORU (`update(None)`), so `Hybrid-OC` is a custom multi-cue bundle (`HMIoU + OCM + TCM + Stage-3 OCR`, with `B0_OCSORT_USEBYTE` using native emission vs `B0_KALMAN_MATCHED` using strict emission), not an isolated ORU ablation or an official `Hybrid-SORT` reproduction.
4. **Artifact Index & Case Sampling Deviations:** `post_execution_checks.json` recorded `PASS_WITH_STALE_INITIAL_INDEX` because `aggregate_metrics.csv`, `per_sequence_metrics.csv`, and `cases.jsonl` were amended during Stage E reporting (`report_revisions.json`); `initial_index_verification.json` subsequently reconciled all `7,373` entries against the immutable initial snapshot. `cases.jsonl` (`4` descriptive cases, `0` unchanged cases in `case_coverage.json`) used post-result lexicographic ordering instead of default hash ordering, and provides descriptive rollout excerpts rather than same-state evaluator-mapped action attribution.

---

## 4. Unexecuted Checks & Non-Claims

- **`independent_reproduction`: `NOT_RUN`** — No model training, detector/tracker inference, GPU benchmark profiling, or TrackEval scoring was re-executed during verification/audit.
- **Track 3 (`MOT17`) Official Evaluation: `NOT_RUN / INCOMPLETE`** — `0/26` official groups scored; `14` groups (in-domain fits + shared controls) never launched; `6` plain transfer trajectories are unscored engineering artifacts and cannot be used to infer MOT17 accuracy.
- **Detached Runtime Repair (`v3`) & GPU Repair Gate: `NOT_RUN`** — `proposal.yaml` (`s31_mot17_runtime_repair_v3_20261211`) is unapproved and unexecuted; `candidate_acceptance_v2.json` covers captured pure states only.
- **ARIS Canonical Evidence Helper: `UNRESOLVED / NOT_RUN`** — `evidence_precheck.json` fell back to a local existence check of `315` numeric tokens (supplemented by `post_execution_checks.json`'s `14,175`-cell exact check).
- **DanceTrack `test35` Submission: `NOT_TRIGGERED`** — Gate failed; `0` packages generated, `0` uploaded.
- **SportsMOT Raw Anonymous RAM Re-Verification: `UNAVAILABLE`** — Anonymous RAM ROI buffers were released when the controller exited; current verification relies on digest equality to S30 v2 receipts.

---

**Audit Sign-Off:** S31 (`s31_hybrid_motion_occ_mechanism_and_mot17_20261210`) is cleanly auditable as a **`STOPPED_PARTIAL`** record. All Tracks 1 & 2 negative-gate results, mechanism diagnostics, GPU `0/5` exclusions, and post-stop CPU root-cause forensics are verified and commit-ready under explicit disclosure of the incomplete MOT17 track and listed caveats.
