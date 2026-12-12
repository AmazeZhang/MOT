# S33 Independent Read-Only Experiment Audit

**Protocol / Run ID:** `s33_vg_fsca_fast_slow_and_fdta_sota_20261211`  
**Audited Run Directory:** `/media/imc/data/mot-data/runs/s33_vg_fsca_fast_slow_and_fdta_sota_20261211`  
**Audited Report Directory:** `reports/feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211`  
**Audit Verdict:** **`WARN`**

> **Verdict Rationale:** All protocol, GPU `0`/`5` exclusion, base environment invariance, zero-leakage split, and TrackEval raw-CSV parity checks **PASSED** on raw disk artifacts; however, **`WARN`** is issued because: (1) both primary innovation gates failed (`part_a_pass: false`, `part_b1_pass: false`); (2) `val25` SAM 2.1 Large trigger rates drifted far above the protocol `<= 15%` cap from train calibration (`A1`: `12.066% -> 24.224%`, `A2`: `11.600% -> 22.754%`, `B3`: `11.500% -> 48.518%`); (3) Part A calibration required engineering retries and an archived overbudget attempt (`s33_a1_part_a_cal*`); and (4) `independent_reproduction: NOT_RUN` (`false`).

---

## 1. Protocol Parity & Terminal Run State

- **Protocol Snapshot Parity:** Exact byte-for-byte (`15,552 B`) and SHA-256 match (`bbcb61f0c4efca6ea977dfbe5140851911cc9cc04516436bfdbd76536602810a`) across all three copies:
  - `manifests/protocols/s33_vg_fsca_fast_slow_and_fdta_sota_20261211.yaml`
  - `reports/feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/protocol_snapshot.yaml`
  - `/media/imc/data/mot-data/runs/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/protocol_snapshot.yaml`
- **Terminal State (`execution_terminal.json` / `status.json`):**
  - `status`: `COMPLETED` (`stage: COMPLETED`, at `2026-12-12T01:31:09.875220+08:00` / `01:31:10.303111+08:00`)
  - `part_a_smoke_pass`: `true`
  - `part_b1_split_case`: `CASE_1_CLEAN_DANCETRACK_VAL25`
  - `part_a_pass`: `false`
  - `part_b1_pass`: `false`
  - `resources`: `wall_hours = 6.815312h` (limit `10.0h`), `gpu_hours = 8.480607h` (limit `45.0h`), run-dir `used_bytes = 133,341,638 B` (total extra disk including `env_fdta`, `third_party/FDTA`, `weights/fdta`, and `run_dir` reported in `report_verification.json` as `7,791,837,967 B` = `7.257 GiB`, within `30.0 GiB` limit).

---

## 2. GPU 0/5 Exclusion, UUID Safety, Compute & Retry Disclosure

- **Hardware Preflight (`hardware_preflight.json`):** `allowed = [1, 2, 3, 4, 6, 7]`, `forbidden = [0, 5]`, `boot_id = 660f2f27-7b01-4e92-b2e5-7cf5a0f717fe`, all 6 allowed RTX 4090 D GPUs idle (`18 MiB` used, `0%` util, `compute_apps = []`) before launch.
- **Guard Directory Audit (`guards/*/launch.json` & `result.json`):**
  - **61 / 61** guard directories verified on disk.
  - Physical GPUs touched: **`[1, 2, 3, 4, 6, 7]`** (`0` touches of physical GPU `0` or `5`).
  - `CUDA_DEVICE_ORDER`: **`PCI_BUS_ID`** on `61 / 61` launches.
  - `CUDA_VISIBLE_DEVICES`: **`0` UUID mismatches** across `61 / 61` launches against the protocol six-GPU UUID table (`1: GPU-767ac2de...`, `2: GPU-b8d12ea9...`, `3: GPU-120d2ed1...`, `4: GPU-ba5ab136...`, `6: GPU-0d86baf6...`, `7: GPU-b6a16d76...`).
  - **Compute Totals:** Sum across all 61 guards: `elapsed_seconds = 30,530.186 s` (`8.4806 h`), `gpu_seconds = 30,530.186 s` (`8.4806 h`, matching `execution_terminal.json`).
- **Disclosed Prior Failed / Overbudget Attempts (Preserved on Disk):**
  - `s33_a1_part_a_cal`: `FAILED` (`exit_code = 1`, `24.14 s`) — `TypeError: 'float' object is not subscriptable` in `FastSlowB2Tracker.__init__` (`controller_failure.json` / `stdout.log`).
  - `s33_a1_part_a_cal_r1`: `FAILED` (`exit_code = 1`, `24.13 s`) — `ValueError: operands could not be broadcast together with shapes (7,) (4,)` in `_local_conflict_signals`.
  - `s33_a1_part_a_cal_r2`: `COMPLETED` (`exit_code = 0`, `3,716.70 s`) — selected overbudget thresholds (`A1 = 15.45%`, `A2 = 24.18%` on train); preserved as `part_a/calibration_overbudget_r2.json` and `a1_smoke_overbudget_r2/`.
  - `s33_a1_part_a_cal_r3`: `FAILED` (`exit_code = 1`, `144.82 s`) — `RuntimeError: No calibration candidate met budget <= 0.05: min was 0.0768`.
  - `s33_a1_part_a_cal_r4`: `COMPLETED` (`exit_code = 0`, `809.02 s`) — authoritative Part A `train40[::8]` calibration (`A1 = 12.07%`, `A2 = 11.60%`, `delta_arb = 0.15`).
  - The remaining `56` guards (`a0`, `a1_smoke`, `a1_fdta_audit`, `part_a`, `part_b1`, and GPU 1 profiles) all exited `COMPLETED` with `exit_code = 0`.

---

## 3. Base Environment Invariance & Asset Isolation

- **Base `mot-det` Environment (`base_mot_environment_before.json` vs `base_mot_environment_after.json`):**
  - Exact equality verified for `python` interpreter and `packages` dictionary (`310` packages before == `310` packages after; only the `at` capture timestamp differs between files).
- **Isolated Environments:**
  - `/media/imc/data/mot-data/envs/fdta` exists with `bin/python` -> `/media/imc/data/mot-data/envs/fdta/bin/python3.11` (`torch 2.4.0+cu124`, `numpy 1.26.4` per `runtime_lock.json`).
  - `/media/imc/data/mot-data/envs/sam2` exists with `bin/python` -> `cpython-3.11.15-linux-x86_64-gnu/bin/python3.11` (`torch 2.5.1+cu121` per `runtime_lock.json`).
- **Frozen Weights Verified on Disk:**
  - `sam2.1_hiera_large.pt`: `898,083,611 B`, SHA-256 `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318` (exact protocol match).
  - `DanceTrack.pth`: `789,476,548 B`, SHA-256 `8fed9a07ab281e1cc733aa3d89a5f22c06ad3985ae5be35ba184ca1ca8bc56c9` (exact byte match; `strict_reload_verified: true`, `start_epoch: 11, global_step: 111749`).
  - `SportsMOT.pth`: `789,508,422 B`, SHA-256 `fd3769f4485ff77120d8fff84c09609437a925e1ce204b2982035be39641104a` (exact byte match; `strict_reload_verified: true`, `start_epoch: 10, global_step: 64800`).

---

## 4. Leakage, Calibration & Ground-Truth Boundaries

- **Zero `val25` Hyperparameter Tuning (`scripts/s33_part_a.py`, `scripts/s33_fdta.py`, `part_a_calibration.json`, `part_b1_calibration.json`):**
  - Part A `calibrate()` reads exclusively `train40[::8]` (`dancetrack0001`, `dancetrack0023`, `dancetrack0044`, `dancetrack0061`, `dancetrack0080`; `5,793` frames) and records `val25_read: false`. Selected: `A1 tau_m = 0.008` (`12.066%`), `A2 tau_vis = 0.45, tau_m_vis = 0.01, tau_iou = 0.2, delta_arb = 0.15` (`11.600%`).
  - Part B1 `calibrate_fdta()` reads exclusively the first `400` frames of the same `5` DanceTrack `train` sequences (`2,000` frames total) and records `val_read: false`. Selected: `B2 (tau_ov=0.55, tau_det_clean=0.65, tau_re=0.84)`, `B3 (tau_iov_sam=0.4, tau_m_fdta=0.08, delta_arb=0.2)` (`11.500%` train invoked fraction).
  - Note on live `val25` generalization: strictly holding train-calibrated thresholds fixed caused substantial trigger-rate drift on unseen `val25` (`A1`: `24.224%`, `A2`: `22.754%`, `B3`: `48.518%`), violating the `<= 15%` cap without post-hoc tuning.
- **Mandatory Zero-Leakage Split Audit (`part_b1_split_decision.json`):**
  - Official `DanceTrack.pth` (`B0_FDTA_ORIG`) scored **`64.638019 HOTA`** (`55.763865 AssA`, `75.275916 DetA`) on DanceTrack `val25`, within the protocol's clean train-only window `[63.0, 74.5]`. Classified as `CASE_1_CLEAN_DANCETRACK_VAL25` (`leakage_flag: CLEAN_TRAIN_ONLY`, `claim_dancetrack_val25_as_unseen: true`).
- **Strictly Causal SAM 2.1 Arbitration & Prefix Parity (`scripts/s33_arbitrator.py`, `scripts/s33_sam2_worker.py`):**
  - `CausalFrameStore` restricts frame indexing to `[t_pre, t_cur]` (`t_cur - t_pre + 1 <= 20`) and `Sam2LocalWindowArbitrator` reads only causal `self.history` strictly `< t_cur`.
  - **200-frame physical truncation parity receipts:** Verified present and exact on **`dancetrack0004`** (`min(val25)`) across all `8` `val25` branch/arm runs (`a1_fdta_audit/B0`, `part_a/{A0,A1,A2}`, `part_b1/{B0,B1,B2,B3}`).
- **Rollout GT Isolation:**
  - Verified **`200`** main `val25` rollout receipt JSONs (`a1_fdta_audit/B0`: `25`, `part_a/{A0,A1,A2}`: `75`, `part_b1/{B0,B1,B2,B3}`: `100`, where `part_b1/B0_FDTA_ORIG` matches `a1_fdta_audit/B0_FDTA_ORIG` `25/25` by SHA-256, yielding **`175`** unique condition-sequence rollouts across the 7 distinct conditions). **`0` violations** (`gt_read: false` on `175 / 175` unique and `200 / 200` total main receipts, plus `a1_smoke` receipts).

---

## 5. Raw TrackEval CSV Parity & Conditional Branches

- **Raw TrackEval CSV Parity (`official/{part_a,a1_fdta_audit,part_b1}/official/*/pedestrian_detailed.csv`):**
  - `aggregate_metrics.csv` (`8` rows) and `per_sequence_metrics.csv` (`200` rows) matched against raw TrackEval `pedestrian_detailed.csv` across all **`1,872`** metric cells (`(8 + 200) × 9` metrics: `HOTA`, `AssA`, `DetA`, `IDF1`, `MOTA`, `IDSW`, `FP`, `FN`, `Frag`).
  - Maximum absolute numerical discrepancy: **`2.9658508253760374e-06`** (TrackEval CSV float serialization precision); **`0` mismatches** (`> 1e-4`).
- **Conditional Branches Confirmed `NOT_TRIGGERED` / Un-uploaded:**
  - Part A `5% / 10%` Pareto sweep (`pareto_sweep_executed: false`, `part_a_pareto.csv` contains only the `3` base arms `A0/A1/A2`, `part_a/trackers` has only `{A0_B2_PAFPN_RT_FAST, A1_SMP_MARGIN_ONLY_CTRL, A2_B2_VG_FSCA_SAM2L}`).
  - Part B1 `B3_CTRL_FDTA_MARGIN_SAM2L` (`b3_ctrl_executed: false`, `part_b1/trackers` has only `{B0_FDTA_ORIG, B1_FDTA_HUNGARIAN_CTRL, B2_FDTA_VG_HYGIENE, B3_FDTA_VG_FSCA_SAM2L}`).
  - DanceTrack `test35` CodaBench packaging (`test35_submissions.json`: `status: "NOT_TRIGGERED"`, `uploaded: false`, `packages: []`; `/media/imc/data/mot-data/submissions/s33` does not exist).

---

## 6. Explicit Limitations & Reproduction Status

1. **`independent_reproduction: NOT_RUN`** (`report_verification.json`: `independent_reproduction: false`): All checks verify artifact consistency, raw TrackEval CSV parity, guard logs, and environment invariance on the primary run outputs without re-executing inference from scratch.
2. **Negative Innovation Outcomes:** Neither Part A (`A2 = 60.145807` vs `A0 = 60.246217 HOTA`, `-0.100410`) nor Part B1 (`B2 = 63.094282`, `B3 = 63.012350` vs `B0 = 64.638019` and `B1 = 64.918709 HOTA`) met protocol promotion gates; simple upstream assignment control `B1_FDTA_HUNGARIAN_CTRL` outperformed both `B0` and the proposed plugins (`+0.280690 HOTA`, `-163 IDSW`).
3. **Train-to-Val Trigger Calibration Drift:** Strictly train-calibrated margin/visibility thresholds did not transfer within the `<= 15%` frame budget to unseen `val25` (`22.75%–48.52%`).
4. **Cross-Benchmark Confirmation:** Secondary SportsMOT `val45` confirmation was not run because Case 1 DanceTrack `val25` Part B1 failed its primary gate.
