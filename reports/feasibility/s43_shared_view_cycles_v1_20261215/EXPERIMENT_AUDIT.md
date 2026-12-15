# Experiment Audit: `s43_shared_view_cycles_v1_20261215` (S43 Round 1 · Stage A `STOP_SUPPORT`)

- **Audit Target**: `reports/feasibility/s43_shared_view_cycles_v1_20261215/` and `/media/imc/data/mot-data/runs/s43_shared_view_cycles_v1_20261215/`
- **Protocol**: `manifests/protocols/s43_shared_view_cycles_v1_20261215.yaml` (`version: 1`, `round: 1`, `max_rounds: 2`, SHA-256 `c802abd9e2d61e36628885a52979340f93c1e1e67d77527b84ecb1d9859482fc`)
- **Task Contract**: `docs/a2a/S43_SHARED_VIEW_CYCLES_TASK.md` (SHA-256 `6f3b8bb5406e9c5d5bd90b7b49045d6c5f74cf722fe6c5fd35eabf96864ad069`)
- **Fixtures & Split**: `manifests/fixtures/s43_cycle_contract_v1.json` (`20b6740f...`), `manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml` (`dd0b7fef...`)
- **Audit Mode**: Independent read-only engineering/experiment audit (CPU-only; zero files modified; zero GPU probes).

---

## AUDIT VERDICT

**AUDIT VERDICT: `PASS_WITH_CAVEATS` (Stage A Engineering & Isolation Audit `PASS`; Stage A Opportunity Gate `FAIL` -> `STOP_SUPPORT`; Stages B/C/D Cleanly `NOT_RUN`)**

All Stage A provenance and upstream locks, `dev8` MK3 `8/8`-file (`78,531`-row) exact byte parity, solver (`7` fixtures + `300` random brute-force DP checks) & rendering (`224x112` `RAW/BOX/MASK/SHIFT`) unit/contract checks, `dancetrack0012` `81`-block `MOTION` truncation parity, repair-budget accounting (`2/2` compatibility retries preserved in `attempts/`), blind graph locking prior to any GT access, separate TrackEval scoring (`train32` `BASE` vs `WITNESS`), CSV export integrity (`max_abs_diff = 0.000e+00`, exact additive counts), and `artifacts.json` SHA-256 verification (`16/16` files + `EXPERIMENT_AUDIT.md` & `CLAIMS_FROM_RESULTS.md` = `18/18` final) pass independently.

On the frozen Stage A opportunity gate (`motion_train32`, `32` sequences, `34,231` frames), GT `WITNESS` (`HOTA = 82.483053`, `AssA = 75.391787`, `46` chosen cycles, `95` moved vertices) improves `BASE` (`HOTA = 81.272388`, `AssA = 73.091614`) by only **`+1.210666` HOTA** (`< +2.00`) and **`+2.300173` AssA** (`< +3.00`), with **`12/32`** strict sequence HOTA wins (`>= 8/32`), failing `2/3` required criteria and triggering the protocol's mandatory **`STOP_SUPPORT`** prior to Stage B GPU feature extraction, Stage C (`48` calibration arms), and Stage D (`14` `dev8` arms + `dev8` GT access).

---

## 1. Provenance Locks, Asset Integrity & TrackEval Lock (`evidence/stage_a_lock.json`)

| Check Item | Protocol Lock / Expectation | Independent Audit Observation | Status |
| --- | --- | --- | --- |
| Split Manifest | `manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml` = `dd0b7fefd353532e04fb36206c7a1cf624cc661054b198653173f23e320926ff` | Verified exact SHA-256 on disk; `train32` (`32` seqs, `34,231` frames) and `dev8` (`8` seqs, `7,565` frames) preserved in manifest order. | **PASS** |
| Cycle Contract Fixture | `manifests/fixtures/s43_cycle_contract_v1.json` = `20b6740fae4b9ad7dc846f6bd2ee561110c8ec971e55056c97e4db5c83427c47` | Verified exact SHA-256 on disk. | **PASS** |
| S42 Inherited Locks | `s42_stage_b_resume_004_v1_1_20261215/evidence/stage_r2_prediction_lock.json` (`b0c3b4a2...`), `.../artifacts.json` (`9a3d884e...`), `scripts/s42_decoders.py` (`1c7fd937...`), `scripts/s42_common.py` (`0f2e1c56...`), `scripts/s42_score_helper.py` (`ce8092ba...`) | Verified exact SHA-256 matches on disk for all `5` S42 locked files. | **PASS** |
| S35 & S33 Locks | `s35_rev2b_ca_bisam_full_overnight_20261212/runtime_lock.json` (`7abfb0fc...`), `s33_vg_fsca_fast_slow_and_fdta_sota_20261211/hardware_preflight.json` (`692bf370...`) | Verified exact SHA-256 matches on disk. | **PASS** |
| S40 Fit & `clamped_alpha` | `runs/s40_m3_output_controls_v1_20261215/fit_summary.json` = `71a3abb1...`; `clamped_alpha = 0.9076528040395438` | Verified exact SHA-256 (`71a3abb1...`) and exact float equality `0.9076528040395438`. | **PASS** |
| Local DINOv2 Weight | `weights/dinov2/dinov2_vitb14_reg4_pretrain.pth`: `346,393,545` B, SHA-256 `73182a08...` | Verified exact size (`346393545` B) and SHA-256 (`73182a08...`); `stage_a_lock.json` records CPU hub load (`86,583,552` params) with `cuda_visible_devices: ""`. | **PASS** |
| TrackEval Commit Lock | Pinned `MOTIP` TrackEval (`third_party/MOTIP/TrackEval`), commit & dirty state logged | Verified `MOTIP` repo HEAD = `ffc0e905ac196a603027eca8d18fb0dff48c8bcc`; `dirty_diff_sha256: e3b0c442...` (`0` tracked changes). | **PASS** |
| Protocol & Task Locks | `stage_a_lock.json` locks `protocol_sha256` & `task_sha256` | Verified exact matches: `c802abd9...` (protocol) and `6f3b8bb5...` (task). | **PASS** |

---

## 2. `dev8` MK3 Exact Byte-for-Byte Parity (`8/8` Files, `78,531` Rows)

Verified `scripts/s43_mk3.py` replays MK3 (`threshold=0.35`, `W=60`, `(frame, out_tid)` sort, first-row deduplication, immutable `(seq, frame, S0_tid)` source keys) and checks every sequence against `S42_004_MK3_DIR` and `stage_r2_prediction_lock.json`. Independent verification confirms `8/8` SHA-256 matches (`78,531` rows total): `dancetrack0012` (`12,390`), `0020` (`18,419`), `0024` (`4,525`), `0033` (`6,069`), `0037` (`8,250`), `0044` (`13,735`), `0053` (`5,961`), `0086` (`9,182`).

---

## 3. Unit, Contract & Truncation Verification

Independently re-executed `run_solver_unit_tests()` and `run_rendering_and_feature_unit_tests()` under `CUDA_VISIBLE_DEVICES=''`:
- **Solver (`run_solver_unit_tests`)**: `7/7` fixtures + `300/300` random `k=2,3,4` (`random.Random(73)`) brute-force `3^(2k)` cross-checks + tie-breaking & `COUNT` knapsack DP = **`PASS`**.
- **Rendering (`run_rendering_and_feature_unit_tests`)**: `224x112` `grid_sample(..., align_corners=False)` (`RAW/BOX/MASK/SHIFT`), protected `50% x 70%` core, equal erasure count in `SHIFT` (`17,484` inside, `6,256` erased), empty-mask degeneracy, zero-norm vectors, `MOTION` ticks = **`PASS`**.
- **Graph, Bijection & Truncation**: `SYNTH_BIJ` swap+restore, `SYNTH_BIG` `>8`-vertex skip, `SYNTH_K34` dual `3`-cycle orientations & out-of-order edge determinism, and `dancetrack0012` `81`-block `MOTION` causal truncation parity = **`PASS`**.

---

## 4. Repair Budget, Attempt Preservation & Resource Compliance

- **Attempts & Repair Budget (`2/2`)**: `attempt_001_failed_stage_a` (`task-2979.log`: `SYNTH_BIG` empty-block test bug) and `attempt_002_failed_stage_a` (`task-2986.log`: `NameError: DATA`) preserved in `attempts/`; `attempt_003_stage_a_pass_eng_stop_support` (`STOP_SUPPORT`) completed without modifying scientific logic.
- **Stage A Compute & Isolation**: `111.205s <= 3.0h`, `max_rss_mib = 1141.312 <= 32 GiB`, `run_disk_bytes = 132,637,755 B (0.1235 GiB) <= 2 GiB`, `gpu_hours = 0.0`, `gpu_probed = false`, GPU `0/5` untouched.

---

## 5. Blind Graph Freeze, Stage A Opportunity Gate & Clean Skip of Stages B/C/D

- **Blind Graph Freeze (`evidence/stage_a_lock.json`)**: `train32_crop_requests.json` (`40,176` rows), `dev8_crop_requests.json` (`8,922` rows), and `candidate_graphs.pt` SHA-256 locked BEFORE `stage_a_export_train32_gt`.
- **Stage A Opportunity Gate (`motion_train32`)**: `BASE = 81.272388 HOTA / 73.091614 AssA`, `WITNESS = 82.483053 HOTA / 75.391787 AssA` (`46` chosen cycles / `95` moved vertices): `delta_HOTA = +1.210666 (< +2.00 FAIL)`, `delta_AssA = +2.300173 (< +3.00 FAIL)`, `12/32 >= 8 PASS` -> **`STOP_SUPPORT`**.
- **Stages B, C, D**: Completely **`NOT_RUN`** (`0` GPU usage, `0` `dev8` GT reads, `0` `dev8` predictions).

---

## 6. CSV Export Integrity, `artifacts.json` & Disclosed Caveats

- `aggregate_metrics.csv` (`2` `train32` rows + `14` `NOT_RUN` `dev8` rows) and `per_sequence_metrics.csv` (`64` `train32` rows) match `stage_a/train32_{base,witness}_scores.json` (`max_abs_diff = 0.000e+00`, exact additive counts).
- **`independent_reproduction: NOT_RUN`**. Caveats: untracked `scripts/s43_*.py` hashed in `evidence/source_hashes.json` (`git_dirty.diff` = `0` B); `SYNTH_K34` explicitly checks dual `k=3` orientations (`k=4` covered in `k4_4` + `100` random `k=4` tests); `STOP_SUPPORT` is scoped to 15f MK3 persistent-ID cycles (`<=8` comp) and does not prove impossibility for other recovery routes.
