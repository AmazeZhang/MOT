# Experiment Integrity Audit: S32 (`s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211`)

- **Audit Verdict:** **`WARN`** *(Partial execution — **Part 1 (`MOT17-val-half` pure `B1/B2` closure): `PASS` / ACCEPTED**; **Part 2 (`TripleJoy/SAM2MOT` + fast-slow SOTA): `BLOCKED_UNAVAILABLE_SAM2MOT_CODE`**, cleanly halted without fabrication or unauthorized fallback)*
- **Auditor Mode:** Independent read-only verification directly against raw disk artifacts, `pedestrian_detailed.csv`, `steps.jsonl`, `receipt.json`, `guards/*`, git checkout, and binary SHA-256 digests (`independent_reproduction: NOT_RUN`).
- **Protocol & Run ID:** `s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211` (`version: 1`, SHA-256 `69c76cb0b5452efca8ddd7f0804a78139dc9800d7bb3b5991ac353e35a2763ac`, exact byte parity across repo `manifests/protocols/`, `REPORT/protocol_snapshot.yaml`, and `RUN/protocol_snapshot.yaml`).

---

## 1. Summary Audit Matrix

| Audit Domain | Check | Status | Direct Raw Evidence |
| :--- | :--- | :--- | :--- |
| **Protocol & Terminal State** | Frozen protocol parity & terminal record | **PASS** | `protocol_snapshot.yaml` == repo YAML (`69c76cb0...`); `execution_terminal.json` parity verified (`PARTIAL_PART1_COMPLETED_PART2_BLOCKED`) |
| **Part 1 Detector Hygiene** | `bytetrack_x_mot17.pth.tar` excluded; `bytetrack_ablation.pth.tar` verified | **PASS** | `bytetrack_ablation.pth.tar` SHA-256 `26cb8d2808664e5068a4c812d53becbc948b47fd6eacf2b45db049ab40c48b1a` verified on disk; `bytetrack_x_mot17.pth.tar` untouched |
| **Part 1 Split Hygiene** | `MOT17-train-half` (`2,657` frames) vs `MOT17-val-half` (`2,659` frames) zero overlap | **PASS** | All 7 FRCNN sequences verified on disk (`img1/*.jpg`, `source_frames`): `0` overlapping frames (`[1..N_tr]` vs `[N_tr+1..N]`) |
| **Part 1 Fit / Calibration Isolation** | 6-epoch in-domain fit excludes 402-frame calibration tail & `val-half` | **PASS** | `Mot17Dataset` samples `1,087` pairs/epoch (`f < cal_start`) × `6` = `6,522` samples; `402` tail frames isolated in `train40_calibration_suffixes` |
| **Part 1 Tracker & Causality** | `Hybrid-OC` excluded; `gt_read: false`; 200-frame prefix checks | **PASS** | All `14/14` `receipt.json`s show `COMPLETED`, `hybrid_oc_used: false`, `gt_read: false`, `prefix.status: PASS` (`frames: 200`), `7` sequences |
| **GPU 0/5 & UUID Safety** | `0` touches of GPU `0`/`5`; verified `{1,2,3,4,6,7}` UUIDs | **PASS** | `14/14` guard dirs (`launch.json` + `result.json`) verified on `PCI_BUS_ID` UUIDs for `{1,2,3,4,6,7}`; `0` touches of GPU `0` or `5` |
| **Base Env & Predecessors** | Base MOT env invariance & S26–S31 immutability | **PASS** | `base_mot_environment_before.json == after.json` (`310` packages); `0` entries modified in `s26`, `s27`, `s30`, `s31` after S32 preflight (`s28`/`s29` absent) |
| **Compute & Disk Accounting** | Guard `gpu_seconds`, wall clock, extra disk vs protocol caps | **PASS** | Summed `3,699.041718s` = `1.027512 GPUh` (`<= 45.0`); `0.265660h` wall (`<= 10.0`); `1,858,511,568 B` (`1.7309 GiB <= 30.0 GiB`) |
| **Metric & Artifact Parity** | Raw TrackEval CSVs, report CSVs, `steps.jsonl`, `artifacts.json` | **PASS** | `1,008/1,008` completed cells match raw `pedestrian_detailed.csv` (`max diff 2.97e-06`); `390/390` artifacts match bytes & SHA-256 |
| **Part 2 SAM2MOT Blocker** | Upstream code inspection & non-fabrication enforcement | **BLOCKED_NOT_RUN** | `TripleJoy/SAM2MOT` @ `7bdae12c1ba27f5cb2d2ea069dda2d53a2d0247f` has `0` `.py` files; all 5 Part 2 rows blank (`BLOCKED_NOT_RUN`); `test35` `NOT_TRIGGERED` |
| **Independent Reproduction** | Independent re-execution of training/tracking | **NOT_RUN** | Not authorized or performed (`report_verification.json`: `independent_reproduction: false`) |

---

## 2. Part 1 Provenance, Split Hygiene, Leakage Boundaries, & Hybrid-OC Exclusion

1. **Detector Provenance & Exclusion:**
   - Directly verified `/media/imc/data/mot-data/runs/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/acquisition/ablation_candidate/bytetrack_ablation.pth.tar` on disk: SHA-256 **`26cb8d2808664e5068a4c812d53becbc948b47fd6eacf2b45db049ab40c48b1a`** matches `preflight.json` and `part1_decision.json`.
   - `bytetrack_x_mot17.pth.tar` exists only in `/media/imc/data/mot-data/weights/yolox/` and is explicitly blocked in `s32_preflight.py` and absent from `mot17_runtime_lock.json` and all S32 feature/tracking receipts.
   - **Disclosure:** `bytetrack_ablation.pth.tar`'s training coverage (`MOT17-train-half + CrowdHuman`, zero `MOT17-val-half` overlap) rests on upstream ByteTrack model-zoo documentation, not an independently signed image-list manifest.

2. **Half-Split Zero-Overlap Verification (7 FRCNN Sequences):**
   - Verified directly against `img1/*.jpg` counts and `source_frames` under `/media/imc/data/mot-data/runs/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/mot17_split/{train,val}/`:
     - `MOT17-02-FRCNN`: train `300` `[1, 300]`, val `300` `[301, 600]` (`0` overlap)
     - `MOT17-04-FRCNN`: train `525` `[1, 525]`, val `525` `[526, 1050]` (`0` overlap)
     - `MOT17-05-FRCNN`: train `418` `[1, 418]`, val `419` `[419, 837]` (`0` overlap)
     - `MOT17-09-FRCNN`: train `262` `[1, 262]`, val `263` `[263, 525]` (`0` overlap)
     - `MOT17-10-FRCNN`: train `327` `[1, 327]`, val `327` `[328, 654]` (`0` overlap)
     - `MOT17-11-FRCNN`: train `450` `[1, 450]`, val `450` `[451, 900]` (`0` overlap)
     - `MOT17-13-FRCNN`: train `375` `[1, 375]`, val `375` `[376, 750]` (`0` overlap)
   - Totals: **`2,657` train-half frames** and **`2,659` val-half frames** (`0` overlapping frames).

3. **In-Domain Training & 402-Frame Calibration Boundary:**
   - In `s32_mot17_worker.py`, `Mot17Dataset` restricts training pairs to `range(13, end + 1, 2)` where `end = cal_start - 1`. Recomputing directly from S31 `mot17_features/train/*/index.npz` and `input_inventory.json` yields **`1,087` pairs/epoch × `6` epochs = `6,522` samples**, matching `summary.json` (`steps: 2178`, `samples: 6522`, `epochs: 6`) across all 6 in-domain runs (`B1` & `Y2` × seeds `13, 37, 73`).
   - Every `calibration/*/summary.json` across all 12 head runs (`6` transfer + `6` indomain) confirms `actual_frames = 402` (last 15% of `MOT17-train-half`), zero `val-half` tuning, and fixed epoch-6 checkpoint selection.
   - **Console-Log Caveat (Verified):** All 12 head `guards/*/stdout.log` files contain `"Calibrated ... strictly on 640 train40 suffix frames."` emitted by `s26_trackers.calibrate`. Code inspection (`s32_mot17_worker.py:82-92`) and `train40_calibration_suffixes` confirm `402` MOT17 train-tail frames were actually evaluated; every `calibration/*/summary.json` explicitly overrides this via `actual_frames: 402` and `console_note`.
   - **Transfer Provenance Disclosure:** Transfer runs reuse S27/S26 DanceTrack weights (`356,353` params `B1`; `356,482` params `B2`) whose underlying S26 Dance YOLOX-X PAFPN backbone had historical upstream MOT17 pretraining, and calibrate thresholds on the `402` MOT17-train-half tail frames (*calibrated transfer*, not zero-label transfer). The in-domain lane uses clean `bytetrack_ablation` features only.

4. **Hybrid-OC Exclusion, `gt_read: false`, & Prefix Causality:**
   - `scripts/s32_*.py` contains zero `Hybrid-OC` imports or tracker invocations (only metadata/assertions setting `hybrid_oc_used=False`).
   - All **`14/14`** `receipt.json` files (`2` controls under `RUN/mot17_controls/`, `12` heads under `RUN/mot17_heads/{transfer,indomain}/{B1,Y2}/seed{13,37,73}/plain/`) record `status: "COMPLETED"`, `hybrid_oc_used: false`, `gt_read: false`, `7` val sequences, and `prefix: {status: "PASS", sequence: "MOT17-02-FRCNN", frames: 200}`.

---

## 3. GPU 0/5 Exclusion, Environment Invariance, & Compute Accounting

1. **Guards Inspection (`14` total directories under `RUN/guards/`):**
   - `s32_a1_mot17_controls_v1` (GPU `1`, `elapsed=15.134s`, `gpu_seconds=15.134s`, `status=FAILED`, `exit_code=1`): failed on `KeyError: 'height'` at `s23_track.py:168` during the 200-frame prefix check (`dict(frames=200)` lacked `height`/`width`). Preserved in `guards/` without overwrite.
   - `s32_a1_mot17_controls_v2` (GPU `1`, `elapsed=36.555s`, `gpu_seconds=36.555s`, `status=COMPLETED`, `exit_code=0`): fixed with `dict(meta[seq0], frames=200)`.
   - `6` transfer head launches (`s32_a1_transfer_{B1,Y2}_s{13,37,73}_v1`) on physical GPUs `[1, 2, 3, 4, 6, 7]` (`203.223s`–`208.459s` each, all `COMPLETED`, `exit_code=0`).
   - `6` in-domain head launches (`s32_a1_indomain_{B1,Y2}_s{13,37,73}_v1`) on physical GPUs `[1, 2, 3, 4, 6, 7]` (`379.495s`–`434.083s` each, all `COMPLETED`, `exit_code=0`).
   - Every `launch.json` records `CUDA_DEVICE_ORDER="PCI_BUS_ID"` and exact single-GPU `CUDA_VISIBLE_DEVICES` UUIDs from `{1,2,3,4,6,7}`. **`0` touches of physical GPU `0` or GPU `5`.**
   - Recomputed compute sum across all 14 guards (including failed `v1`): **`3,699.041718 gpu_seconds / 3600 = 1.0275115882025825 GPUh`** (exact `0.0` difference vs `execution_terminal.json`). Wall hours `0.265660h` (`<= 10.0h`), disk `1,858,511,568 B` = `1.7309 GiB` (`<= 30.0 GiB`).

2. **Environment & Predecessor Immutability:**
   - `base_mot_environment_before.json` == `base_mot_environment_after.json` (both RUN and REPORT copies): exact match across all **`310`** Python packages.
   - Predecessor run directories `s26`, `s27`, `s30`, `s31` all have **`0`** entries modified after `s32` preflight (`s28` and `s29` do not exist under `/media/imc/data/mot-data/runs/`).

---

## 4. Exact Arithmetic & Artifact Reconciliation

- **TrackEval & Report CSV Parity (`1,008` Completed Cells):**
  - Directly verified all `14` raw `RUN/official/mot17/official/*/pedestrian_detailed.csv` files against `RUN/official/mot17/bundle.json`, `aggregate_metrics.csv` (`19` rows: `14 COMPLETED`, `5 BLOCKED_NOT_RUN`), and `per_sequence_metrics.csv` (`223` rows: `98 COMPLETED`, `125 BLOCKED_NOT_RUN`).
  - All **`1,008`** completed cells (`(14 + 98) × 9` metrics) match `bundle.json` identically and match raw `pedestrian_detailed.csv` (`HOTA___AUC*100`, `AssA___AUC*100`, `DetA___AUC*100`, `IDF1*100`, `MOTA*100`, `IDSW`, `CLR_FP`, `CLR_FN`, `Frag`) within `max diff = 2.97e-06` (float32/JSON serialization precision). All `BLOCKED_NOT_RUN` metric cells are empty strings (`""`).
- **`seed_summary.csv` & `part1_decision.json`:**
  - All `6` rows × `9` metrics (`mean` and `sample_std`) match exact recomputation from `bundle.json` (`< 1e-12`).
  - Transfer `B2 - B1` mean deltas: HOTA **`+0.185448`** (per-seed `[+0.671434, -0.454634, +0.339544]`, gate `mean > 0 = True`), AssA `+0.283990`, IDF1 `+0.225057`, IDSW `+7.333`, wins `5/7` sequences (`best: MOT17-11-FRCNN +2.551`, `worst: MOT17-04-FRCNN -0.340`).
  - In-domain `B2 - B1` mean deltas: HOTA **`+0.391380`** (per-seed `[+0.437814, +0.272524, +0.463802]`, all 3 seeds positive, gate `mean > 0 = True`), AssA `+0.735319`, IDF1 `+0.494399`, IDSW `+1.333`, wins `6/7` sequences (`best: MOT17-11-FRCNN +1.759`, `worst: MOT17-09-FRCNN -0.361`).
- **`three_benchmark_summary.csv`:**
  - All `16` rows × `6` metrics (`mean` and `std`) match `< 1e-12` against `S30/official/dance/bundle.json` (also cross-checked identically against `S27/official/stage_b/bundle.json`), `S30/official/sports/bundle.json`, and S32 `official/mot17/bundle.json`.
- **`learning_curves.csv` & `checkpoint_selection.json`:**
  - All `6` in-domain `steps.jsonl` files (`2,178` steps each) verified: `finite_all = true`, `138` sampled curve rows (`23 × 6`) match raw `steps.jsonl` (`< 1e-12`), and all `final.pt` + `steps.jsonl` SHA-256 hashes match disk.
- **`artifacts.json` Reconciliation:**
  - All **`390`** indexed files (`30` Git + `360` server) exist on disk with 100% matching byte sizes and SHA-256 digests.

---

## 5. Part 2 Blocker (`BLOCKED_UNAVAILABLE_SAM2MOT_CODE`) Verification

- Directly inspected `/media/imc/data/mot-data/third_party/SAM2MOT`:
  - `git rev-parse HEAD`: **`7bdae12c1ba27f5cb2d2ea069dda2d53a2d0247f`**
  - Non-git files: `['.gitignore', 'LICENSE', 'README.md', 'assets/demo-image.png', 'assets/framework.png']` (**`0` Python files**).
  - `README.md` lines 23–24 state: `"- [ ] **Incoming**: We will release our code soon. Stay tuned."`
- Directly inspected `/media/imc/data/mot-data/weights/sam2/sam2.1_hiera_large.pt`: **`898,083,611` bytes**, SHA-256 **`2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318`** (and `sam2.1_hiera_small.pt`: `184,416,285` bytes, SHA-256 `6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38`).
- Confirmed `/media/imc/data/mot-data/submissions/s32` does not exist, `test35_submissions.json` is `NOT_TRIGGERED` (`uploaded: false`, `packages: []`), `stage_a2_gate.json` is `BLOCKED_UNAVAILABLE_SAM2MOT_CODE` (`pass_gate: false`), zero unauthorized/custom trackers were executed for Part 2, and all `5` Part 2 conditions (`SAM2MOT_OFFICIAL_YOLOX`, `SAM2MOT_PLUS_B1_REENTRY`, `SAM2MOT_PLUS_B2_REENTRY`, `SMP_MARGIN_ONLY_CTRL`, `FAST_SLOW_VIS_GATED_SAM2`) carry blank metrics with `status=BLOCKED_NOT_RUN`.

---

## 6. Unexecuted Checks & Limitations

- `independent_reproduction`: **`NOT_RUN`** (audit verified existing logs, artifacts, raw TrackEval CSVs, and checkpoints without re-running training or inference).
- Part 2 (`A2_sam2mot_setup_and_smoke`, `C_sam2mot_anchor_val25`, `D_innovations_and_conditional_test35`, `test35` packaging): **`BLOCKED_NOT_RUN`** due to missing upstream `TripleJoy/SAM2MOT` tracking source code.
- Part 1 evaluates on `MOT17-val-half` (`7` FRCNN sequences, `2,659` frames), not `MOT17-test`, and its `B2 - B1` gain on `MOT17-val-half` (`+0.391` indomain / `+0.185` transfer HOTA) is modest and includes a small positive IDSW delta (`+1.3` indomain, `+7.3` transfer) alongside positive AssA/IDF1 gains.
