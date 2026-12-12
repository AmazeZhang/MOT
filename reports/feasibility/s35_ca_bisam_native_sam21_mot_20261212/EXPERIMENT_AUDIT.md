# S35 Independent Read-Only Experiment Audit (`s35_ca_bisam_native_sam21_mot_20261212`)

- **Audit Target:** `reports/feasibility/s35_ca_bisam_native_sam21_mot_20261212/`
- **Protocol:** `manifests/protocols/s35_ca_bisam_native_sam21_mot_20261212.yaml` (`version: 1`, `sha256: 9875be001b4b07b28046ab003738f4514cf544a5f09d978e216616e708003b54`)
- **Task Document:** `docs/a2a/S35_CA_BISAM_NATIVE_SAM21_MOT_TASK.md`
- **Split Manifest:** `manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml` (`sha256: dd0b7fefd353532e04fb36206c7a1cf624cc661054b198653173f23e320926ff`)
- **Final Audit Verdict:** **PASS**

---

## 1. Checked Invariants

1. **Cryptographic & Source Integrity (`artifacts.json`, `dirty_source_record.json`, Locks)**
   - **PASS:** All `git` files in `reports/feasibility/s35_ca_bisam_native_sam21_mot_20261212/artifacts.json` and all 7 `server` artifacts exist and match their recorded byte counts and SHA-256 digests (`0` mismatches).
   - **PASS:** All 10 `scripts/s35_*.py` files match their byte counts and SHA-256 digests in `dirty_source_record.json` (`HEAD = 624c8eee8271f698afe4d24fa8aa645faf42a9e6`). All 9 execution scripts (`s35_report.py` excluded, authored at Stage E) match `stage_b_lock.json`.
   - **PASS:** `runtime_lock.json` and `run_manifest.json` match the exact SHA-256 of the frozen protocol YAML; `run_manifest.json` matches the exact SHA-256 of the frozen split YAML.

2. **GPU Safety Policy (GPUs 0 and 5 Exclusion)**
   - **PASS:** `scripts/s35_common.py`, `scripts/s35_preflight.py`, and `scripts/s26_guard.py` hardcode `GPU_FORBIDDEN = (0, 5)` and `GPU = (1, 2, 3, 4, 6, 7)` with UUID allowlisting and `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
   - **PASS:** Inspection of all 90 guard launch records under `/media/imc/data/mot-data/runs/s35_ca_bisam_native_sam21_mot_20261212/guards/` confirms zero launches on GPU `0` or `5` (`bad_gpus = []`). `hardware_preflight.json` confirms `kernel_gpu_errors = []`.

3. **Environment Immutability & Open-Access License Boundary**
   - **PASS:** `base_mot_environment.json` (`/home/imc/anaconda3/envs/mot-det/bin/python`, 310 packages) matches `/media/imc/data/mot-data/runs/s34_thesis_paper_supplement_and_backup_20261212/base_mot_environment_before.json` package-for-package (`exact match = True`). S35 inference/training executed in isolated `/media/imc/data/mot-data/envs/sam2` (38 packages) and scoring in `/media/imc/data/mot-data/envs/s01-motip`.
   - **PASS:** Zero Meta-gated weights (`sam3`, `dinov3`) are used or present. `sam2.1_hiera_large.pt` (Apache-2.0, `898,083,611` bytes, SHA-256 verified) and local `dinov2_vitb14_reg4_pretrain.pth` (Apache-2.0, `346,393,545` bytes, SHA-256 verified) are used; `s35_preflight.py` actively rejects `sam3`/`dinov3` filenames.

4. **Split Disjointness & Zero `val25` / `test35` / GT Leakage**
   - **PASS:** `motion_train32` (32 seqs) and `motion_dev8` (8 seqs) are strictly disjoint (`m32 & d8 = {}`) and partition `train40` (`m32 | d8 = train40`, 40 seqs). `train40`, `val25` (25 seqs), and `test35` (35 seqs) are mutually disjoint.
   - **PASS:** `SeqDetections` in `scripts/s35_engine.py` enforces `gt_read == False` on all detection caches (`S26` / `S27`). Ground truth (`gt/gt.txt`) is read solely by `scripts/s35_amodal.py:load_gt_by_frame` for offline M3 MLP training on `train` sequences, guarded by `set(train_seqs).issubset(splits["train40"])`. `stage_b/m3_train32.json` confirms the 12,292-parameter Stage-B MLP was trained strictly on the exact 32 `motion_train32` sequences.
   - **PASS:** Zero guard invocations executed `--split val` or `--split test`.

5. **Stage B Stop Gate Compliance (`on_fail: STOP_BEFORE_VAL25_AND_EXPORT_REPORT`)**
   - **PASS:** Stage A0 and Stage A1 passed (`dancetrack0020` GPU 1: `S1 = 51.717 HOTA >= 50.0`, `peak_vram = 4.421 GiB <= 18.0`, projected 6-GPU `val25` = `0.433h <= 1.5h`, `non_finite_events = 0`).
   - **PASS:** Stage B `motion_dev8` best arm `S3_CA_BI_AMODAL` reached `57.066 HOTA` (`+7.225 HOTA` / `+5.468 AssA` over `S0 = 49.841`), failing the frozen `>= 66.0 HOTA` gate. `scripts/s35_stage_b.py` halted with `RuntimeError`, Stage C (`val25`) and Stage D (`test35`) directories (`stage_c`, `stage_d`, `/media/imc/data/mot-data/submissions/s35`) do not exist, and all 5 `val25_blind` rows in `aggregate_metrics.csv` are explicitly marked `SKIPPED`.

6. **Table Completeness & Numeric Consistency**
   - **PASS:** `aggregate_metrics.csv` has 21 unique rows (2 Stage A1, 9 `calibration5_train40_step8`, 5 `motion_dev8` completed, 5 `val25_blind` skipped); `per_sequence_metrics.csv` has 40 unique rows (5 arms × 8 `motion_dev8` sequences); `learning_curves.csv` has 48 unique rows (16 epochs × 3 metrics).
   - **PASS:** Maximum absolute numeric difference between `aggregate_metrics.csv` / `per_sequence_metrics.csv` and authoritative server JSONs (`stage_a1.json`, `calibration_lock.json`, `stage_b/dev8/official/metrics_summary.json`) is `0.0`. `learning_curves.csv` matches `stage_b/m3_train32_curve.csv` with `0.0` error.
   - **PASS:** All aggregate metrics (`49.841 / 52.222 / 52.222 / 52.908 / 57.066`), CLEAR IDSW breakdowns (`627 / 909 / 909 / 1,008 / 1,236`; `672 / 909` after-gap), quarantine telemetry (`6,875 / 75,934`, `340` recoveries), and island counts (`875` opened, `761` evaluated, `0 / 747` with `opt_sum > id_sum`, `0` swapped) reported in `README.md` and `diagnostics.json` match source artifacts.

7. **Resource Limits**
   - **PASS:** Wall clock `2.002h <= 8.0h` (`7,207.18s`); GPU device time `5.967 GPUh <= 36.0 GPUh` across all 90 guard records (including 2 failed and 1 interrupted diagnostic attempts); measured extra data disk (`run_dir` `0.084 GiB` + `weights/dinov2` `0.326 GiB`) = `0.410 GiB <= 25.0 GiB`.

---

## 2. Limitations, Caveats, and Post-Audit Text Reconciliation

1. **`motion_dev8` Detector Training Overlap (Disclosed):** `motion_dev8` is a subset of `train40`, on which the frozen S26 `YOLOX-X` detector weights were trained. `README.md` and `run_manifest.json` explicitly disclose that `motion_dev8` is an engineering/development gate only and not unbiased validation.
2. **Post-Audit Minor String Reconciliation:** During independent inspection, reviewers flagged two stale `notes` strings in `cases.jsonl` (`AssA +14.66` vs exact `+14.79` on `dt0024`; `DetA 56.51->58.65->68.12` vs exact `60.61->62.17->70.96 (+10.35)` on `dt0020`), two minor rounding differences in `README.md` (`+9.50` vs `+9.49` on `dt0053`; `4.08` vs `4.09` GiB on `S0`), and `0.431 GiB` symlink-inclusive disk figure vs non-symlink `0.410 GiB`. All were updated in `scripts/s35_report.py` and `s35_report.py` + `artifacts.json` were regenerated cleanly immediately after review.
3. **Protocol Deviation Between Stage A1 and Stage B (Disclosed):** `run_manifest.json` documents the adjustment of DINOv2 cosine mapping from `(dot+1)*0.5` (`tau_reid` grid `{0.50, 0.55, 0.60}`) to `clip(dot, 0, 1)` (`{0.65, 0.72, 0.78}`) plus ghost suppression and Quality Reconstruction after observing `dancetrack0020` in Stage A1 (`val25` remained untouched).
4. **`S2_CA_BI_ISLAND` Null Effect & Unmet Gate:** Due to hardcoded `F_ii = 1.0` diagonal bias and restricting island membership to tracks alive under the same ID at both `t_pre` and `t_post`, `S2` committed `0/761` swaps on `motion_dev8` (`S2 == S1`), and `Stage C`/`D` remain unexecuted (`cpu_core_hours` also `null`, not metered). `independent_reproduction: NOT_RUN`.
