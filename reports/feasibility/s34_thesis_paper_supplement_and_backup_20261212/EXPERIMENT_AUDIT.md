# S34 Independent Read-Only Experiment Audit

**Protocol / Run ID:** `s34_thesis_paper_supplement_and_backup_20261212`  
**Audited Run Directory:** `/media/imc/data/mot-data/runs/s34_thesis_paper_supplement_and_backup_20261212`  
**Audited Report Directory:** `reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212`  
**Audited Backup Directory:** `/media/imc/data/mot-data/backups/thesis_convergence_20261212`  
**Audit Verdict:** **`PASS`**

> **Verdict Rationale:** An independent read-only audit verified exact protocol parity, `13/13` GPU `0`/`5` exclusion and PCIe UUID compliance, zero mutation of the `310`-package `mot-det` environment, `gt_read: false` and `val25_read: false` across all `6` calibration/evaluation arms, exact `200`-frame physical truncation prefix parity on `dancetrack0004`, `0` discrepancies across all raw TrackEval `pedestrian_detailed.csv` and `part1c/*.json` exports, `6/6` 300-DPI PNG figures under the `8.0 MB` cap (`6.4005 MiB` / `6.7114 MB`), and full `tar -tzf` / `sha256sum -c` / forbidden-member verification on both secondary backup tarballs (`3.412 GiB`). Preserved repair attempts (`4` early Stage C GPU 1 failures) and `independent_reproduction: NOT_RUN` are explicitly disclosed below.

---

## 1. Protocol Parity & Terminal State

- **Protocol Snapshot Parity:** Exact byte-for-byte match (`diff -u` empty; 176 lines; SHA-256 `0c43e00605b4f61678f8463acbc9a6ebb2cdf6c47a670ee963c7ab0cabaa0d87`) between:
  - `manifests/protocols/s34_thesis_paper_supplement_and_backup_20261212.yaml`
  - `/media/imc/data/mot-data/runs/s34_thesis_paper_supplement_and_backup_20261212/protocol_snapshot.yaml`
- **Terminal State (`run_manifest.json` / `checks.json` / `status.json`):**
  - `status`: `COMPLETED`
  - `decision`: `THESIS_CONVERGENCE_SUPPLEMENT_AND_BACKUP_COMPLETED`
  - `resources`: `wall_hours = 1.5418h` (`<= 3.0h` cap), `gpu_hours = 4.8273 GPUh` (`<= 12.0 GPUh` cap), `extra_disk_gib = 3.5604 GiB` (`<= 10.0 GiB` cap, including both secondary backup tarballs).

---

## 2. GPU 0/5 Exclusion, UUID Safety & Exact Compute Accounting

- **Hardware Preflight (`hardware_preflight.json`):** `allowed = [1, 2, 3, 4, 6, 7]`, `forbidden = [0, 5]`, all 6 allowed RTX 4090 D GPUs verified idle (`18 MiB` used, `0%` util, `compute_apps = []`) prior to launch.
- **Guard Directory Audit (`guards/*/launch.json` & `result.json`):**
  - **13 / 13** guard directories inspected (`9` `COMPLETED` authoritative runs + `4` preserved `FAILED` Stage C repair attempts).
  - Physical GPUs touched: **`{1, 2, 3, 4, 6, 7}`** (**`0`** touches of physical GPU `0` or `5`).
  - `CUDA_DEVICE_ORDER = PCI_BUS_ID` and exact single-GPU UUID `CUDA_VISIBLE_DEVICES` verified on **13 / 13** launches:
    - GPU 1 (`GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e`): `s34_b_mask_only_k3_s73` (`4,107.498 s`, `COMPLETED`), `s34_c_flops_fdta_gpu1` (`6.036 s`, `FAILED` — PyTorch 2.4 `FlopCounterMode` `inference_mode` hook), `s34_c_flops_fdta_gpu1_v2` (`6.030 s`, `FAILED` — `IDDecoder` float vs int64 times), `s34_c_flops_fdta_gpu1_v3` (`6.243 s`, `COMPLETED`), `s34_c_fps_mot17_sports_gpu1` (`6.038 s`, `FAILED` — missing `@torch.inference_mode()`), `s34_c_fps_mot17_sports_gpu1_v2` (`202.543 s`, `COMPLETED`), `s34_c_figures_gpu1` (`42.288 s`, `FAILED` — `8.59 MB > 8.0 MB` guard), `s34_c_figures_gpu1_v2` (`33.438 s`, `COMPLETED`).
    - GPU 2 (`GPU-b8d12ea9-892d-6e5f-5db3-1784f847830d`): `s34_b_qmem_only_k0_s73` (`3,878.416 s`, `COMPLETED`).
    - GPU 3 (`GPU-120d2ed1-8ca8-bf58-b410-dd9c5d310e3b`): `s34_b_k1_s73` (`4,204.129 s`, `COMPLETED`).
    - GPU 4 (`GPU-ba5ab136-89eb-3b82-55a1-17e92e46ec05`): `s34_b_k5_s73` (`4,215.024 s`, `COMPLETED`).
    - GPU 6 (`GPU-0d86baf6-7b43-a8cf-34ca-8473d5e48a5d`): `s34_b_s13_strict_b1` (`326.293 s`, `COMPLETED`).
    - GPU 7 (`GPU-b6a16d76-c59c-a1f0-3557-2026e1aca68c`): `s34_b_s13_strict_b2` (`344.195 s`, `COMPLETED`).
  - **Total Compute:** `17,378.171 s` = **`4.827270 GPUh`** (`17,317.779 s` completed + `60.392 s` preserved failed attempts), matching `run_manifest.json` exactly.

---

## 3. Base Environment Invariance & Historical Immutability

- **Base `mot-det` Environment (`importlib.metadata`):**
  - `base_mot_environment_before.json` (`310` packages) == S31 `base_mot_environment_before.json` (`310` packages) == post-run live `/home/imc/anaconda3/envs/mot-det/bin/python` (`310` packages): **exact dictionary equality (`True`)**.
- **Historical Immutability:**
  - S25 backup (`/media/imc/data/mot-data/backups/mot_thesis_archive_20261208/`, mtime `2026-12-08 18:07–18:10`), S26 run dir (`2026-12-09 05:44`), and S27 run dir (`2026-12-09 15:02`) remain completely untouched.
  - Zero detectors were retrained; `Part 1B` reloaded frozen S26 `seed 13` checkpoints verified by SHA-256 (`B1: e32fda63...`, `B2: 1b257911...`).

---

## 4. Calibration Isolation, GT Boundaries & Causal Prefix Parity

- **Zero `val25` Tuning (`part1a/*/calibration/*/summary.json` & `part1b/*/calibration/*/summary.json`):**
  - All `6 / 6` calibrations used `scope = "train40_suffixes"` (`dancetrack0001`, `0023`, `0044`, `0061`, `0080`; `640` held-out frames), 27 grid candidates under `STRICT_HIGH_EMIT`, and recorded `val25_read: false`.
  - Selected tuples: `PAFPN_MASK_ONLY_K3=[0.55, 0.35, 0.30]`, `PAFPN_QMEM_ONLY_K0=[0.55, 0.35, 0.30]`, `PAFPN_B2_K1=[0.55, 0.43, 0.38]`, `PAFPN_B2_K5=[0.40, 0.35, 0.30]`, `B1_PAFPN_RT s13=[0.40, 0.35, 0.30]`, `B2_PAFPN_RT s13=[0.40, 0.35, 0.30]`.
- **Rollout GT Isolation & 200-Frame Physical Prefix Parity:**
  - All `6 / 6` `val_receipt.json` files and all `150 / 150` per-sequence receipts record `gt_read: false`.
  - All `6 / 6` `physical_prefix.json` files match exact `<= 200` slices of `dancetrack0004.txt` (`745, 744, 749, 747, 745, 745` rows, exact SHA-256 parity).

---

## 5. Raw TrackEval CSV, Part 1C, Figures & Secondary Backup Parity

- **Report CSV Cross-Checks (`0` mismatches):**
  - `aggregate_metrics.csv` (`14` rows), `per_sequence_metrics.csv` (`350` rows), `ablation_2x2_and_k.csv` (`6` rows), `seed13_unification.csv` (`8` rows), and `flops_and_fps.csv` (`8` rows) all matched `official/stage_b/bundle.json`, raw `pedestrian_detailed.csv`, S27 `bundle.json`, and `part1c/*.json` with **0 discrepancies**.
- **Publication Figures (`docs/thesis_paper_pack/figures/`):**
  - `6 / 6` 300-DPI PNGs verified against `figures_manifest.json` byte sizes and SHA-256 digests; total **`6,711,425` bytes (`6.4005 MiB` / `6.7114 MB` `<= 8.0 MB`)**.
- **Secondary Backups (`/media/imc/data/mot-data/backups/thesis_convergence_20261212/`):**
  - Exactly `4` files present (no `.partial` leftovers):
    - `mot_thesis_s26_s33_core_must_keep_20261212.tar.gz`: `1,203,722,234` B (`1.121 GiB`), `1,508` files (`1,646` tar entries), `tar -tzf = PASS`, `0` forbidden hits (`sha256: 7a01441238fb...`).
    - `mot_thesis_s26_s33_aux_sota_weights_20261212.tar.gz`: `2,460,240,579` B (`2.291 GiB`), `5` files (`8` tar entries), `tar -tzf = PASS`, `0` forbidden hits (`sha256: fbe4fd4ee0eb...`).
    - `SHA256SUMS.txt` (`8ba6f5301b8d...`) and `backup_manifest.json` (`d4a2d5e22dab...`): `sha256sum -c SHA256SUMS.txt` = **`PASS`**.

---

## 6. Explicit Limitations

1. **`independent_reproduction: NOT_RUN`**: All checks verified internal artifact consistency, raw TrackEval CSVs, guard records, figures, and backup tarballs on the primary run without re-running training/inference from scratch.
2. **Backup Cut-off Before Stage E Files**: Stage D (`12:33–12:37`) archived all S21–S33 reports, S34 protocol, 6 figures, and S34 Part 1A/1B weights/calibrations; the Stage E summary CSVs/Markdown/audits (`12:38+`) reside in Git alongside the backup tarballs.
