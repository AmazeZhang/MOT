# S34 Claims From Results (`CLAIMS_FROM_RESULTS.md`)

- **Protocol & Task**: [`manifests/protocols/s34_thesis_paper_supplement_and_backup_20261212.yaml`](../../../manifests/protocols/s34_thesis_paper_supplement_and_backup_20261212.yaml) · [`docs/a2a/S34_THESIS_PAPER_SUPPLEMENT_AND_BACKUP_TASK.md`](../../../docs/a2a/S34_THESIS_PAPER_SUPPLEMENT_AND_BACKUP_TASK.md)
- **Authoritative Report**: [`reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/README.md`](README.md) · [`EXPERIMENT_AUDIT.md`](EXPERIMENT_AUDIT.md) (`PASS`)
- **Overall Claim Disposition**: **`SUPPORTED_WITH_EXPLICIT_SCOPE_BOUNDARIES`**
- **Scope & Verification Limits**: Completed all planned stages (`Stage A → E`, `1.542h` wall / `4.827 GPUh` / `3.560 GiB` extra disk, physical GPUs `0/5` excluded, `mot-det` `310` packages unchanged, `independent_reproduction: NOT_RUN`). No CodaBench upload or automatic `git commit/push` was executed.

---

## 1. Supported Scientific & Archival Claims

### 1.1 Part 1A · `PAFPN_RT` (`train40 YOLOX-X`, `DanceTrack val25`, `seed 73`) `2×2` Orthogonal Ablation & $K \in \{1, 3, 5\}$ Sensitivity
Within single `seed 73` under frozen `train40` PAFPN caches, `STRICT_HIGH_EMIT` calibration on `train40[::8]`, and official `25`-sequence (`25,508`-frame) CPU TrackEval (`gt_read: false`):
1. **Explicit `7×7` Spatial Visibility Masking Is the Primary Driver**:
   - `B1_PAFPN_RT` (`mask=0, qmem=0, K=0`, `356,353` params, S27 reused): `57.090533` HOTA / `40.754080` AssA / `80.258065` DetA / `56.583782` IDF1 / `2,309` IDSW (`1,499` high-overlap IDSW).
   - `PAFPN_QMEM_ONLY_K0` (`mask=0, qmem=1, K=0`, `356,482` params): `57.483345` HOTA (`+0.392812`) / `41.405764` AssA (`+0.651684`) / `80.116099` DetA / `57.288378` IDF1 / `2,186` IDSW (`1,458` HO_IDSW).
   - `PAFPN_MASK_ONLY_K3` (`mask=1, qmem=0, K=3`, `356,482` params): `59.127724` HOTA (`+2.037191`) / `43.970218` AssA (`+3.216138`) / `79.815686` DetA / `59.764205` IDF1 / `2,165` IDSW (`1,426` HO_IDSW).
   - `B2_PAFPN_RT` (`mask=1, qmem=1, K=3`, `356,482` params, S27 reused): **`60.246217` HOTA (`+3.155684`) / `45.359015` AssA (`+4.604936`) / `80.322409` DetA / `60.893389` IDF1 / `2,109` IDSW (`1,383` HO_IDSW)**.
2. **Positive Super-Additive Synergy (Difference-of-Differences)**:
   - Combining spatial visibility masking and quality-weighted temporal memory yields **`+0.725681` HOTA**, **`+0.737114` AssA**, and **`+0.424588` IDF1** beyond additive individual gains, while restoring the small `DetA` dip (`79.816 -> 80.322`) seen in `PAFPN_MASK_ONLY_K3`.
3. **Unimodal Neighbor-Count Peak at $K = 3$**:
   - $K=1$ (`PAFPN_B2_K1`): `58.181965` HOTA / `42.293173` AssA / `2,375` IDSW (`1,499` HO_IDSW).
   - **$K=3$ (`B2_PAFPN_RT`)**: **`60.246217` HOTA / `45.359015` AssA / `2,109` IDSW (`1,383` HO_IDSW)** (peak across all metrics).
   - $K=5$ (`PAFPN_B2_K5`): `58.898783` HOTA / `43.328324` AssA / `2,157` IDSW (`1,444` HO_IDSW) (`-1.347434` HOTA vs $K=3$).

### 1.2 Part 1B · Zero-Retrain `seed 13` `STRICT_HIGH_EMIT` Calibration Unification
- Reloading frozen S26 `seed 13` checkpoints (`zero_retraining: true`) and recalibrating strictly on `train40[::8]` under `STRICT_HIGH_EMIT` selected the identical tuple `[0.4, 0.35, 0.3]` for both `B1_PAFPN_RT` and `B2_PAFPN_RT`, reproducing S26/S27 `val25` metrics to exact precision (`B1 = 56.937432`, `B2 = 59.472531`).
- Unified 3-seed (`13, 37, 73`) `ALL_STRICT_HIGH_EMIT` means remain **`59.607327 ± 0.583293` HOTA / `44.344836 ± 0.900626` AssA** vs `B1` **`57.063538 ± 0.115009` HOTA / `40.758151 ± 0.278808` AssA** (`+2.543789` HOTA / `+3.586686` AssA / `-214.33` IDSW), eliminating the historical S27/S30/S31 mixed-calibration footnote.

### 1.3 Part 1C · Exact FLOPs/MACs and Live GPU 1 FPS / VRAM
- **Synthetic Profile (`800×1440`, `N=10` boxes/frame, `H=4`, `K=3`, `FlopCounterMode` = `2×MACs`):**
  - `YOLOX-X`: `98,995,378` params, `790.2706 GFLOPs` (`395.1353 GMACs`); `RoIAlign+proj (N=10)` = `0.0853 GFLOPs`.
  - `B1_PAFPN_RT` head: `356,353` params, `136.0712 MFLOPs`; end-to-end `790.4919 GFLOPs`.
  - `B2_PAFPN_RT` head: `356,482` params (`+129`), **`145.0747 MFLOPs`** (`+9.00 MFLOPs` vs `B1`, **`0.0184%`** of total end-to-end FLOPs), end-to-end `790.5009 GFLOPs` (`395.2505 GMACs`).
  - `B2_VIT_T40`: `86,990,698` extra params (`86.57M` ViT + `423K` head), `225.6318 GFLOPs` association (`1,555×` higher association FLOPs than `B2_PAFPN_RT`), end-to-end `1,015.9024 GFLOPs`.
  - `YOLOX_MOTIP_BASE_V2`: `18,628,672` trainable params, `2.4724 GFLOPs` (`T=29`; `0.6002 GFLOPs` at `T=4`), end-to-end `792.8283 GFLOPs`.
  - `FDTA (CVPR 2026, DanceTrack)`: `65,700,686` total / `65,478,135` trainable params, `907.9902 GFLOPs` (`453.9951 GMACs` at `T=29`), combining `FlopCounterMode` DETR (`897.6922 GFLOPs`), analytical `MSDeformAttn` (`5.9533 GFLOPs`), and `T=29` association (`4.3447 GFLOPs`).
- **Live GPU 1 `batch=1` Profiling (`warmup=20`, live boxes matched within `1e-4` to frozen caches):**
  - `MOT17-11-FRCNN` (`430` measured frames, `12.10 boxes/frame`): **`17.657 FPS`** compute / **`15.360 FPS`** incl. JPEG decode, **`0.756 GiB`** peak VRAM.
  - `SportsMOT v_00HRwkvvjtQ_c011` (`714` measured frames, transferred S21 detector at `conf=0.10`, `94.63 boxes/frame`): **`4.533 FPS`** compute / **`4.379 FPS`** incl. JPEG decode, **`1.656 GiB`** peak VRAM.

### 1.4 Part 1D & Part 2 · Figures & Verified Secondary Backups
- All `6` 300-DPI PNG figures exported cleanly to `docs/thesis_paper_pack/figures/` totaling `6.4005 MiB` (`6,711,425` bytes `<= 8.0 MB`).
- Dual secondary backups under `/media/imc/data/mot-data/backups/thesis_convergence_20261212/` verified via `tar -tzf`, `sha256sum -c`, and forbidden-member scans (`1.121 GiB` core `1,508` files + `2.291 GiB` aux `5` files = `3.412 GiB`).

---

## 2. Scope Limits & Prohibited Overclaims

1. **Single-Seed Ablation Scope**: Do **not** claim 3-seed confirmation for `PAFPN_MASK_ONLY_K3`, `PAFPN_QMEM_ONLY_K0`, `K=1`, or `K=5`; Part 1A was run on **`seed 73` (`DanceTrack val25`)** only.
2. **S23 vs. S34 `QMEM_ONLY` Distinction**: In S23 (`ViT + dev8`), `B2_QMEM_ONLY_WHOLEBOX` was `-0.670` HOTA vs `B1`, whereas in S34 (`PAFPN_RT + val25`), `PAFPN_QMEM_ONLY_K0` was `+0.393` HOTA vs `B1`. Both show spatial visibility masking is the dominant main effect with positive DoD synergy, so cite exact context rather than claiming quality memory alone always hurts.
3. **SportsMOT `4.533 FPS` Boundary**: Do **not** report `4.533 FPS` as `B2_PAFPN_RT`'s general SportsMOT speed without noting that the transferred `MOT17+CrowdHuman` detector at `conf=0.10` emitted `94.63 boxes/frame` (crowd spectator false positives, inflating association latency to `174.74 ms/f`). Conversely, do not claim `~19 FPS` holds regardless of box density `N`.
4. **FLOPs Methodology Disclosure**: Always disclose `N=10, 800×1440` synthetic assumptions and that `FDTA` FLOPs combine `FlopCounterMode` (`897.69G`) + analytical custom `MSDeformAttn` (`5.95G`) + association (`4.34G`).
5. **External `test35` & Backup Timing**: Only `s73` `test35` overall HOTA (`B0 56.60`, `B1 60.00`, `B2 61.80`) is archived; `test35` sub-metrics and `s13/s37` remain external pending items. Stage D backups (`12:33–12:37`) predate the Stage E Git report CSVs/audits (`12:38+`), which are tracked directly in Git.
6. **`independent_reproduction: NOT_RUN`**: Self-checks verified raw CSVs, hashes, and guard logs without re-running training/inference from scratch.
