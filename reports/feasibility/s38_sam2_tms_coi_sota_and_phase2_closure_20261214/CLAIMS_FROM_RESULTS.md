# S38 Claims & Scientific Review (`CLAIMS_FROM_RESULTS.md`)

- **Experiment ID**: `s38_sam2_tms_coi_sota_and_phase2_closure_20261214`
- **Protocol**: `manifests/protocols/s38_sam2_tms_coi_sota_and_phase2_closure_20261214.yaml` (`version: 1`, SHA-256 `23a4166a4f7378017539395ad696cf2dbe504d2ec7aed22b6dfc33d747c6ff70`)
- **Final Run Status**: `COMPLETED_PARTIAL_OR_NEGATIVE_GATES_WITH_CLOSURE`
- **Authoritative Report Directory**: `reports/feasibility/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/`
- **Independent Reproduction Status**: `NOT_RUN` (independent read-only inspection of source scripts, TrackEval/CLEAR logs, CSV/JSON manifests, figures, and cold-backup tarball completed).

---

## 1. Stage A0: Exact Parity, Unit Tests & Immutability

Directly observed in `reports/feasibility/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/diagnostics.json`, `runtime_lock.json`, `environment_summary.json`, and `run_manifest.json`:

1. **Exact Numerical Parity (`V2_C0_REF` vs S36 `S0`)**:
   - Note: First attempt `a0_unit_g1_r1` exited with code `1` (`6.03s`) and was preserved; retry `a0_unit_g1_r2` passed (`60.47s`) on physical GPU 1.
   - On `dancetrack0004` (`297` steps, `1,176` emitted rows), `S0_V2` configured as `V2_C0_REF` (`t_lost=25, max_self_track=2, tau_self=99.0, tau_mem=0.0, coi_enable=false, tau_nu_mem=0.0, qr_enable=false, lost_occ_protect=false`) matched `s36_engine.run_s0_sequence` with **`id_mismatches = 0`**, **`max_coord_diff = 0.0`**, and **`max_score_diff = 0.0`**.
2. **`ST-IDC` Same-Batch 2-Cycle Unit Test**:
   - `st_idc_2cycle` passed cleanly (`synthetic_2cycle_passed = true`, `rows = 2`, `links_committed = 1`, `candidates_scored = 2`, `max_lookahead_verified = 59 <= 60`).
3. **Environment, Hardware & Asset Immutability**:
   - Physical GPUs strictly restricted to `[1, 2, 3, 4, 6, 7]`; physical GPUs `0` and `5` excluded (`boot_id: 660f2f27-7b01-4e92-b2e5-7cf5a0f717fe`).
   - Conda environments unchanged: `mot-det = 310` packages, `sam2 = 38` packages, `dfine = 59` packages.
   - Frozen weights and read-only caches verified: `sam2.1_hiera_large.pt` (`898,083,611` B, SHA-256 `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318`), frozen `S36` `m3_train32.pt` (SHA-256 `a6aa813b4b09bae8a928f4af89a12b8576708f07f1afb930e940c92bfa3a0623`), `100` DanceTrack YOLOX caches (`gt_read=false`), and `95` SportsMOT D-FINE caches (`gt_read=false`).
   - Local read-only check confirmed `sportsmot_test_status = "SPORTSMOT_TEST_NOT_LOCAL"`.
   - Total Stage A0 + B + P + E compute/storage stayed well within budget: `2,576.29s` (`0.716h <= 9.0h` wall limit), `2.100 GPUh <= 42.0 GPUh`, `1.180 GiB <= 25.0 GiB` new disk.

---

## 2. Stage B (`motion_dev8` 6-Config Additive `TMS+CoI` Ablation) — Clean Negative Mechanistic Finding

### 2.1 Experimental Scope & Anchor Parity
- **Split & Model Hygiene**: Strictly evaluated on DanceTrack `motion_dev8` (`8` sequences, `7,565` frames; zero `val25` access). Each candidate was scored both as `RAW` modal output and `M3`-refined output using frozen `S36 m3_train32.pt` (trained on `motion_train32`, strictly disjoint from `motion_dev8`).
- **S36-rev2 Anchor Parity**: `V2_C0_REF_M3` reproduced the S36-rev2 `motion_dev8` `A2_S0_M3_ONLINE` anchor to exact precision (`61.92665100097656` vs `61.92665100097656`, `anchor_abs_diff = 0.0`).

### 2.2 Complete Stage B Results (`dev8_tms_coi_ablation.csv` / `dev8_tms_coi_ablation.json`)

| Config | Variant | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | Frag | CLEAR High-Ovl | CLEAR After-Gap | Recov | Births | CoI Supp | SelfTrack | QR | FPS | Max VRAM (GiB) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V2_C0_REF` | `RAW` | 56.827 | 71.099 | 45.848 | 59.431 | 78.784 | 630 | 7,013 | 9,563 | 2,085 | 430 | 504 | 385 | 275 | 0 | 0 | 0 | 7.704 | 7.474 |
| `V2_C0_REF` | `M3` | **61.927** | 79.839 | **48.253** | 61.141 | 87.953 | **814** | **3,203** | 5,753 | 1,538 | **585** | 505 | 385 | 275 | 0 | 0 | 0 | 7.704 | 7.474 |
| `V2_C1_PERSIST60` | `RAW` | 55.911 | 71.219 | 44.378 | 59.095 | 79.153 | 657 | 7,331 | 8,919 | 2,144 | 443 | 514 | 465 | 237 | 0 | 0 | 0 | 7.502 | 8.476 |
| `V2_C1_PERSIST60` | `M3` | 60.944 | 80.106 | 46.606 | 61.060 | 88.552 | 880 | 3,408 | 4,996 | 1,551 | 630 | **493** | 465 | 237 | 0 | 0 | 0 | 7.502 | 8.476 |
| `V2_C2_COI_MEM` | `RAW` | 52.173 | 70.674 | 38.888 | 54.596 | 78.204 | 833 | 7,522 | 9,321 | 2,248 | 577 | 644 | 500 | 276 | 128 | 0 | 0 | 7.417 | 8.188 |
| `V2_C2_COI_MEM` | `M3` | 56.864 | 79.359 | 40.939 | 56.534 | 87.727 | 1,170 | 3,492 | 5,291 | 1,598 | 864 | 605 | 500 | 276 | 128 | 0 | 0 | 7.417 | 8.188 |
| `V2_C3_SELF_COI` | `RAW` | 56.040 | 70.037 | 45.266 | 59.229 | 76.825 | 736 | 8,906 | 9,153 | 2,182 | 502 | 557 | 317 | 261 | 166 | 1,218 | 0 | 7.452 | 8.105 |
| `V2_C3_SELF_COI` | `M3` | 61.020 | 78.769 | 47.481 | **61.358** | 86.616 | 1,039 | 4,784 | 5,031 | 1,577 | 760 | 538 | 317 | 261 | 166 | 1,218 | 0 | 7.452 | 8.105 |
| `V2_C4_FULL_QR` | `RAW` | 50.770 | 74.187 | 35.023 | 51.567 | 85.422 | 851 | 5,326 | 5,646 | 1,775 | 629 | 585 | 304 | 237 | 250 | 1,019 | 30,143 | 6.212 | 8.365 |
| `V2_C4_FULL_QR` | `M3` | 54.248 | **80.937** | 36.518 | 52.005 | **89.100** | 1,008 | 3,756 | **4,076** | **1,247** | 740 | 520 | 304 | 237 | 250 | 1,019 | 30,143 | 6.212 | 8.365 |
| `V2_C5_STRICT_COI` | `RAW` | 51.070 | 73.655 | 35.701 | 52.119 | 85.041 | 859 | 5,026 | 6,247 | 1,754 | 636 | 609 | 346 | 234 | 171 | 683 | 29,469 | 6.246 | 8.192 |
| `V2_C5_STRICT_COI` | `M3` | 54.561 | 80.363 | 37.204 | 52.567 | 88.658 | 1,147 | 3,415 | 4,636 | 1,261 | 874 | 560 | 346 | 234 | 171 | 683 | 29,469 | 6.246 | 8.192 |

*(Exact full-precision `M3` values: `V2_C0_REF` HOTA `61.926651`, AssA `48.253384`, IDF1 `61.140760`; `V2_C1_PERSIST60` HOTA `60.943651`, AssA `46.605837`, IDF1 `61.059710`; `V2_C2_COI_MEM` HOTA `56.864035`, AssA `40.938765`, IDF1 `56.534018`; `V2_C3_SELF_COI` HOTA `61.019909`, AssA `47.481149`, IDF1 `61.358065`; `V2_C4_FULL_QR` HOTA `54.248261`, AssA `36.518115`, IDF1 `52.004596`; `V2_C5_STRICT_COI` HOTA `54.561281`, AssA `37.204438`, IDF1 `52.566516`.)*

### 2.3 Step-by-Step Mechanistic Analysis

1. **`V2_C0_REF` (Baseline Anchor)**:
   - Reproduces S36-rev2 `motion_dev8` `M3` anchor (`61.926651 HOTA / 48.253384 AssA / 61.140760 IDF1`) with `0.0` discrepancy (`RAW: 56.827003 HOTA / 45.848048 AssA`).

2. **`V2_C1_PERSIST60` (`t_lost: 25 -> 60`, `lost_occ_protect=True`)**:
   - **Observed delta vs `C0`**: `M3 HOTA -0.983000` (`60.943651`), `AssA -1.647547` (`46.605837`), `IDF1 -0.081050` (`61.059710`); `RAW HOTA -0.915539` (`55.911463`).
   - **Mechanism**: Extending `LOST` retention to `60` frames and protecting `cur_ell >= 2.0` `LOST` masks in `valid_occ` increases `persistent_sam2_recoveries` (`385 -> 465`), cuts `births` (`275 -> 237`), and reduces `FN` (`5,753 -> 4,996`, raising `M3 DetA` `79.839 -> 80.106` and `MOTA` `87.953 -> 88.552`). However, stale `LOST` memories propagated up to 60 frames reactivate onto wrong/nearby dancers, increasing `IDSW` (`814 -> 880`) and `clear_high_overlap` (`585 -> 630`). The association damage (`-1.648 AssA`) outweighs the recall gain.

3. **`V2_C2_COI_MEM` (`+ tau_mem=2.0, coi_enable=True, tau_coi=0.75, tau_nu_mem=0.50`)**:
   - **Observed delta vs `C1` / `C0`**: Sharp drop to `M3 HOTA = 56.864035` (`-4.079616` vs `C1`, `-5.062616` vs `C0`), `AssA = 40.938765` (`-5.667` vs `C1`), `IDF1 = 56.534018`, `IDSW = 1,170`, `clear_high_overlap = 864`, `clear_after_gap = 605`; `RAW HOTA = 52.172667` (`AssA 38.887587`).
   - **Mechanism**: Direct cross-object suppression fired only `coi_mem_suppressed = 128` times across `7,565` frames. The dominant failure comes from the strict unconditional memory-write floor (`cur_ell >= 2.0` AND `cur_nu >= 0.50`, replacing `C0/C1`'s `cur_ell >= 0.0` with no `nu` floor), which starves SAM 2.1's 7-frame FIFO memory of routine appearance/pose updates during rapid dance motion and partial overlap. Deprived of fresh FIFO templates, tracks repeatedly drift or drop (`recoveries` climbs to `500`, `IDSW` surges to `1,170`).

4. **`V2_C3_SELF_COI` (`+ max_self_track=10, tau_self=2.0`)**:
   - **Observed delta vs `C2` / `C0`**: Triggers `self_track_frames = 1,218` and `coi_mem_suppressed = 166`. **Rescues `C2` by `+4.155874` M3 HOTA (`56.864035 -> 61.019909`) and `+6.542385` M3 AssA (`40.938765 -> 47.481149`)**, reduces `recoveries` (`500 -> 317`) and `IDSW` (`1,170 -> 1,039`), and achieves the **highest `M3 IDF1 = 61.358065`** across all 6 configs (`+0.217305` over `V2_C0_REF`'s `61.140760`).
   - **Why it still fails the gate vs `C0`**: Allowing up to 10 frames of self-tracking raises `FP` (`3,203 -> 4,784`, lowering `M3 DetA` `79.839 -> 78.769` and `MOTA` `87.953 -> 86.616`), and because `C3` sits on top of the `C1+C2` regressions (`t_lost=60` + strict `tau_mem=2.0 / tau_nu_mem=0.50`), it remains `-0.906742` M3 HOTA and `-0.772235` M3 AssA behind `V2_C0_REF`.

5. **`V2_C4_FULL_QR` & `V2_C5_STRICT_COI` (`+ qr_enable=True, qr_mb_iou=0.35, qr_nu_min=0.70, qr_miou_max=0.20`)**:
   - **Observed metrics**: Triggers **`30,143` re-prompts** in `C4` (`37.3%` of `80,779` emitted M3 track boxes) and **`29,469` re-prompts** in `C5` (`36.9%` of `79,878` emitted M3 track boxes), slowing inference from `7.45` to `6.21–6.25` FPS. Detection completeness reaches the highest values in the grid (`C4 M3 DetA = 80.937`, `MOTA = 89.100`, `FN = 4,076`, `Frag = 1,247`), while temporal identity collapses (`C4 M3 AssA = 36.518`, `IDF1 = 52.005`, `HOTA = 54.248`; `C5 M3 HOTA = 54.561`).
   - **Mechanism (verified in `scripts/s36_engine.py:201-230` & `scripts/s38_engine.py:465-506`)**: `_integral_mask_overlap` computes pixel-mask-to-box IoU (`inter / (mask_area + det_box_area - inter)`). Because an upright human silhouette naturally occupies far less than 100% of its rectangular detection box, `mb_iou < 0.35` fires frequently even on clean, well-aligned unoccluded tracks (`cur_nu >= 0.70`, `cur_miou < 0.20`). Each trigger invokes `sam.track_step(..., is_init_cond_frame=True)` from the raw detection box, resets `cur_nu=1.0` / `cur_miou=0.0`, and feeds the re-prompted mask into FIFO memory—replacing SAM 2.1's temporal mask continuity with per-frame detector re-initialization and causing severe identity degradation (`-10.963 AssA` from `C3` to `C4`).

### 2.4 Gate Enforcement & Anti-Over-Generalization Warning
- **Gate Result**: Pre-registered `stage_b_dev8_v2_gate` required `winning_v2_dev8_M3_HOTA >= V2_C0_REF + 0.50` (`>= 62.426651`) AND `AssA > 48.253384`. Best candidate `V2_C3_SELF_COI` scored `61.019909` (`delta_HOTA = -0.906742`, `delta_AssA = -0.772235`, `passed = false`).
- **Clean Early Termination**: Triggering `on_fail: SKIP_C1_D_C2_PROCEED_TO_STAGE_P_FIGURES_BACKUP_AND_STAGE_E` saved ~40 GPU-hours of downstream `train40`/`val25`/`test35`/`val45` runs and strictly preserved zero peeking/tuning on unseen `val25`, `test35`, and `val45`.
- **Scope Boundary**: This negative outcome refutes **only** the 5 pre-registered additive configurations (`V2_C1..V2_C5`) on `motion_dev8`. It does **not** prove that every possible SAM 2.1 memory or self-tracking refinement fails—for example, isolating `self_track` (`C3` achieved `61.358 IDF1 > 61.141 C0`) without `t_lost=60` and `tau_mem=2.0 / tau_nu_mem=0.50`, or using a properly calibrated/infrequent mask-drift criterion instead of raw `mb_iou < 0.35`, remains untested.

---

## 3. Stage P: Phase 2 Thesis Closure Figures & Cold Backup Verification

1. **Publication Figures (`docs/thesis_paper_pack/figures/`)**:
   - All 4 300-DPI figures generated (`total_bytes = 725,935`, **`0.6923 MB <= 8.0 MB`**):
     - `fig7_phase1_vs_phase2_frontier.png` (`167,387` B / `0.1596` MB, SHA-256 `55fb094d022546b8a91719c6ff93011ca4c8224aafbf8835502bd8d321557f0c`)
     - `fig8_amodal_m3_cross_domain_ablation.png` (`259,353` B / `0.2473` MB, SHA-256 `a3fc232b0efbe08d52c85dcb1f29bf8b9804624cc7a14b07c6d61b51ec5462a2`)
     - `fig9_sportsmot_three_sports_resolution.png` (`131,774` B / `0.1257` MB, SHA-256 `18994892f22ca11a4f8ecf9c9d4a97811e0b150ea9e577598c3666d781b7c641`)
     - `fig10_st_idc_mechanism_and_causality.png` (`167,421` B / `0.1597` MB, SHA-256 `a895cc44482a140bdbc80323cec9e8405e7d4985e9bf5f76e889fc73dcc9643f`)
   - Direct visual and generator (`scripts/s38_figures_and_backup.py`) inspection confirms all 4 figures render strictly verified CSV/JSON metrics from S30, S36-rev2, S37, and S38 Stage B, with skipped S38 C1/C2 series cleanly omitted.

2. **Verified Phase 2 Core Cold Backup (`/media/imc/data/mot-data/backups/phase2_closure_20261214/`)**:
   - Archive: `mot_thesis_s35_s38_phase2_core_20261214.tar.gz` (`970,656,120` B / `925.69 MiB`, raw content `1,046,590,314` B, **`570` files**).
   - Archive SHA-256: `48c58f959f6c6e022f0b1e6fe431cb7f1ca212e569fccd43cfe61757d4c8ee89`.
   - Independent read-only verification confirmed: `tar -tzf` lists `570` entries, `sha256sum -c SHA256SUMS.txt` reports `OK`, and pattern filtering across all `570` paths confirms **zero** raw images (`.jpg`), `.npz` feature caches, conda environments (`/envs/`), `.git`, `/local/`, or SSH/secret files.

---

## 4. Explicit Claim Boundaries & Exact Next Action

### Supported Claims (`PASS` with direct evidence)
1. **`NEGATIVE_STAGE_B_GATE_CLOSE_V2_TMS_COI_ROUTE`**: Under the frozen `train40` YOLOX-X detector and `sam2.1_hiera_large.pt` on DanceTrack `motion_dev8`, the 5 pre-registered `S0_V2_TMS_COI` additive modifications (`V2_C1..V2_C5`) failed to beat the exact-parity `V2_C0_REF` baseline (`61.927 M3 HOTA / 48.253 M3 AssA`), triggering the pre-registered `on_fail` skip of Stages `C1`, `D`, and `C2`.
2. **Mechanistic Attribution of `TMS+CoI` Regressions**: Directly observed counts and metrics establish why each step degraded or recovered HOTA/AssA: `t_lost=60` increased `recoveries` (`385 -> 465`) at the cost of stale high-overlap switches (`IDSW 814 -> 880`); strict `tau_mem=2.0 + tau_nu_mem=0.50` starved SAM 2.1's FIFO memory (`AssA 46.606 -> 40.939`); `max_self_track=10, tau_self=2.0` (`1,218` frames) partially rescued `C2` (`+4.156 HOTA`, `+6.542 AssA`, top `M3 IDF1 = 61.358`); and `qr_mb_iou=0.35` over-triggered `30,143`/`29,469` box re-prompts (`~37%` of track boxes), inflating `DetA` (`80.937`) while collapsing `AssA` (`36.518`).
3. **`PHASE2_THESIS_CLOSURE_COMPLETE`**: Stage P delivered 4 verified 300-DPI Phase 2 thesis figures (`0.6923 MB`) and a `sha256sum -c OK`, `570`-file (`925.69 MiB`) clean cold-backup archive covering S35–S38 weights, S36-rev2 blind `test35` ZIPs, scripts, protocols, and report bundles.

### Excluded Claims (Strictly Forbidden)
1. **No S38 `val25` / `test35` / `val45` Results**: Stages `C1`, `D`, and `C2` were `SKIPPED`; zero S38 metrics exist on DanceTrack `val25`, blind `test35`, or SportsMOT `val45`, and zero S38 CodaBench ZIPs or uploads occurred (`auto_upload_executed = false`).
2. **Authoritative Phase 2 Baselines Unchanged**: **S36-rev2** (DanceTrack `val25` 3-seed `68.43–68.52` HOTA; official CodaBench blind `test35` `73.5` HOTA / `83.6` DetA / `64.7` AssA / `91.7` MOTA / `76.7` IDF1) and **S37** (SportsMOT `val45` 3-seed `78.630` HOTA across Basketball `80.521`, Football `75.167`, Volleyball `81.604`) remain the authoritative Phase 2 empirical results.
3. **No Broad Refutation Beyond Tested Grid**: Do not claim `self_track` alone or alternative calibrated/infrequent QR/memory policies cannot help SAM 2.1 tracking—only the tested `V2_C1..V2_C5` additive chain failed the `motion_dev8` gate.

### Exact Next Action
- **Status**: `independent_reproduction: NOT_RUN`.
- **Action**: Halt cleanly after Stage E audit/claims completion and await user review of the S38 negative Stage B finding and Phase 2 closure artifacts. Do **not** auto-commit, auto-push, auto-upload to CodaBench, or auto-launch S39.
