# Claims From Results · S37 (`s37_dfine_universal_amodal_sam_and_sportsmot_20261213`)

- **Review Role**: Independent Read-Only Claims & Scientific Review Reviewer
- **Protocol**: `manifests/protocols/s37_dfine_universal_amodal_sam_and_sportsmot_20261213.yaml` (`version: 1`, `sha256: 1b22b57b40f283aec19ee1adfb785aae9b12b56296d7048b7d0088f927409d36`)
- **Overall Run Status**: `COMPLETED_PARTIAL_OR_MIXED_GATES`
- **Verification Basis**: Direct inspection of `reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/`, `/media/imc/data/mot-data/runs/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/`, `reports/feasibility/s36_rev2_st_idc_unlock_and_test35_20261213/aggregate_metrics.csv`, and `scripts/s37_*.py` (`independent_reproduction: NOT_RUN`).
- **Resources & Safety**: `28,067.59s` (`7.797h` <= `9.5h`), `21.727 GPUh` (<= `45.0 GPUh`), `7.634 GiB` extra disk (<= `30.0 GiB`), physical GPUs strictly `[1, 2, 3, 4, 6, 7]` (`0` and `5` excluded; `boot_id = 660f2f27-7b01-4e92-b2e5-7cf5a0f717fe`), `mot-det` (`310` pkgs) & `sam2` (`38` pkgs) unchanged, `147/147` reused S36 v1 files verified (`0` SHA-256 mismatches), CSV-vs-JSON `max_abs_diff = 0.000e+00 < 1e-9`.

---

## 1. Gate & Stage Outcome Matrix

| Stage | Scope | Gate Result | Key Observed Evidence |
| :--- | :--- | :--- | :--- |
| **Stage A0** | Preflight, `/media/imc/data/mot-data/envs/dfine` (`59` pkgs), GPU 1 D-FINE-X smoke | **PASS** | `62,621,560` params, `80` classes (`id 0 = "person"`), `smoke_loss = 69.4263`, `unused_grad_params = 0`, `peak_vram = 1.463 GiB` |
| **Stage B0 (Pillar 1)** | `DanceTrack val25` (`25` seqs, `25,508` frames) `YOLOX-X` 3-seed `{13, 37, 73}` | **PASS** | `seed 73` matches S36-rev2 to `0.0` across all 6 arms; `A2_S0_M3_ONLINE` wins `3/3` seeds (`25/25` seqs/seed) over `A0`/`A1` (`66.970 ± 0.007` vs `64.057`/`64.310`) |
| **Stage A1 (Pillar 2)** | `DanceTrack motion_dev8` static `DetA` detector shootout | **FAIL (`NEGATIVE_GATE`)** | Winner `D2_DFINE_X_M32_FT_960 = 78.7266 DetA` vs `D0_YOLOX_TRAIN40 = 87.0490 DetA` (`delta = -8.3224`, required `>= +0.50`) |
| **Stage C1 & Stage D** | `DanceTrack val25` D-FINE-X 6-arm 3-seed & `test35` CodaBench packaging | **SKIPPED** | Cleanly skipped per protocol (`on_fail: SKIP_STAGE_C1_AND_D_CONTINUE_TO_STAGE_C2_SPORTSMOT_AND_STAGE_E`); `auto_upload_executed = false` |
| **Stage C2 (Pillar 3)** | `SportsMOT val45` (`45` seqs, `26,970` frames) clean `Objects365+COCO -> SportsMOT train45` 7-arm 3-seed | **PASS** | `holdout5` `DetA = 86.7990`, `tau_det = 0.55`; `SP_A2_M3_INDOMAIN = 77.316 ± 0.009` (`+5.113` over `SP_A0`, `3/3` seeds); Volleyball `+5.624`; zero-shot Dance-M3 `+4.878`; `SP_A4` beats `SP_A3` by `+0.560 HOTA / +1.032 AssA / +1.116 IDF1`; causality `0` diffs |

---

## 2. Pillar 1 (`Stage B0`): `DanceTrack val25` `YOLOX-X` 3-Seed Confirmation (`{13, 37, 73}`)

### 2.1 Seed-73 Parity vs S36-rev2 Anchor
Comparing `stage_b0/official/metrics_summary.json` (`seed 73`) against `reports/feasibility/s36_rev2_st_idc_unlock_and_test35_20261213/aggregate_metrics.csv` (`scope_id = val25_unseen`) across all 6 arms (`A0..A5`) and all 9 exported metrics (`HOTA`, `DetA`, `AssA`, `IDF1`, `MOTA`, `IDSW`, `FP`, `FN`, `Frag`) yields **`max_abs_diff = 0.0`** on every arm:
- `A0_S0_PERSISTENT_SAM2`: `64.057457447052` vs `64.057457447052`
- `A1_S0_RULE_CTRL`: `64.31041955947876` vs `64.31041955947876`
- `A2_S0_M3_ONLINE`: `66.97162389755249` vs `66.97162389755249`
- `A3_KIN_LINK_CTRL`: `68.53325366973877` vs `68.53325366973877`
- `A4_ST_IDC_LINK`: `68.43891143798828` vs `68.43891143798828`
- `A5_ST_IDC_SPLIT_LINK`: `68.54774951934814` vs `68.54774951934814`

### 2.2 Official 3-Seed `val25` Results (`25` seqs, `25,508` frames, `mean ± std`)

| Arm | HOTA (`mean ± std`) | Per-Seed HOTA (`13 / 37 / 73`) | DetA | AssA | IDF1 | MOTA | IDSW | CLEAR `high_overlap` / `after_gap` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `A0_S0_PERSISTENT_SAM2` | `64.057 ± 0.000` | `64.057 / 64.057 / 64.057` | `75.321` | `54.694` | `67.921` | `83.645` | `1025.0` | `640.0 / 794.0` |
| `A1_S0_RULE_CTRL` | `64.310 ± 0.000` | `64.310 / 64.310 / 64.310` | `75.763` | `54.797` | `68.105` | `84.417` | `1102.0` | `705.0 / 805.0` |
| `A2_S0_M3_ONLINE` | `66.970 ± 0.007` | `66.962 / 66.977 / 66.972` | `79.447` | `56.613` | `68.863` | `87.501` | `1407.3` | `933.0 / 814.7` |
| `A3_KIN_LINK_CTRL` | **`68.525 ± 0.083`** | `68.438 / 68.604 / 68.533` | `79.177` | **`59.464`** | `71.990` | **`87.520`** | `1360.7` | `913.3 / 776.0` |
| `A4_ST_IDC_LINK` | `68.371 ± 0.092` | `68.408 / 68.267 / 68.439` | `79.062` | `59.280` | **`72.294`** | `87.518` | **`1354.0`** | `911.3 / 771.7` |
| `A5_ST_IDC_SPLIT_LINK` | `68.435 ± 0.171` | `68.519 / 68.238 / 68.548` | `79.242` | `59.263` | `71.841` | `87.510` | `1382.3` | `927.3 / 787.7` |

*(Full-precision source values in `yolox_val25_3seed_summary.csv` and `yolox_val25_3seed_aggregate.csv`.)*

### 2.3 Scientific Interpretation of Pillar 1
1. **`A2_S0_M3_ONLINE` gain is rock-solid across seeds and videos**: `A2` beats `A0` (`+2.913 HOTA`, `+4.126 DetA`, `+1.919 AssA`, `+3.856 MOTA`) and `A1` (`+2.660 HOTA`) on **`3/3` seeds** with near-zero seed variance (`std = 0.007`) and on **`25/25` sequences in every seed**. Note the known amodal trade-off: expanding occluded boxes increases dense-overlap exposure (`IDSW` rises `1025.0 -> 1407.3`, `high_overlap` `640 -> 933.0`), which is more than offset in `HOTA`/`AssA`/`DetA`/`MOTA`.
2. **Bounded lookahead linking (`A2 -> A3/A4/A5`) vs learned `ST-IDC` (`A3` vs `A4/A5`)**:
   - `A3_KIN_LINK_CTRL` achieves the highest 3-seed HOTA (`68.525 ± 0.083`, `+1.555` over `A2`) and highest AssA (`59.464`, `+2.851` over `A2`), outperforming `A4_ST_IDC_LINK` (`68.371 ± 0.092`) on `3/3` seeds in HOTA and `A5_ST_IDC_SPLIT_LINK` (`68.435 ± 0.171`) on mean HOTA (with `A5` slightly higher on seeds `{13, 73}` and lower on seed `37`).
   - `A4_ST_IDC_LINK` achieves the highest `IDF1` (`72.294`, `+0.303` over `A3`) and lowest total `IDSW` (`1354.0` vs `1360.7`) and `after_gap` IDSW (`771.7` vs `776.0`), trading `-0.115 DetA` / `-0.184 AssA` for slightly fewer global ID switches.
   - **Required boundary**: On `DanceTrack val25` with frozen `YOLOX-X`, **bounded lookahead linking (`<=60f`) explains the bulk of the `A2 -> A3/A4/A5` improvement** (`+1.555 HOTA`, `+2.851 AssA`, `+3.127 IDF1`), whereas `STIDCNet` (`A4/A5`) does **not** establish a HOTA advantage over the kinematic linking control `A3_KIN_LINK_CTRL`.

---

## 3. Pillar 2 (`Stage A1` -> Skipped `Stage C1/D`): `D-FINE-X` Shootout on `motion_dev8`

### 3.1 Held-Out `motion_dev8` Static `DetA` Shootout (Zero `val25` Access)

| Candidate | Resolution | Best Threshold | `motion_dev8` Static `DetA` | Delta vs `D0_YOLOX_TRAIN40` |
| :--- | :---: | :---: | ---: | ---: |
| `D0_YOLOX_TRAIN40` (anchor) | `800×1440` | `0.35` | **`87.049033`** (`DetRe 91.196`, `DetPr 92.784`, `LocA 92.779`) | `0.000000` |
| `D1_DFINE_X_ZEROSHOT` | `640×640` | `0.50` | `63.685874` | `-23.363159` |
| `D2_DFINE_X_M32_FT_640` | `640×640` | `0.60` | `75.387232` | `-11.661802` |
| `D2_DFINE_X_M32_FT_960` (1x fallback) | `960×960` | `0.60` | **`78.726636`** | **`-8.322398`** |

- Both `640×640` (`ep1_loss = 18.8008 -> ep6_loss = 16.4167`, `4,284` steps) and the single pre-registered `960×960` fallback (`ep1_loss = 19.1541 -> ep6_loss = 15.7137`, `4,284` steps) improved substantially over zero-shot (`+11.701` and `+15.041 DetA`), yet fell short of `D0_YOLOX_TRAIN40` (`87.049033`) by `-8.322398` (gate required `>= +0.50`).
- **Clean gate enforcement**: `Stage A1` recorded `passed = false`. Per `on_fail: SKIP_STAGE_C1_AND_D_CONTINUE_TO_STAGE_C2_SPORTSMOT_AND_STAGE_E`, `Stage C1` (`DanceTrack val25` D-FINE-X) and `Stage D` (`test35` CodaBench packaging) were cleanly skipped (`SKIPPED_STAGE_A1_NEGATIVE_GATE` / `SKIPPED_STAGE_C1_GATE_NOT_MET`, `auto_upload_executed = false`).

### 3.2 Nuance Against Over-Claiming
- **Do NOT claim `D-FINE-X` is inherently incapable on DanceTrack.** Under S37's bounded `Stage A1` budget, `D2_DFINE_X_M32_FT` trained strictly on `motion_train32` (`32` seqs) for only **`6` epochs** with **`stride=2`**, `effective_batch=24` (`17,129` frames/epoch, `4,284` optimizer steps, cosine LR `1e-5`/`1e-4`), and no MOT-specific mosaic/mixup/multi-scale schedule, at `640×640` or `960×960`. By contrast, `D0_YOLOX_TRAIN40` (`S26`) is a fully converged DanceTrack detector trained at `800×1440` on `train40` (which also includes `motion_dev8`, making `D0` in-sample on `motion_dev8` whereas `D2_m32` was out-of-sample).
- **What IS established**: Under the pre-registered `6`-epoch `stride=2` `motion_train32` budget (with `960×960` fallback), `D-FINE-X` cleanly failed the `+0.50 DetA` shootout gate on `motion_dev8` (`-8.322`), justifying termination of Pillar 2 before touching `val25` or `test35`.

---

## 4. Pillar 3 (`Stage C2`): `SportsMOT val45` Clean `Objects365+COCO -> SportsMOT train45` Benchmark

### 4.1 Provenance & Zero-Leakage Calibration
- `D-FINE-X` (`ustc-community/dfine-xlarge-obj2coco`) was fine-tuned strictly on SportsMOT (`40`-seq internal train for holdout calibration, then full `train45` for `val45` evaluation: `6` epochs, `stride=2`, `640×640`, `ep1_loss = 19.7306 -> ep6_loss = 15.5441`), with **zero external MOT datasets** and **zero `val45` peeking**.
- On the `5`-sequence `every 9th` SportsMOT holdout: static `DetA = 86.798955` (`th=0.65`, `DetRe = 92.0868`, `DetPr = 90.8729`, clearing `>= 72.0`). `SP_A0` `tau_det` sweep on `holdout5`: `0.40 -> 63.502`, `0.45 -> 63.472`, `0.50 -> 63.392`, `0.55 -> 63.800` -> locked `best_tau_det = 0.55`.

### 4.2 Official `SportsMOT val45` Results Across All 7 Arms (`Overall` 45 seqs & `Basketball / Football / Volleyball` 15 seqs each)

| Arm | Overall HOTA (`mean ± std`) | Overall DetA / AssA / IDF1 / MOTA / IDSW | CLEAR `high_overlap` / `after_gap` | Basketball HOTA (`15` seqs) | Football HOTA (`15` seqs) | Volleyball HOTA (`15` seqs) |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: |
| `SP_A0_PERSISTENT_SAM2` | `72.203 ± 0.000` | `79.135 / 65.940 / 79.192 / 89.735 / 629.0` | `202.0 / 528.0` | `75.106` | `67.944` | `74.552` |
| `SP_A1_RULE_CTRL` | `72.782 ± 0.000` | `79.839 / 66.406 / 79.637 / 90.841 / 640.0` | `204.0 / 525.0` | `75.780` | `68.316` | `75.349` |
| `SP_A2_M3_ZERO_SHOT_DANCE` | `77.081 ± 0.000` | `84.841 / 70.072 / 80.423 / 92.827 / 689.0` | `230.0 / 502.0` | `79.289` | `73.386` | `79.872` |
| `SP_A2_M3_INDOMAIN` | `77.316 ± 0.009` | `85.106 / 70.281 / 80.454 / 92.902 / 690.7` | `230.7 / 503.3` | `79.471` | `73.637` | `80.177` |
| `SP_A3_KIN_LINK_CTRL` | `78.069 ± 0.014` | `85.097 / 71.661 / 81.863 / 92.920 / 648.0` | `227.7 / 464.3` | `80.102` | `74.549` | `80.874` |
| `SP_A4_ST_IDC_LINK` | **`78.630 ± 0.038`** | `85.096 /` **`72.693`** `/` **`82.979`** `/` **`92.934`** `/` **`604.7`** | `223.3 /` **`424.7`** | `80.521` | **`75.167`** | **`81.604`** |
| `SP_A5_ST_IDC_SPLIT_LINK` | `78.571 ± 0.033` | `85.100 / 72.583 / 82.788 / 92.931 / 614.0` | `228.3 / 429.3` | **`80.677`** | `75.020` | `81.292` |

- **Per-seed `HOTA` (`13 / 37 / 73`)**:
  - `SP_A2_M3_INDOMAIN`: `77.320 / 77.322 / 77.306` (`3/3` seeds beat `SP_A0 = 72.203` and `SP_A1 = 72.782`; `+5.113 HOTA`, `+5.971 DetA`, `+4.342 AssA`, `+3.167 MOTA` over `SP_A0`; **`45/45` sequences positive in every seed**).
  - `SP_A3_KIN_LINK_CTRL`: `78.081 / 78.073 / 78.054`.
  - `SP_A4_ST_IDC_LINK`: `78.588 / 78.637 / 78.664` (`3/3` seeds beat `SP_A3` overall and in every sport stratum).
  - `SP_A5_ST_IDC_SPLIT_LINK`: `78.562 / 78.608 / 78.544` (`3/3` seeds beat `SP_A3` overall and in every sport stratum).

### 4.3 Core Scientific Findings in Pillar 3
1. **Zero-shot cross-domain transfer (`DanceTrack M3 -> SportsMOT`)**: Applying DanceTrack-trained `m3_train40_s73.pt` directly with **zero SportsMOT M3 training** (`SP_A2_M3_ZERO_SHOT_DANCE`) achieves **`77.081 HOTA`** (**`+4.878`** over `SP_A0`, `+4.300` over `SP_A1`), wins on **`45/45` sequences**, is positive in all 3 sports (`Basketball +4.183`, `Football +5.442`, `Volleyball +5.320`), and retains `95.4%` of the in-domain `M3` gain (`-0.235` vs `SP_A2_M3_INDOMAIN = 77.316`). This is direct evidence that the `12,292`-param `AmodalRefinerMLP` learns a transferable occlusion/geometry refiner rather than dataset-specific memorization.
2. **Complete Volleyball overhead-camera resolution**: Phase 1 (`s30_v2`) suffered negative Volleyball deltas under `y2`-perspective heuristics (`-0.836 / -1.145`). With zero `y2`-perspective assumption, `SP_A2_M3_INDOMAIN` improves Volleyball from `74.552` (`SP_A0`) to **`80.177`** (**`+5.624 HOTA`**, `+6.425 DetA`, `+4.884 AssA`, `+4.851 MOTA`), and `SP_A4_ST_IDC_LINK` reaches **`81.604`** (`+7.051` over `SP_A0`). Example Volleyball case (`v_0kUtTtmLaJA_c007`): `80.246 -> 87.159` (`+6.912 HOTA`, `FP 144 -> 63`, `FN 106 -> 25`, `Frag 38 -> 13`).
3. **Multi-seed learned linking (`ST-IDC`) beats kinematic control (`SP_A4` vs `SP_A3`)**:
   - On `SportsMOT val45`, `SP_A4_ST_IDC_LINK` (`78.630 ± 0.038 HOTA / 72.693 AssA / 82.979 IDF1`) outperforms `SP_A3_KIN_LINK_CTRL` (`78.069 ± 0.014 HOTA / 71.661 AssA / 81.863 IDF1`) by **`+0.560 HOTA`**, **`+1.032 AssA`**, **`+1.116 IDF1`**, and **`-43.33 IDSW`** across `3/3` seeds overall and in all 3 sports (`Basketball +0.419`, `Football +0.617`, `Volleyball +0.730`), while `SP_A5_ST_IDC_SPLIT_LINK` (`78.571 ± 0.033`) achieves the highest Basketball HOTA (`80.677`).
   - CLEAR `after_gap` IDSW drops from `528.0` (`SP_A0`) -> `503.3` (`SP_A2`) -> `464.3` (`SP_A3`) -> **`424.7`** (`SP_A4`, `-39.7` below `SP_A3`), bringing `SP_A4` total `IDSW` (`604.7`) even below `SP_A0` (`629.0`) despite `+5.961 DetA` and `+3.199 MOTA`.
   - Sequence-level honesty: `SP_A4` beats `SP_A3` on `21–22/45` sequences (ties `8–9/45`, loses `14–16/45`); e.g., on `v_G-vNjfx1GGc_c600` (`A2` worst gain `+1.461`), `SP_A4` adds another `+2.209` (`65.607 -> 67.815`), whereas on `v_i2_L4qquVg0_c007` (`A2` best gain `+8.352`), `SP_A4` (`82.080`) drops `-1.842` vs `SP_A2` (`83.923`).
4. **Live GPU 1 runtime & causality (`v_00HRwkvvjtQ_c011`, `734` frames)**:
   - Live batch=1 speed: `7.567 FPS` (`SP_A0`), `7.548 FPS` (`SP_A1`), `7.219 FPS` (`SP_A2_ZS`), `7.212 FPS` (`SP_A2_INDOMAIN`), `7.170 FPS` (`SP_A3`), `7.171 FPS` (`SP_A4`), `7.175 FPS` (`SP_A5`), all at **`3.745 GiB` peak VRAM** (limit `<= 22.0 GiB`).
   - Truncation causality (`200f` for `SP_A0..A2`, `260f -> 200f` for `SP_A3..A5`): **`0` exact diffs** across `1,993` rows (`max_lookahead_verified = 0` for `SP_A0..A2`, `60` for `SP_A3..A5`).

---

## 5. Supported Claims, Excluded Claims, & Threats to Validity

### 5.1 Supported Claims
1. **3-seed reproducibility of `Amodal-ST-SAM` on `DanceTrack val25` (`YOLOX-X`)**: `A2_S0_M3_ONLINE` (`66.970 ± 0.007`) robustly beats `A0` (`64.057`) and `A1` (`64.310`) on `3/3` seeds and `25/25` sequences/seed, and bounded lookahead linking (`A3/A4/A5`) adds a further `+1.40` to `+1.55 HOTA` (`+2.65` to `+2.85 AssA`, `+2.98` to `+3.43 IDF1`), with exact `seed 73` parity (`max_diff = 0.0`) against S36-rev2.
2. **Cross-benchmark generalization to `SportsMOT val45` under clean `Objects365+COCO -> train45` training**: `SP_A2_M3_INDOMAIN` (`77.316 ± 0.009`) improves over `SP_A0` (`72.203`) by `+5.113 HOTA` (`3/3` seeds, `45/45` seqs/seed) and resolves Phase 1's Volleyball regression (`+5.624 HOTA`, `74.552 -> 80.177`).
3. **Zero-shot cross-domain `M3` transfer (`DanceTrack -> SportsMOT`)**: `SP_A2_M3_ZERO_SHOT_DANCE` gains `+4.878 HOTA` (`72.203 -> 77.081`, `45/45` seqs, positive across Basketball, Football, and Volleyball) with zero SportsMOT M3 training.
4. **Learned `ST-IDC` linking advantage over kinematic control on `SportsMOT val45`**: `SP_A4_ST_IDC_LINK` beats `SP_A3_KIN_LINK_CTRL` by `+0.560 HOTA`, `+1.032 AssA`, `+1.116 IDF1`, and `-43.33 IDSW` (`-39.67 after_gap`) across `3/3` seeds overall and in all 3 sport strata, while maintaining `0`-diff bounded causality (`<=60f`).
5. **Clean negative-gate governance**: Under the pre-registered `6`-epoch `stride=2` `motion_train32` budget, `D-FINE-X` failed the `motion_dev8` `+0.50 DetA` gate (`78.727` vs `87.049`), and `Stage C1/D` were cleanly skipped with zero `val25`/`test35` leakage.

### 5.2 Unsupported / Excluded Claims
- **Excluded**: Any claim that `D-FINE-X + Amodal-ST-SAM` beats `SAM2MOT` or upgrades `DanceTrack val25/test35` (Stages `C1` and `D` were skipped).
- **Excluded**: Any claim that `D-FINE-X` is inherently incapable on DanceTrack (tested only under a `6`-epoch `stride=2` `motion_train32` budget without full-schedule MOT fine-tuning).
- **Excluded**: Any claim that `ST-IDC` (`A4/A5`) outperforms `A3_KIN_LINK_CTRL` in HOTA on `DanceTrack val25` (`YOLOX-X`), where `A3` (`68.525`) leads `A4` (`68.371`) and `A5` (`68.435`) in HOTA while `A4` leads only in `IDF1` (`72.294`) and lowest `IDSW` (`1354.0`).
- **Excluded**: Any direct cross-benchmark comparison ignoring detector differences (`DanceTrack` uses `YOLOX-X`; `SportsMOT` uses `Objects365+COCO -> SportsMOT train45` fine-tuned `D-FINE-X`).

### 5.3 Threats to Validity & Engineering Nuances
1. **Detector asymmetry**: `DanceTrack Stage B0` uses `YOLOX-X`, whereas `SportsMOT Stage C2` uses `D-FINE-X` fine-tuned on `SportsMOT train45`. Furthermore, in `Stage A1`, `D0_YOLOX_TRAIN40` was trained on `train40` (in-sample on `motion_dev8`) while `D2_DFINE_X_M32_FT` was trained strictly on `motion_train32` (out-of-sample on `motion_dev8`) for `6` epochs at `stride=2`.
2. **Preserved engineering fixes (out of `147` total guard attempts: `132` completed, `15` failed prior to fixes)**:
   - **Feature-builder alignment (`Stage B0`)**: Initial `Stage B0` attempt (`stage_b0_attempt1_feature_mismatch.json`) used a mismatched feature builder in `s37_amodal.py`, yielding `A2 = 57.143 ± 8.512` (`52.202 / 52.255 / 66.972`); fixed by delegating directly to `s36_amodal.build_features_from_cache_npz`.
   - **macOS AppleDouble `._*.jpg` filter**: `c2_dfine_cal40_ft_r1` crashed (`PIL.UnidentifiedImageError` on `sportsmot/train/v_-6Os86HzwCs_c003/img1/._000001.jpg`); fixed via `if not p.name.startswith("._")` in `s37_dfine_train.py`, `s37_dfine_infer.py`, and `s37_engine.py` (`_CleanImgDir`).
   - **Same-batch 2-cycle prevention (`s37_st_idc.py`)**: Added `resolve_root(ii) == resolve_root(jj)` guards in `link_tracklets_bounded` (lines 506–507, 551–552) to prevent transitive cycles within a sliding-window commit step.
   - **Transformers/DDP fixes (`a1_d1_*` / `a1_d2_*`)**: Added `use_kernels=False` + `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` (fixing HTTP 429 kernel hub error), top-level `DfineCollator` (fixing pickle error under `mp.spawn`), and `.float().cpu().numpy()` for `bfloat16` score tensors.
3. **Independent Reproduction**: `NOT_RUN` — this review audited exported artifacts, logs, and code only.

---

## 6. Recommended Next Action

- **Independent Reproduction Status**: `NOT_RUN`
- **Immediate Action**: Complete Stage E documentation handoff (`EXPERIMENT_AUDIT.md`, `CLAIMS_FROM_RESULTS.md`, `reports/README.md`, `docs/progress_log.md`, `docs/a2a/LATEST.md`) and **STOP for research/user review**.
- **Strict Prohibitions**: Do **NOT** auto-upload to CodaBench, do **NOT** auto-`git commit` or `git push`, and do **NOT** auto-launch `S38` without explicit research/user authorization (e.g., deciding whether to pursue a full-budget DanceTrack detector upgrade in S38 or consolidate the thesis on S36-rev2 + S37's 3-seed DanceTrack `YOLOX-X` and `SportsMOT val45` results).
