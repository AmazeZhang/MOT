# Independent Result-to-Claim Review: S30 v2 (`s30_sam2_pixel_visibility_distillation_v2_20261210`)

Verified directly against `/home/imc/yzy/MOT/manifests/protocols/s30_sam2_pixel_visibility_distillation_v2_20261210.yaml`, `/home/imc/yzy/MOT/docs/a2a/S30_V2_SAM2_PIXEL_VISIBILITY_DISTILLATION_TASK.md`, the immutable report bundle under `/home/imc/yzy/MOT/reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/`, and `/media/imc/data/mot-data/runs/s30_sam2_pixel_visibility_distillation_v2_20261210/`.

---

## `claim_supported`

**Overall Thesis/Promotion Verdict: `NOT_SUPPORTED` for closed-loop MOT improvement (`Claim 1 = FAIL`, `Claim 2 = NOT_MET`, `test35_packaging_trigger = false`); `SUPPORTED (WITH DISSOCIATION BOUNDARY)` for offline teacher-to-student pixel-visibility distillation alignment (`Claim 3 = PASS`) and custom zero-GT SAM2 frontier characterization (`TEACHER_YOLOX_SAM2_REF`).**

S30 v2 executed cleanly end-to-end (`COMPLETED_STAGE_E`; `7.191h <= 10.0h` wall, `33.776 <= 45.0` GPUh, `~0.64 GiB <= 35.0 GiB` disk, `report_verification.json = PASS` across `7,659` cells / `56` aggregate rows / `795` per-sequence rows, physical GPUs `0/5` untouched) and proved a **clear mechanistic dissociation**: distilling SAM 2.1 pixel-level visibility targets into the 356,482-param `B2_PAFPN_RT` visibility head achieves high offline fidelity against SAM 2.1 pseudo-masks (`L1: 0.4626 -> 0.1142`, `AUROC: 0.6676 -> 0.9605`), yet **fails to repair SportsMOT Volleyball (`-0.654` HOTA vs `B2_Y2`, `-1.490` vs `B1`) and degrades closed-loop association (`AssA` / `IDF1` / `IDSW`) relative to `B2_PAFPN_RT_Y2` on both SportsMOT (`AssA -2.907`, `IDSW +354.7`) and DanceTrack `val25` (`HOTA 59.121` vs `59.607`, `AssA -0.608`, `IDSW +106.3`).**

---

## `per_claim_verdicts`

### 1. `claim_1_sportsmot_cross_view_repair` — **`FAIL`**
Predeclared gates on SportsMOT `val45` (`45` seqs, seeds `13/37/73`, frozen S21 `CROSS_TRACKING_DETECTOR_TRANSFER`):
- **Volleyball `15` seqs:**
  - `B1_PAFPN_RT`: HOTA `68.225 ± 0.302` (`[67.876, 68.402, 68.397]`), AssA `62.821 ± 1.427`, DetA `74.193 ± 1.241`, IDF1 `72.019 ± 0.614`, MOTA `79.870 ± 1.874`, IDSW `330.7`, FP `7,658.0`, FN `4,015.3`.
  - `B2_PAFPN_RT_Y2`: HOTA `67.389 ± 0.247` (`[67.592, 67.113, 67.462]`), AssA `62.603 ± 1.730`, DetA `72.655 ± 1.984`, IDF1 `70.485 ± 0.644`, MOTA `77.279 ± 3.108`, IDSW `349.3`, FP `9,183.0`, FN `4,017.0`.
  - `B2_PAFPN_RT_SAM2_DISTILL`: HOTA `66.735 ± 0.608` (`[67.437, 66.404, 66.364]`), AssA `58.325 ± 1.639`, DetA `76.503 ± 2.114`, IDF1 `68.521 ± 0.668`, MOTA `82.714 ± 3.100`, IDSW `430.3`, FP `5,632.7`, FN `4,245.0`.
  - Gates: `volleyball_mean_delta_vs_y2 >= +0.80` -> **FAIL** (`-0.654`; per-seed `[-0.155, -0.709, -1.098]`); `volleyball_3of3_positive_vs_y2` -> **FAIL** (`0/3`); `volleyball_mean_vs_b1 >= -0.15` -> **FAIL** (`-1.490`; per-seed `[-0.439, -1.998, -2.033]`).
- **SportsMOT Overall (`45` seqs) & Other Strata:**
  - Overall (`45` seqs): `B1 58.171 ± 0.445` (`AssA 49.198`, `DetA 68.852`, `IDF1 58.974`, `MOTA 71.915`, `IDSW 1,899.7`, `FP 48,361.3`) vs `Y2 59.575 ± 0.500` (`AssA 51.708`, `DetA 68.705`, `IDF1 60.667`, `MOTA 71.399`, `IDSW 1,725.7`, `FP 50,017.0`) vs `SAM2_DISTILL 58.944 ± 0.293` (`AssA 48.801`, `DetA 71.281`, `IDF1 58.903`, `MOTA 75.552`, `IDSW 2,080.3`, `FP 36,536.7`).
  - Gates: `overall_3of3_positive_vs_b1` -> **PASS** (`+0.772` mean; per-seed `[+0.721, +0.475, +1.121]`, solely from basketball `+3.163`); `overall_mean_vs_y2 >= +0.30` -> **FAIL** (`-0.632`; per-seed `[-0.675, -0.264, -0.956]`, `0/3` positive).
  - Basketball (`15` seqs): `B1 55.982` | `Y2 59.256` | `SAM2 59.145` (`Δ vs Y2 = -0.111`, `[-0.876, +1.164, -0.623]`; `Δ vs B1 = +3.163`).
  - Football (`15` seqs): `B1 54.747` | `Y2 55.194` | `SAM2 54.147` (`Δ vs Y2 = -1.047`, `[-0.584, -1.464, -1.093]`; `Δ vs B1 = -0.599`).
  - Controls: `B0_OCSORT_USEBYTE = 38.186` (`FP=561,425`, `MOTA=-99.89`), `B0_KALMAN_MATCHED = 39.917` (`FP=416,380`, `MOTA=-52.92`).
- **Mechanism Behind the DetA/MOTA-Up vs. AssA/IDSW-Down Pattern:** Direct inspection of `evaluation_receipt.json` shows `SAM2` `STRICT_HIGH_EMIT` holdout calibration selected `HIGH = 0.58` on all 3 SportsMOT seeds (`[0.55, 0.58, 0.46/0.38]`), whereas all 3 `B1` and all 3 `Y2` seeds selected `HIGH = 0.51` (`[0.55, 0.51, 0.46/0.38]`). Raising the high-confidence detection gate from `0.51` to `0.58` pruned `13,480.3` cross-domain S21 FPs vs `Y2` (`-27.0%`), mechanically inflating `DetA` (`+2.576` overall; `+4.334` basketball, `+3.847` volleyball) and `MOTA` (`+4.154` overall; `+7.617` basketball, `+5.435` volleyball) at a `+849.0` FN cost. Despite cleaner detections, association worsened across **all three** sport strata (`AssA`: `-3.200` basketball, `-1.736` football, `-4.278` volleyball; `IDSW`: `+142.0`, `+131.7`, `+81.0`).

### 2. `claim_2_dancetrack_val25_confirmation` — **`NOT_MET`**
Predeclared gates on DanceTrack `val25` (`25` seqs, `25,508` frames):
- `B1_PAFPN_RT` (reused S27): HOTA `57.064 ± 0.115`, AssA `40.758 ± 0.279`, DetA `80.186 ± 0.241`, IDF1 `56.880 ± 0.346`, MOTA `89.624 ± 0.006`, IDSW `2,319.0`.
- `B2_PAFPN_RT_Y2` (reused S27): HOTA `59.607 ± 0.583` (`[59.473, 59.103, 60.246]`), AssA `44.345 ± 0.901`, DetA `80.435 ± 0.161`, IDF1 `59.716 ± 1.029`, MOTA `89.739 ± 0.037`, IDSW `2,104.7`.
- `B2_PAFPN_RT_SAM2_DISTILL` (new S30 v2): HOTA `59.121 ± 0.141` (`[59.190, 58.958, 59.214]`), AssA `43.737 ± 0.266`, DetA `80.231 ± 0.214`, IDF1 `59.109 ± 0.532`, MOTA `89.685 ± 0.004`, IDSW `2,211.0`.
- **Gate Check:**
  - `PASS_IMPROVED`: **FAIL** — `59.121 < 60.10`, and `Δ vs B1 = +2.057 < +2.50` (`[+2.252, +1.795, +2.123]`, `3/3` positive). GPU 1 speed **PASS**: `[19.269, 19.267, 19.248]` FPS (`19.261` mean `>= 18.0`, `0.755 GiB` VRAM, decode excluded).
  - `PASS_PARITY_WITH_VOLLEYBALL_REPAIR`: **FAIL** — `claim_1` failed AND `59.121 < 59.50`.
  - Relative to S27 `B2_PAFPN_RT_Y2`: `-0.487` HOTA (`[-0.283, -0.145, -1.033]`, `0/3` seeds beat Y2), `-0.608` AssA, `-0.607` IDF1, `+106.3` IDSW — with identical `HIGH=0.35, LOW=0.30` thresholds (`calibration = [0.55/0.25/0.40, 0.35, 0.30]`) and matched `DetA` (`80.231` vs `80.435`).
  - `test35_packaging_trigger`: **`false`** (`test35_submissions.json: NOT_TRIGGERED`, zero CodaBench ZIPs packaged).
  - Compatibility note: reused S27 `seed13` retains S26 non-strict calibration whereas S30 v2 `SAM2` and S27 `seeds 37/73` use `STRICT_HIGH_EMIT`.

### 3. `claim_3_visibility_mechanism` — **`PASS` (Offline Pseudo-Mask Alignment Only)**
Held-out 11-sequence `val` offline audit (`5` DanceTrack + `6` SportsMOT, `6,147,099` pooled cells across 3 seeds; `716,331` Volleyball cells):
- **Overall (`6,147,099` cells):** `Y2` -> `SAM2_DISTILL`: L1 `0.4626 -> 0.1142` (`-75.3%`), BCE `1.7088 -> 0.3474` (`-79.7%`), Pearson `r` `0.2584 -> 0.8899`, AUROC `0.6676 -> 0.9605` (binarized at SAM2 soft visibility `>= 0.50`), mean prediction `0.8044 -> 0.3959` vs SAM2 reference mean `0.4080`.
- **Volleyball (`716,331` cells):** `Y2` -> `SAM2_DISTILL`: L1 `0.4931 -> 0.1083` (`-78.0%`), BCE `1.8520 -> 0.3394`, Pearson `r` `0.2450 -> 0.8903`, AUROC `0.6744 -> 0.9620`, mean prediction `0.8405 -> 0.3830` vs SAM2 reference mean `0.3928`.
- **Gate Check:** `volleyball_lower_l1: true`, `overall_higher_auroc: true`, `all_primary_metrics_better: true`.
- **Crucial Boundary:** This proves only that the lightweight student head accurately fits and generalizes SAM 2.1's offline pixel pseudo-visibility distribution on held-out sequences. It does **not** validate human pixel-mask GT accuracy, and because `B2_PAFPN_RT` uses `logits.sigmoid()` both to normalize spatial token pooling and to scale `quality` (`logits.sigmoid().mean(1) ~ 0.40` vs `~0.80` for Y2), sharper foreground sparsity (`~40%` of box area) empirically **hurts** closed-loop association (`AssA` down in both domains).

### 4. `TEACHER_YOLOX_SAM2_REF` Frontier — **Verified Zero-GT Custom Baseline**
- **DanceTrack `val25` (`25` seqs, `25,508` frames, zero GT, frozen S26 YOLOX-X `conf >= 0.45`, causal 150-frame chunks with 1-frame mask carry, Hungarian mask-to-box IoU `>= 0.30`, spawn `conf >= 0.60`, `max_age=30`):**
  - `30.346 HOTA`, `79.575 DetA`, `11.665 AssA`, `22.944 IDF1`, `52.332 MOTA`, `83,115 IDSW`, `6,971 FP`, `17,237 FN`, `4,796 Frag`.
- **Physical GPU 1 Efficiency Profile (`dancetrack0004`, `1,203` frames, `732.70s`):**
  - `1.642 FPS` (`561.202 ms/frame` online excluding warmup/chunk init), `5.114 GiB` summed peak VRAM (`4.397 GiB` SAM2 + `0.716 GiB` YOLOX-X).
- **Critical Boundaries:**
  1. Custom minimal zero-GT SAM2 mask-propagation tracker without Kalman motion prediction, appearance ReID recovery, or occlusion-aware memory management — **not** an upper bound or reproduction of published SAM2MOT (which achieves strong performance via heuristic track/occlusion management).
  2. FPS timing boundary differs from the student benchmark (`decode + IPC + chunk loading included` for Teacher `1.642 FPS` vs `file decode excluded` for Student `19.261 FPS`), though the >10x latency gap (`561.2 ms` vs `51.9 ms`) and ~6.8x VRAM gap (`5.114 GiB` vs `0.755 GiB`) remain clear.

---

## `what_results_support`

1. **Pixel-visibility distillation fidelity:** Replacing heuristic `y2` box-occlusion supervision with SAM 2.1 exclusive pixel-ownership supervision enables a `356,482`-param PAFPN-RT head (`0.755 GiB` VRAM, `19.261 FPS` on GPU 1, zero SAM2 runtime cost) to closely match SAM 2.1 visibility maps on held-out validation videos (`L1 0.4626 -> 0.1142`, `AUROC 0.6676 -> 0.9605`, `Pearson r 0.2584 -> 0.8899`).
2. **Controlled negative finding (dissociation):** Under identical architecture, training schedule, loss weights, and seeds (`13/37/73`), better pixel-level visibility supervision does **not** improve closed-loop MOT association over heuristic box-occlusion supervision (`Y2`) on either DanceTrack `val25` (`-0.487` HOTA, `-0.608` AssA) or SportsMOT `val45` (`-0.632` HOTA, `-2.907` AssA), and fails to eliminate the negative `B2 - B1` gap on SportsMOT Volleyball (`-1.490` HOTA).
3. **Efficiency–accuracy separation vs. naive online SAM2 propagation:** On frozen S26 detections, the lightweight learned student (`59.121 HOTA`, `19.261 FPS`, `0.755 GiB`) decisively outperforms a minimal zero-GT causal SAM2 mask-propagation tracker (`30.346 HOTA`, `1.642 FPS`, `5.114 GiB`) in both association stability (`83,115` vs `2,211.0` IDSW) and compute cost.

---

## `what_results_dont_support`

1. Any claim that SAM 2.1 pixel-visibility distillation improves MOT tracking accuracy over `B2_PAFPN_RT_Y2` or repairs SportsMOT Volleyball (`0/3` seeds beat `Y2` or `B1` on Volleyball; `0/3` beat `Y2` on SportsMOT overall or DanceTrack `val25`).
2. Any claim that SportsMOT `DetA (+2.576)` / `MOTA (+4.154)` gains reflect superior visibility representation alone — they are confounded by `STRICT_HIGH_EMIT` calibration shifting `HIGH` from `0.51` (`B1`/`Y2`) to `0.58` (`SAM2`), trading `-13,480.3` FP for `+849.0` FN while `AssA` fell `-2.907`.
3. Any claim that `TEACHER_YOLOX_SAM2_REF` (`30.346 HOTA`) represents the ceiling of SAM 2.1-based MOT or published SAM2MOT, or that student vs. teacher FPS (`19.261` vs `1.642`) share an identical decode-excluded timing harness.
4. Any claim of human pixel-GT visibility accuracy or statistical significance across correlated `7x7` cells (`6,147,099` cells from `11` sequences).

---

## `missing_evidence`

- **Fixed-threshold ablation (`HIGH=0.51` forced on `SAM2` on SportsMOT):** Without re-evaluating `SAM2` at `HIGH=0.51`, the exact split between calibration shift (`0.58` vs `0.51`) and learned representation in SportsMOT `DetA`/`MOTA` vs `AssA` is inferred from `evaluation_receipt.json` rather than isolated experimentally (not needed for the gate decision, since `SAM2` failed even with `0.58`, and DanceTrack had matched `HIGH=0.35`).
- **Diagnostic separation of spatial pooling vs. `det_quality` down-weighting:** S30 v2 couples `logits.sigmoid()` into both spatial token normalization (`~40%` support vs `~80%`) and temporal/pair `quality`; current logs do not isolate which coupling caused `AssA` regression.
- **Full-benchmark `test35` evaluation & independent reproduction:** Intentionally withheld because `test35_packaging_trigger` evaluated `false`; `independent_reproduction` remains `false`.

---

## `suggested_claim_revision`

- **Retire the S30 pixel-visibility distillation claim as a positive tracking innovation.** Record S30 v2 in the thesis/paper as a **cleanly controlled negative/diagnostic result** proving that:
  1. Box-occlusion supervision (`Y2`) vs. pixel-segmentation distillation (`SAM2`) is **not** the bottleneck in `B2_PAFPN_RT` (`AssA` drops `-0.608` on DanceTrack and `-2.907` on SportsMOT despite `0.9605` AUROC alignment);
  2. On coarse `7x7` PAFPN grids where `logits.sigmoid()` drives both spatial pooling support and track-quality weighting, sparsifying visibility to human-silhouette foreground (`~0.40` mean) weakens association stability compared with coarse box-occlusion masks (`~0.80` mean).
- Frame `TEACHER_YOLOX_SAM2_REF` strictly as a **minimal zero-GT causal SAM2 mask-propagation baseline on frozen S26 detections** (`30.346 HOTA`, `1.642 FPS`, `5.114 GiB`), explicitly contrasting it against full heuristic SAM2MOT designs and noting the decode-inclusive timing boundary.

---

## `exact_next_action`

1. **Close the S30 SAM2 pixel-visibility distillation route with `NO_PROMOTION / STOP_ROUTE` (no rescue tuning on `S30`, no `test35` packaging/submission).**
2. Finalize the S30 v2 audit artifacts (`EXPERIMENT_AUDIT.md`, `CLAIMS_FROM_RESULTS.md`) and update `reports/README.md`, `docs/progress_log.md`, and `docs/a2a/LATEST.md` to record `B2_PAFPN_RT_Y2` (`59.607 ± 0.583` on DanceTrack `val25`; `59.575 ± 0.500` on SportsMOT `val45`) as remaining unbeaten by `SAM2_DISTILL`, and pivot thesis effort to a genuinely distinct mechanism rather than further visibility-target engineering on `B2_PAFPN_RT`.
