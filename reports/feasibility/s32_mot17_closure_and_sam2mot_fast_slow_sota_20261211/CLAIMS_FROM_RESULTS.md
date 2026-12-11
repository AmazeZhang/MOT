# Independent Result-to-Claim Review: S32 (`s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211`)

- **Run / Protocol ID**: `s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211` (`version: 1`, frozen task [S32_MOT17_CLOSURE_AND_SAM2MOT_FAST_SLOW_SOTA_TASK.md](../../docs/a2a/S32_MOT17_CLOSURE_AND_SAM2MOT_FAST_SLOW_SOTA_TASK.md), protocol [s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211.yaml](../../manifests/protocols/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211.yaml))
- **Review Basis (Read-Only Independent Verification)**: Directly verified against raw TrackEval outputs (`/media/imc/data/mot-data/runs/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/official/mot17/bundle.json`, `seqmap.txt`, `official/*/pedestrian_summary.txt`), `mot17_heads/*/*/*/plain/calibration/*/summary.json`, `/media/imc/data/mot-data/third_party/SAM2MOT/` (`README.md`, directory listing), and all S32 report files (`README.md`, `decision.json`, `part1_decision.json`, `part2_sam2mot_blocker.json`, `seed_summary.csv`, `three_benchmark_summary.csv`, `aggregate_metrics.csv`, `per_sequence_metrics.csv`, `learning_curves.csv`, `checkpoint_selection.json`, `diagnostics.json`, `cases.jsonl`, `test35_submissions.json`, `execution_terminal.json`, `preflight.json`, `stage_a2_gate.json`, `checks.json`, `report_verification.json`).
- **Terminal Execution Status**: `PARTIAL_PART1_COMPLETED_PART2_BLOCKED` (`0.265660 h` wall clock, `1.027512 GPUh`, `1.8585 GB` / `1.731 GiB` additional disk; physical GPUs `0` and `5` excluded across all `14` guarded launches; base MOT environment `310` packages unchanged; `independent_reproduction: NOT_RUN`). All `14` completed `aggregate_metrics.csv` rows match raw `bundle.json` `COMBINED_SEQ` metrics to `< 1e-12`, and all `138` `learning_curves.csv` rows are finite.

---

## 1. `claim_supported` (Overall Thesis / Promotion Verdict)

**Overall Verdict: SPLIT — `SUPPORTED (WITH BOUNDED SCOPE)` for Part 1 (`MOT17-val-half` Chapter 3 three-benchmark closure) vs. `NOT_RUN / BLOCKED_UNAVAILABLE_SAM2MOT_CODE` for Part 2 (`70+` SAM2MOT SOTA / D1 / D2 / `test35`).**

1. **Part 1 (`MOT17-val-half`, `7` FRCNN sequences, `2,659` val frames, plain `PolicyTracker STRICT_HIGH_EMIT` only, `14/14` scored groups)**: **SUPPORTED within protocol boundaries.** Both predeclared Part 1 promotion gates passed (`b2_indomain_beats_b1_indomain_mean_positive = true` at `+0.391380` HOTA across `3/3` seeds; `b2_transfer_beats_b1_transfer_mean_positive = true` at `+0.185448` HOTA across `2/3` seeds), and both `B2` lanes beat `B0_OCSORT_USEBYTE` (`+0.916` / `+0.885` HOTA) and `B0_KALMAN_MATCHED` (`+1.025` / `+0.995` HOTA). This cleanly completes the three-benchmark evaluation suite (`DanceTrack val25` + `SportsMOT val45` + `MOT17-val-half`) for the Chapter 3 lightweight `356K` `B2_PAFPN_RT` (`Y2`) appearance + visibility head, while revealing a clear, physically coherent **diminishing-gain gradient** from motion/occlusion-dominated benchmarks (`+2.544` DanceTrack, `+1.404` SportsMOT) to detector/linear-motion-dominated `MOT17-val-half` (`+0.391` in-domain / `+0.185` calibrated transfer).
2. **Part 2 (Official `TripleJoy/SAM2MOT` + D1 Re-entry + D2 Fast-Slow + D3 `test35`)**: **NOT SUPPORTED / NOT RUN (`BLOCKED_UNAVAILABLE_SAM2MOT_CODE`).** The cloned official repository `/media/imc/data/mot-data/third_party/SAM2MOT` at commit `7bdae12c1ba27f5cb2d2ea069dda2d53a2d0247f` contains **zero Python tracking modules** (`['.gitignore', 'LICENSE', 'README.md', 'assets/demo-image.png', 'assets/framework.png']`; `README.md` lines 23–24 state `"Incoming: We will release our code soon. Stay tuned."`). Following `graceful_sam2mot_blocker_policy`, Stage A2 halted cleanly without fabricating an unofficial script; Stages A2, C, D1, D2, and D3 are all `BLOCKED_NOT_RUN` (`0` scores, `0` FPS/VRAM profiles, `0` `test35` ZIPs).

---

## 2. `per_claim_verdicts`

### A. Part 1 — `MOT17-val-half` In-Domain Lane (`MOT17-train-half` 6-epoch fit, `402`-frame train-tail calibration)

All `6` in-domain fits (`3` `B1_PAFPN_RT` `356,353` params + `3` `B2_PAFPN_RT` `356,482` params; `2,178` steps / `6,522` samples / fixed epoch `6` checkpoint) used strictly the S31 `MOT17` half-split (`2,657` train-half / `2,659` val-half frames) and clean zero-val-overlap `bytetrack_ablation.pth.tar` (`sha256: 26cb8d28...`; `bytetrack_x_mot17.pth.tar` and `Hybrid-OC` strictly excluded). Calibration on all `6` in-domain seeds converged to identical thresholds `[0.55, 0.35, 0.30]` on the `402`-frame (`last 15%`) train-half tail.

| Condition (`MOT17-val-half`, `COMBINED_SEQ`) | HOTA (mean ± std) | AssA (mean ± std) | DetA (mean ± std) | IDF1 (mean ± std) | MOTA (mean ± std) | IDSW (mean) | FP / FN / Frag (mean) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `B0_OCSORT_USEBYTE` (`n=1`) | `61.797750 ± 0.000` | `64.814740 ± 0.000` | `59.662294 ± 0.000` | `71.730510 ± 0.000` | `63.050960 ± 0.000` | `268.0` | `7758.0 / 11942.0 / 643.0` | Shared Byte+OC control |
| `B0_KALMAN_MATCHED` (`n=1`) | `61.688226 ± 0.000` | `64.047080 ± 0.000` | `60.053259 ± 0.000` | `71.934254 ± 0.000` | `65.574923 ± 0.000` | `301.0` | `4816.0 / 13487.0 / 873.0` | Shared zero-app control |
| `B1_PAFPN_RT_INDOMAIN` (`s=13,37,73`) | `62.322102 ± 0.065109` | `65.194130 ± 0.098598` | `60.227760 ± 0.022657` | `72.245590 ± 0.170206` | `65.819178 ± 0.011256` | `243.67` | `4860.7 / 13367.7 / 880.3` | Beats B0 controls |
| `B2_PAFPN_RT_INDOMAIN` (`s=13,37,73`) | **`62.713482 ± 0.143349`** | **`65.929449 ± 0.262126`** | `60.282948 ± 0.033770` | **`72.739989 ± 0.253959`** | `65.814243 ± 0.042209` | `245.00` | `4853.3 / 13376.3 / 872.3` | **SUPPORTED (Gate PASS)** |

- **Paired Seed Deltas (`B2_INDOMAIN − B1_INDOMAIN`, seeds `13 / 37 / 73`)**:
  - **HOTA**: **`+0.391380`** mean (`[+0.437814, +0.272524, +0.463802]`, **`3/3` positive**; gate `mean > 0` = **PASS**).
  - **AssA**: **`+0.735319`** mean (`[+0.832361, +0.490803, +0.882792]`, `3/3` positive).
  - **DetA**: `+0.055188` mean (`[+0.064474, +0.040030, +0.061059]`).
  - **IDF1**: **`+0.494399`** mean (`[+0.661005, +0.354944, +0.467247]`, `3/3` positive).
  - **MOTA**: `-0.004934` mean (`[-0.040709, +0.012953, +0.012953]`, flat).
  - **IDSW**: **`+1.333333`** mean (`[+8, +6, -10]`; `B2 = 245.0` vs `B1 = 243.67`, effectively flat, though both beat `B0_OCSORT_USEBYTE 268` and `B0_KALMAN_MATCHED 301`).
- **Comparison vs. Motion Controls**: `B2_PAFPN_RT_INDOMAIN` beats `B0_OCSORT_USEBYTE` by **`+0.915732` HOTA / `+1.114708` AssA / `+1.009479` IDF1 / `-23.0` IDSW** (trading `-2,904.7` FP for `+1,434.3` FN, `MOTA +2.763`), and beats `B0_KALMAN_MATCHED` by **`+1.025256` HOTA / `+1.882368` AssA / `+0.805735` IDF1 / `-56.0` IDSW**.
- **Per-Video Breakdown (`diagnostics.json`, 3-seed mean)**: **`6` wins / `0` ties / `1` loss**.
  - Wins: `MOT17-11-FRCNN` (`+1.759102` HOTA / `+3.194326` AssA, best), `MOT17-10-FRCNN` (`+1.482079` / `+2.731840`), `MOT17-05-FRCNN` (`+1.093388` / `+2.080981`), `MOT17-04-FRCNN` (`+0.100209` / `+0.162051`), `MOT17-02-FRCNN` (`+0.054885` / `+0.117898`), `MOT17-13-FRCNN` (`+0.024261` / `+0.040019`).
  - Sole loss: `MOT17-09-FRCNN` (`-0.361379` HOTA / `-0.747466` AssA, worst).
  - **Verdict**: Clean, consistent positive evidence (`3/3` seeds, `6/7` sequences) that the `Y2` visibility-conditioned head adds genuine association/coherence value (`AssA +0.735`, `IDF1 +0.494`) even on MOT17 under clean `bytetrack_ablation` detections, while **not** improving raw `IDSW` count over `B1` (`+1.33`).

---

### B. Part 1 — `MOT17-val-half` Calibrated Transfer Lane (DanceTrack S27 Weights -> `402`-Frame MOT17 Train-Tail Calibration)

| Condition (`MOT17-val-half`, `COMBINED_SEQ`) | HOTA (mean ± std) | AssA (mean ± std) | DetA (mean ± std) | IDF1 (mean ± std) | MOTA (mean ± std) | IDSW (mean) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `B1_PAFPN_RT_TRANSFER` (`s=13,37,73`) | `62.497280 ± 0.330612` | `65.590803 ± 0.624055` | `60.208082 ± 0.085327` | `72.567451 ± 0.556049` | `65.795122 ± 0.076474` | `267.33` | Calibrated transfer control |
| `B2_PAFPN_RT_TRANSFER` (`s=13,37,73`) | **`62.682728 ± 0.559391`** | **`65.874793 ± 1.234425`** | `60.282536 ± 0.045901` | **`72.792507 ± 0.921119`** | `65.748245 ± 0.095871` | `274.67` | **SUPPORTED WITH VARIANCE & PROVENANCE CAVEATS (Gate PASS)** |

- **Paired Seed Deltas (`B2_TRANSFER − B1_TRANSFER`, seeds `13 / 37 / 73`)**:
  - **HOTA**: **`+0.185448`** mean (`[+0.671434, -0.454634, +0.339544]`, only **`2/3` seeds positive**; gate `mean > 0` = **PASS**).
  - **AssA**: **`+0.283990`** mean (`[+1.222843, -1.067334, +0.696462]`).
  - **DetA**: `+0.074454` mean; **IDF1**: `+0.225057` mean (`[+1.252963, -1.037381, +0.459588]`); **MOTA**: `-0.046877` mean; **IDSW**: **`+7.333333`** mean (`[-22, +18, +26]`).
- **Comparison vs. Controls**: `B2_TRANSFER` beats `B0_OCSORT_USEBYTE` (`+0.884978` HOTA, `+1.060053` AssA, `IDSW +6.67`) and `B0_KALMAN_MATCHED` (`+0.994502` HOTA, `+1.827713` AssA, `IDSW -26.33`).
- **Per-Video Breakdown (`diagnostics.json`, 3-seed mean)**: **`5` wins / `0` ties / `2` losses**.
  - Wins: `MOT17-11-FRCNN` (`+2.551228` HOTA / `+5.043902` AssA, best), `MOT17-10-FRCNN` (`+0.809153` / `+1.631248`), `MOT17-13-FRCNN` (`+0.786457` / `+1.099684`), `MOT17-09-FRCNN` (`+0.562690` / `+0.755415`), `MOT17-05-FRCNN` (`+0.356875` / `+0.740524`).
  - Losses: `MOT17-04-FRCNN` (`-0.339788` HOTA / `-0.753464` AssA, worst), `MOT17-02-FRCNN` (`-0.229404` HOTA / `-0.671391` AssA).
- **Mandatory Caveats on Seed 37 Regression, Calibration & Exposure**:
  1. **Seed 37 reversal (`-0.454634` HOTA / `-1.067334` AssA)**: Calibration summaries show `transfer_B1_s37` selected `[0.55, 0.43, 0.38]` while `transfer_Y2_s37` selected `[0.55, 0.35, 0.30]`, and `B2` regressed sharply on `MOT17-11-FRCNN` (`66.305 -> 62.245`, `-4.060`), `MOT17-04-FRCNN` (`-1.134`), and `MOT17-09-FRCNN` (`-0.870`). Thus transfer variance is `~4x` larger than in-domain (`std 0.559` vs `0.143`) and not uniformly positive across seeds.
  2. **`402`-frame calibration (NOT zero-label transfer)**: Calibration summaries (`mot17_heads/*/*/plain/calibration/*/summary.json`) confirm all transfer arms tuned `(w_app, high_min, low_min)` against **target-domain GT** on the `402`-frame (`last 15%`) `MOT17-train-half` suffix (`target_domain_calibration_GT = true`, despite a legacy `s26_trackers.calibrate` console print stating `640` frames). Moreover, `B1` transfer selected varied thresholds (`[0.55,0.51,0.46]`, `[0.55,0.43,0.38]`, `[0.40,0.35,0.30]`) whereas `B2` transfer selected `[0.55,0.43,0.38]` (s13, s73) and `[0.55,0.35,0.30]` (s37).
  3. **S26 upstream MOT17 pretraining exposure**: Per `preflight.json` and `part1_decision.json`, the reused S27 DanceTrack head weights (`dance_B1/Y2_s{13,37,73}`) were trained on S26 Dance PAFPN features extracted from a YOLOX-X detector whose upstream lineage included historical full-MOT17 pretraining. Therefore, **only the `INDOMAIN` lane uses strictly clean `bytetrack_ablation` lineage**; the `TRANSFER` lane carries historical upstream MOT17 detector-feature exposure.

---

### C. Three-Benchmark Consistency Summary (`three_benchmark_summary.csv` — S27 + S30 v2 + S32 Part 1)

| Benchmark (`val` split, `3`-seed `B1` vs `B2_Y2`) | `B0_OCSORT_USEBYTE` HOTA | `B1_PAFPN_RT` HOTA | `B2_PAFPN_RT_Y2` HOTA | `Δ HOTA (B2 − B1)` | `Δ AssA (B2 − B1)` | `Δ IDF1 (B2 − B1)` | `Δ IDSW (B2 − B1)` | `Δ HOTA (B2 − B0_OC)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **DanceTrack `val25`** (`S27_reused`, 25 seqs) | `54.547` | `57.064 ± 0.115` | **`59.607 ± 0.583`** | **`+2.544`** (`3/3`) | **`+3.587`** | `+2.835` | `-214.3` | `+5.061` |
| **SportsMOT `val45`** (`S30v2_reused`, 45 seqs) | `38.186` | `58.171 ± 0.445` | **`59.575 ± 0.500`** | **`+1.404`** (`3/3`) | **`+2.510`** | `+1.693` | `-174.0` | `+21.390` |
| **MOT17 `val-half` In-Domain** (`S32_part1_new`, 7 seqs) | `61.798` | `62.322 ± 0.065` | **`62.713 ± 0.143`** | **`+0.391`** (`3/3`) | **`+0.735`** | `+0.494` | `+1.3` | `+0.916` |
| **MOT17 `val-half` Calibrated Transfer** (`S32_part1_new`, 7 seqs) | `61.798` | `62.497 ± 0.331` | **`62.683 ± 0.559`** | **`+0.185`** (`2/3`) | **`+0.284`** | `+0.225` | `+7.3` | `+0.885` |

- **Verdict — `SUPPORTED` as a coherent cross-benchmark pattern with an explicit diminishing-gain boundary:**
  1. Across all three benchmarks, `B2_PAFPN_RT_Y2` achieves higher 3-seed mean HOTA, AssA, and IDF1 than both `B1_PAFPN_RT` and both `B0` motion controls (`B0_OCSORT_USEBYTE`, `B0_KALMAN_MATCHED`).
  2. **Clear domain-regime gradient**: Gains are largest where targets look homogeneous and motion is nonlinear with frequent group crossovers (**DanceTrack `+2.544` HOTA / `+3.587` AssA**), moderate on mixed-camera team sports (**SportsMOT `+1.404` HOTA / `+2.510` AssA**, note `B0` collapses on S21 uncalibrated detector FPs while `B1/B2` filter FPs via calibrated `HIGH`), and smallest on pedestrian scenes with largely linear motion and distinctive clothing (**MOT17-val-half `+0.391` in-domain / `+0.185` transfer**), where `B2`'s edge concentrates on dynamic/crowded moving-camera sequences (`MOT17-11-FRCNN +1.759`, `MOT17-10-FRCNN +1.482`, `MOT17-05-FRCNN +1.093`).
  3. **Strict separation from rejected S30/S31 branches**: All positive three-benchmark claims apply **exclusively** to plain `PolicyTracker (STRICT_HIGH_EMIT) + B2_PAFPN_RT_Y2` (geometric box-occlusion `Y2` target). They do **NOT** transfer to S30 `B2_PAFPN_RT_SAM2_DISTILL` (`-0.487` Dance / `-0.632` Sports vs `Y2`), S31 `B2_PAFPN_RT_SAM2_OCC_ONLY` (`-1.025` Dance / `-0.463` Sports vs `Y2`), or S31 `Hybrid-OC` (`-0.821` Sports vs `Y2`, failed Dance `60.40` gate, crashed MOT17 calibration).

---

### D. Part 2 — Official `TripleJoy/SAM2MOT` (`70+` Anchor), D1 Re-entry, D2 Fast-Slow, and D3 `test35`

| Condition / Stage | Planned Role | Actual Status | Verified Facts | Verdict |
|---|---|---|---|---|
| `SAM2MOT_OFFICIAL_YOLOX` (Stage A2 + Stage C) | `70+` anchor on S26 YOLOX-X (`val25`) | **`BLOCKED_NOT_RUN`** | Cloned `TripleJoy/SAM2MOT` (`7bdae12c1ba27f5cb2d2ea069dda2d53a2d0247f`); `0` Python files in repo (`README.md` says code coming soon). `sam2.1_hiera_large.pt` (`898,083,611` B) & `sam2.1_hiera_small.pt` ready on disk; `sam2` env (`2.5.1+cu121`) intact. | **`BLOCKED_NOT_RUN`** |
| `SAM2MOT_PLUS_B1_REENTRY` & `SAM2MOT_PLUS_B2_REENTRY` (D1) | Gap `[2, 60]` re-entry gallery inside `SAM2MOT` | **`BLOCKED_NOT_RUN`** | Depends on Stage C; `0` val25 runs, `0` calibrations, `0` FPS/VRAM measurements. | **`BLOCKED_NOT_RUN`** |
| `SMP_MARGIN_ONLY_CTRL` & `FAST_SLOW_VIS_GATED_SAM2` (D2) | `<= 15%` SAM2 fast-slow arbitration vs margin-only SMP | **`BLOCKED_NOT_RUN`** | Grouped under Stage D; `0` val25 runs, `0` calibrations, `0` FPS/VRAM measurements. | **`BLOCKED_NOT_RUN`** |
| `test35` CodaBench ZIPs (D3) | Conditional packaging if D1 or D2 passes | **`NOT_TRIGGERED`** | `test35_submissions.json`: `status = "NOT_TRIGGERED"`, `uploaded = false`, `packages = []`. | **`NOT_TRIGGERED`** |

---

## 3. `what_results_support`

1. **Completed, leak-checked Part 1 `MOT17-val-half` evaluation (`14/14` groups)**: Under `MOT17-train-half` (`2,657` frames) / `MOT17-val-half` (`2,659` frames) with clean `bytetrack_ablation.pth.tar` detections and `402`-frame train-tail calibration, plain `PolicyTracker (STRICT_HIGH_EMIT) + B2_PAFPN_RT_INDOMAIN` outperforms `B1_PAFPN_RT_INDOMAIN` in `3/3` seeds (`+0.391` HOTA, `+0.735` AssA, `+0.494` IDF1) and `6/7` sequences, and exceeds `B0_OCSORT_USEBYTE` (`+0.916` HOTA) and `B0_KALMAN_MATCHED` (`+1.025` HOTA).
2. **Calibrated DanceTrack -> MOT17 transfer shows positive mean HOTA/AssA (`+0.185` / `+0.284`) with higher seed variance**: `B2_PAFPN_RT_TRANSFER` beats `B1_PAFPN_RT_TRANSFER` on `2/3` seeds (`+0.671`, `-0.455`, `+0.340`) and `5/7` sequences (`MOT17-11` `+2.551`, `MOT17-10` `+0.809`), while beating `B0` controls (`+0.885` / `+0.995` HOTA).
3. **Chapter 3 three-benchmark empirical synthesis**: `B2_PAFPN_RT_Y2` (`356,482` params) consistently beats both `B1_PAFPN_RT` (`356,353` params) and `B0` motion controls across `DanceTrack val25` (`+2.544` vs `B1`), `SportsMOT val45` (`+1.404` vs `B1`), and `MOT17-val-half` (`+0.391` in-domain / `+0.185` transfer vs `B1`), with effect sizes scaling monotonically with benchmark motion complexity and occlusion density.
4. **Honest upstream blocker verification for Part 2**: Confirmed `TripleJoy/SAM2MOT` (`7bdae12`) has `0` `.py` files and preserved all Part 2 assets (`sam2.1_hiera_large.pt` + `sam2.1_hiera_small.pt`) without fabricating unofficial results or mutating the base MOT environment.

---

## 4. `what_results_dont_support` (Explicitly Blocked Overclaims)

1. **DO NOT claim full MOT17 test-set leaderboard performance**: Part 1 evaluates only on the `7`-sequence `MOT17-val-half` FRCNN validation half (`2,659` frames) using `bytetrack_ablation.pth.tar`; `MOT17-test` (`DPM`/`FRCNN`/`SDP`) was never run or submitted.
2. **DO NOT claim zero-label or zero-shot DanceTrack -> MOT17 transfer**: Both `B1_PAFPN_RT_TRANSFER` and `B2_PAFPN_RT_TRANSFER` calibrated `(w_app, high_min, low_min)` against **target-domain GT** on `402` `MOT17-train-half` suffix frames (`target_domain_calibration_GT = true`).
3. **DO NOT claim MOT17-free transfer weights**: Reused S27 DanceTrack weights (`B1`/`B2` transfer) were trained on S26 Dance PAFPN features whose upstream YOLOX-X detector lineage included historical full-MOT17 pretraining. Only the `INDOMAIN` lane uses strictly clean `bytetrack_ablation` lineage (still documented via model-zoo provenance as `MOT17-train-half + CrowdHuman`, zero `val-half` overlap).
4. **DO NOT claim equal IDSW reduction or uniform per-seed/per-video gains on MOT17**: On `MOT17-val-half`, `B2` did **not** reduce `IDSW` relative to `B1` (`+1.33` in-domain, `+7.33` transfer), `MOTA` was flat (`-0.005` / `-0.047`), transfer seed 37 regressed (`-0.455` HOTA), and `MOT17-09` (in-domain `-0.361`) and `MOT17-02`/`04` (transfer `-0.229`/`-0.340`) regressed. Gains come from association coherence (`AssA`/`IDF1`), not raw switch count reduction over `B1`.
5. **DO NOT make ANY empirical claim about Part 2 (`SAM2MOT_OFFICIAL_YOLOX`, D1 `SAM2MOT_PLUS_B2_REENTRY`, D2 `FAST_SLOW_VIS_GATED_SAM2`, `SMP_MARGIN_ONLY_CTRL`, or `70+` SOTA / HOTA–FPS Pareto)**: All Part 2 runs are `BLOCKED_NOT_RUN` (`0` sequences, `0` FPS/VRAM numbers, `0` `test35` ZIPs). Do not cite `README.md` Co-DINO/GroundingDINO tables (`75.5` / `75.8`) as S32 experimental baselines.
6. **DO NOT claim same-state causal proof from `cases.jsonl`**: `cases.jsonl` records only `4` per-video seed-mean HOTA/AssA extremes (`MOT17-11` best, `MOT17-04`/`09` worst) from independent rollouts (`0` unchanged cases, `same_state = false`).

---

## 5. `missing_evidence`, `suggested_claim_revision`, and `exact_next_action`

### `missing_evidence`
- **All of Part 2 (`0/5` val25 conditions, `0/125` sequence rows)**: `SAM2MOT_OFFICIAL_YOLOX`, `SAM2MOT_PLUS_B1_REENTRY`, `SAM2MOT_PLUS_B2_REENTRY`, `SMP_MARGIN_ONLY_CTRL`, `FAST_SLOW_VIS_GATED_SAM2`, GPU 1 FPS/VRAM profiles, post-gap newborn fragmentation counts, `train40[::8]` re-entry/gate calibrations, and D3 `test35` ZIPs.
- **MOT17 inference speed / VRAM profile & `test` split**: Not measured in S32 (Part 1 used pre-extracted S31 PAFPN features; `2,659`-frame `val-half` only).
- **Independent reproduction & significance testing**: `independent_reproduction: NOT_RUN`; no formal hypothesis tests across the 3 seeds.

### `suggested_claim_revision`
> - **Chapter 3 (Three-Benchmark Lightweight Real-Time Association — READY FOR THESIS):** On frozen real-time YOLOX-X PAFPN features, adding the lightweight (`356,482`-param vs `356,353` `B1`) `Y2` visibility-conditioned appearance head improves closed-loop `HOTA` / `AssA` / `IDF1` over both `B1_PAFPN_RT` and `B0` motion controls across three benchmarks—**DanceTrack `val25` (`+2.544` HOTA / `+3.587` AssA)**, **SportsMOT `val45` (`+1.404` HOTA / `+2.510` AssA)**, and **`MOT17-val-half` (`+0.391` HOTA / `+0.735` AssA in-domain, `3/3` seeds; `+0.185` HOTA / `+0.284` AssA calibrated transfer, `2/3` seeds)**—with gains scaling cleanly with occlusion/motion complexity and diminishing on linear pedestrian scenes where `IDSW` remains flat (`+1.33`).
> - **Part 2 (`70+` Fast-Slow / SAM2 Collaboration — BLOCKED PENDING REDESIGN):** Explicitly mark `TripleJoy/SAM2MOT` (`7bdae12`) as unreleased source code (`0` Python files) so no Part 2 claims exist yet.

### `exact_next_action`
1. **Close Chapter 3 (`B2_PAFPN_RT_Y2`) cleanly** using S27 (`DanceTrack val25` + `test35` ZIPs) + S30 v2 (`SportsMOT val45` + negative silhouette distillation) + S31 (negative `Hybrid-OC` / `OCC_ONLY` boundary) + S32 Part 1 (`MOT17-val-half` closure) — **no further MOT17 or `val25`/`val45` `B1/B2` micro-tuning**.
2. **Research-side pivot for Part 2 (`S33`) under a new versioned protocol** (since `TripleJoy/SAM2MOT` has no released code): choose one concrete, code-available route before any GPU execution:
   - **Option A (Fast-Slow D2 Standalone, zero third-party tracker dependency):** Execute **D2 (`FAST_SLOW_VIS_GATED_SAM2` vs `SMP_MARGIN_ONLY_CTRL` vs `B2_PAFPN_RT_Y2`)** directly using our already-verified local `SAM 2.1` (`sam2.1_hiera_large.pt` + `sam2` env) as a local conflict-window mask arbitrator around `B2_PAFPN_RT`, eliminating dependence on unreleased `TripleJoy/SAM2MOT`; **or**
   - **Option B (Alternative Open-Source `70+` Anchor):** Adopt an actually released open-source `70+` DanceTrack tracker (e.g., `MOTIP` official full checkpoint/recipe or `FDTA` / `MeMOTR` / `OC-SORT+strong detector` if code & weights exist) for D1 re-entry testing; **or**
   - **Option C (Explicit Custom arXiv `2504.04519` Reimplementation):** If a SAM2MOT-like `70+` anchor is still desired, specify an explicitly labeled `SAM2MOT_CUSTOM_2504_04519` implementation (Trajectory Manager + Cross-Object Interaction) in a new protocol with a mandatory `dancetrack0004` smoke gate (`HOTA >= 62.0`), never labeled as `SAM2MOT_OFFICIAL`.
