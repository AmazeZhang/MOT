# Claims & Evidence Boundary Review — `s45_native_path_cut_v1_20261216`

- **Protocol / Run ID:** `s45_native_path_cut_v1_20261216` (`manifests/protocols/s45_native_path_cut_v1_20261216.yaml`, sha256 `bb0f731c37ae48d1047977c78b26cc92545679025e96c67a2031610a8ed336f8`)
- **Final Status:** `STOPPED` at **Stage B** (`decision = STOP_TRAIN`; **Stage C `NOT_RUN`**)
- **Dataset Scope Completed:** `motion_train32` (`32` DanceTrack `train` sequences, `34,231` frames, `seed=73`, 4-fold OOF CPU fit)
- **Verification & Parity:** Stage A passed all `18` S45 + `23` S44 repo locks, `40` F + `32` R file hashes, `6` integer min-cut + `3` one-track fixtures (`max_abs_err = 2.220446e-16`), `300` `Random(73)` brute-force checks, and `6` edge-case checks (`blind_bundle_sha256 = d8b35e4054e1c664e21d5a83d39e7ce87e9fdae208740fdd2e724d2dc816e8b6`). Stage B verified exact `F`/`R` parity with S44 (`max_abs_diff = 0.0`), `3,861` CSV read-back cells against raw TrackEval JSONs (`max_abs_diff = 0.0`), and `32/32` sequence oracle-bound checks.
- **Resource Accounting:** S45 new cost `725.06s` (`0.201h`) wall time, `0.0000` new GPUh, `0.1781 GiB` new disk; upstream S44 sunk cost `1.073448 GPUh` (reused predictions only).

---

## 1. Permitted Findings on `motion_train32`

All metrics below are official TrackEval `COMBINED_SEQ` aggregate scores (`0–100` for percentages, counts for `IDSW`/`FP`/`FN`/`Frag`) and paired per-sequence summaries over the `32` sequences of `motion_train32` (`264,279` F rows, `263,399` R rows, `257,910` matched anchors, `1,158` decision cells = `1,155` anchored + `3` extra cells in `dancetrack0062`/`0075`/`0098`, `5,706` pair terms).

### 1.1 Native Full-Support Comparison & Gate B Outcome (`STOP_TRAIN`)

| Scope | Condition | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | Frag | Paired HOTA W/T/L vs `CUT` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `motion_train32_native` | `VIDEO` | **81.678116** | 90.372086 | 73.841304 | 83.815962 | 95.649495 | 821 | 3,127 | 7,704 | 1,697 | 14 / 2 / 16 (`VIDEO - CUT = +0.511324`) |
| `motion_train32_native` | `R` | 81.659102 | 90.309924 | **73.860854** | **83.911677** | 95.706248 | **764** | 3,152 | 7,584 | **1,668** | 14 / 1 / 17 (`R - CUT = +0.492311`) |
| `motion_train32_native` | `GROUP` | 81.615293 | 90.358293 | 73.739463 | 83.714142 | 95.651362 | 814 | **3,095** | 7,738 | 1,686 | 12 / 6 / 14 (`GROUP - CUT = +0.448501`) |
| `motion_train32_native` | `FLAT` | 81.448185 | 90.533298 | 73.300445 | 82.964418 | **95.894799** | 1,138 | 3,261 | 6,596 | 1,758 | 16 / 8 / 8 (`FLAT - CUT = +0.281394`) |
| `motion_train32_native` | `F` | 81.272388 | 90.401530 | 73.091614 | 83.240683 | 95.816392 | 1,027 | 3,313 | 6,865 | 1,769 | 14 / 1 / 17 (`F - CUT = +0.105596`) |
| `motion_train32_native` | `CUT` | 81.166792 | 90.531462 | 72.797441 | 82.592522 | 95.875011 | 1,253 | 3,340 | 6,455 | 1,789 | — |
| `motion_train32_native` | `SPLIT` | 80.841070 | **90.741557** | 72.051686 | 81.551466 | 95.783535 | 1,637 | 3,300 | **6,356** | 1,834 | 13 / 1 / 18 (`CUT - SPLIT = +0.325722`) |

- **Gate B verdict (`2/5` passed -> `STOP_TRAIN`):**
  1. `g1` (`CUT - R` HOTA `>= +0.25`): **FAIL** (`-0.492311`, `81.166792` vs `81.659102`; per-seq W/T/L `17/1/14`, median `+0.004965`, mean `-0.217545`, range `[-21.177638, +10.217345]`).
  2. `g2` (`CUT - R` AssA `> 0`): **FAIL** (`-1.063412`, `72.797441` vs `73.860854`).
  3. `g3` (`CUT - SPLIT` HOTA `>= +0.15`): **PASS** (`+0.325722`, `81.166792` vs `80.841070`; AssA `+0.745755`, IDF1 `+1.041057`, IDSW `-384` [`1,253` vs `1,637`], per-seq HOTA W/T/L `18/1/13`, median `+0.029919`).
  4. `g4` (`CUT > best_native_control`, i.e., `VIDEO`): **FAIL** (`-0.511324`, `81.166792` vs `81.678116`). In aggregate HOTA, `CUT` also trails `R` (`-0.492311`), `GROUP` (`-0.448501`), `FLAT` (`-0.281394`), and `F` (`-0.105596`), beating only `SPLIT`.
  5. `g5` (mixed anchored cells in `>= 4` videos): **PASS** (`30/32` videos mix anchored cells; only `dancetrack0066` [`20/20` R] and `dancetrack0068` [`0/32` R] are uniform).
- **Monotonic degradation with finer mixing granularity:** Aggregate HOTA and AssA decrease monotonically across learned decoders as decisions become finer-grained: `VIDEO` (`0/32` mixed, `81.678116` HOTA / `73.841304` AssA) `>` `GROUP` (`21/32` mixed, `81.615293` / `73.739463`) `>` `FLAT` (`29/32` mixed, `81.448185` / `73.300445`) `>` `CUT` (`30/32` mixed, `81.166792` / `72.797441`) `>` `SPLIT` (`32/32` mixed, `80.841070` / `72.051686`).

### 1.2 Oracle Proxy & GT Diagnostic Gap (`motion_train32_gt_diag`)

- **Substantial headroom exists within the native F/R cell partition:** Under `motion_train32_gt_diag` (using exact train-GT proxy rewards `r`), `GT_CUT = 85.818630` HOTA (`80.697578` AssA, `88.643997` IDF1, `1,078` IDSW) and `GT_SPLIT = 85.726780` HOTA (`80.473679` AssA, `88.327934` IDF1, `1,223` IDSW) exceed `R` (`81.659102`) by `+4.159528` and `+4.067677` HOTA (`+6.836724` and `+6.612825` AssA) and `F` (`81.272388`) by `+4.546243` and `+4.454392` HOTA.
- **Exact surrogate verification:** Across all `32` sequences in `evidence/oracle_checks.json`, `LB <= Q` holds identically (`min(Q(GT_CUT) - LB(GT_CUT)) = 0.0`, sum `LB(GT_CUT) = 216,918.108644` vs `Q(GT_CUT) = 219,044.203232`, compared to `Q(F) = 195,379.888601` and `Q(R) = 197,217.312216`), and `Q(GT_CUT) >= max(Q(F), Q(R)) - quant_bound` holds on every sequence (`min` margin `+1.990094`). `GT_CUT` beats `GT_SPLIT` by `+0.091851` HOTA (`+0.223899` AssA, `-145` IDSW; `17/7/8` per-seq HOTA W/T/L), confirming that even with oracle rewards, most of the `+4.16` HOTA gap over `R` comes from selecting the right cells (`GT_SPLIT - R = +4.067677`), with a smaller additional gain from joint coupling (`GT_CUT - GT_SPLIT = +0.091851`).

### 1.3 Fixed-Box Anchor-Only Diagnostic (`motion_train32_anchor_diag`)

- On the `257,910` matched anchor rows (byte-identical F boxes and detection scores, `0` same-frame IoU `>= 0.80` pairs across all 4 arms):
  - `ANCHOR_R`: `81.484848` HOTA | `89.750791` DetA | `74.000233` AssA | `83.988884` IDF1 | `803` IDSW
  - `ANCHOR_F`: `81.011468` HOTA | `89.678162` DetA | `73.203725` AssA | `83.224630` IDF1 | `1,028` IDSW
  - `ANCHOR_CUT`: `80.930495` HOTA | `89.721537` DetA | `73.021066` AssA | `82.767751` IDF1 | `1,278` IDSW
  - `ANCHOR_SPLIT`: `80.660051` HOTA | `89.879024` DetA | `72.410220` AssA | `81.855514` IDF1 | `1,655` IDSW
- **Permitted conclusion:** Controlling for box/row-support differences leaves the causal ordering unchanged: `ANCHOR_CUT` still cleanly beats `ANCHOR_SPLIT` (`+0.270444` HOTA, `+0.610846` AssA, `+0.912236` IDF1, `-377` IDSW; `17/1/14` per-seq HOTA W/T/L), while still trailing `ANCHOR_R` (`-0.554353` HOTA, `-0.979167` AssA, `+475` IDSW) and `ANCHOR_F` (`-0.080973` HOTA, `-0.182658` AssA, `+250` IDSW).

---

## 2. Mechanism & Error Analysis

### 2.1 `cases.json` `train32_cut_vs_split_strata`

- Partition of `32` sequences (`CUT` vs `SPLIT`):
  - `cut_gt_split_changed`: `18` sequences (aggregate `CUT - SPLIT` is positive, driven by `18` wins vs `13` losses). Top 3 by `SHA256(73|seq)`:
    - `dancetrack0057`: `+0.071496` HOTA (`92.203242` vs `92.131746`), `IDSW` `1` vs `5` (`n_diff_cells = 2`). First differing unit `idx=4` (`fid=4, rid=1`, `619` anchors): `CUT=0 (F)` vs `SPLIT=1 (R)`, avoiding a split-induced identity break inside a long anchored cell.
    - `dancetrack0008`: `+0.103945` HOTA (`80.187470` vs `80.083525`), `IDSW` `55` vs `66` (`n_diff_cells = 8`). First differing unit `idx=0` (`fid=1, rid=5`, `1` anchor, `3` F rows / `1` R row): `CUT=0 (F)` vs `SPLIT=1 (R)`.
    - `dancetrack0039`: `+0.008124` HOTA (`95.344585` vs `95.336461`), `IDSW` `10` vs `12` (`n_diff_cells = 3`). First differing unit `idx=1` (`fid=1, rid=3`, `1` anchor): `CUT=0 (F)` vs `SPLIT=1 (R)`.
  - `cut_lt_split_changed`: `13` sequences. Top 3 by `SHA256(73|seq)`:
    - `dancetrack0087`: `-4.325742` HOTA (`70.093668` vs `74.419409`), `IDSW` `45` vs `44` (`n_diff_cells = 19`). First differing unit `idx=0` (`fid=1, rid=6`, `155` anchors): `CUT=0 (F)` vs `SPLIT=1 (R)` (while `GT_CUT=1 (R)`). Overall `CUT` selected only `13/49` R-cells (`GT_CUT` selected `27/49`, `R=78.971058` vs `F=70.911169`), so `CUT`'s joint coupling suppressed R-cells on a strong-R sequence.
    - `dancetrack0002`: `-0.415945` HOTA (`80.042642` vs `80.458587`), `IDSW` `23` vs `21` (`n_diff_cells = 10`). First differing unit `idx=0` (`fid=1, rid=2`, `1` anchor): `CUT=0` vs `SPLIT=1` (`GT_CUT=0`).
    - `dancetrack0006`: `-3.875202` HOTA (`71.199465` vs `75.074667`), **despite `CUT` reducing `IDSW` from `73` to `44`** (`-29` IDSW, `n_diff_cells = 20`). First differing unit `idx=0` (`fid=1, rid=3`, `2` anchors, `2` F rows / `14` R rows): `CUT=0` vs `SPLIT=1` (`GT_CUT=1`). Across the video, `CUT` chose only `8/44` R-cells (`AssA = 56.530935`, `IDF1 = 69.256935`) vs `SPLIT`'s `26/44` (`AssA = 62.142843`, `IDF1 = 73.045218`) and `GT_CUT`'s `27/44` (`AssA = 76.023257`).
  - `cut_eq_split_changed`: `0` sequences.
  - `identical_decisions`: `1` sequence (`dancetrack0015`, `n_diff_cells = 0`, `95.208317` HOTA, `0` IDSW for both).
- **Methodological caveat:** Because `n_diff_cells` ranges from `2` to `20` across changed sequences, the first differing unit in `cases.json` is only a deterministic inspection index and cannot be interpreted as the sole causal cause of the sequence-level HOTA difference.

### 2.2 Overlap / Duplicate-Detection Pairs & Row-Support Coupling

- From `evidence/stage_b_arm_provenance.json`, mixing F and R cells changes total emitted rows (`264,279` in `F`, `263,399` in `R`, `263,914` implied by `FN`/`FP` shifts in `CUT` — lowering `FN` from `6,865` [`F`] and `7,584` [`R`] to `6,455` [`CUT`] and `6,356` [`SPLIT`]) and introduces same-frame cross-direction near-duplicate boxes (`IoU >= 0.80`):
  - `F`: `158` same-frame IoU `>= 0.80` pairs (`0` cross-dir) | `DetA = 90.401530`
  - `R`: `116` (`0` cross-dir) | `DetA = 90.309924`
  - `VIDEO`: `139` (`0` cross-dir) | `DetA = 90.372086`
  - `GROUP`: `137` (`6` cross-dir) | `DetA = 90.358293`
  - `FLAT`: `157` (`30` cross-dir) | `DetA = 90.533298`
  - `CUT`: `153` (`35` cross-dir) | `DetA = 90.531462`
  - `SPLIT`: `149` (`64` cross-dir) | `DetA = 90.741557`
  - `GT_CUT`: `128` (`52` cross-dir) | `DetA = 91.289079`
  - `GT_SPLIT`: `131` (`62` cross-dir) | `DetA = 91.347796`
- Thus, the small `DetA` gain of `SPLIT` (`+0.210095` over `CUT`, `+0.340027` over `F`) reflects changed row/box coverage and `64` cross-direction duplicate pairs rather than association quality (`SPLIT` `AssA = 72.051686`, lowest of all arms). Meanwhile, `ANCHOR_*` locks boxes and has `0` IoU `>= 0.80` pairs, proving that `CUT`'s failure relative to `R`/`F` and its advantage over `SPLIT` persist without cross-direction duplicate detections.

### 2.3 Why `FLAT > CUT` and Why the Learned Head Fails to Beat `R` / `VIDEO`

1. **Within-track score heterogeneity from the learned head actively harms `CUT` (`FLAT > CUT`):**
   - `FLAT` runs the **exact same s-t min-cut solver** as `CUT` and preserves the **exact same unrounded total predicted reward per parent track**, replacing only each block/pair `y = r/M` inside a track with that track's `M`-weighted mean `yhat`.
   - Yet `FLAT` beats `CUT` by **`+0.281394` HOTA** (`81.448185` vs `81.166792`), **`+0.503004` AssA** (`73.300445` vs `72.797441`), **`+0.371896` IDF1**, and **`-115` IDSW** (`1,138` vs `1,253`), winning `16/8/8` per-sequence HOTA comparisons (with massive gains on `dancetrack0055` `+7.932401`, `dancetrack0032` `+3.946340`, `dancetrack0029` `+3.122467`, vs worst loss on `dancetrack0049` `-2.640414`).
   - This isolates a clean negative mechanism finding: the 300-parameter OOF quadratic ridge head's fine-grained within-track pair/block predictions are miscalibrated/noisy relative to actual TrackEval association payoff, so optimizing a cut over heterogeneous within-track predictions is worse than treating each parent track cohesively (`FLAT`) or whole-group/whole-video uniformly (`GROUP`/`VIDEO`).
2. **Weak OOF generalization and directional miscalibration:**
   - Across the 4 folds (`rank = 201`, `effective_df = 195.66–196.52` out of `299` non-intercept coefficients), `heldout_weighted_mse` (`0.045515–0.071990`, spiking to `0.071990` on Fold 3) is substantially higher than `train_weighted_mse` (`0.032006–0.039892`).
   - Aggregated across `train32`, the model under-predicts total `R` reward (`sum pred_r(R) = 193,160.7 < gt_r(R) = 197,217.3`) while slightly over-predicting `F` (`195,909.1 > 195,379.9`), biasing `VIDEO` to pick `F` on `22/32` sequences and matching the better HOTA parent on only `18/32` sequences (and better `Q` parent on only `17/32`), including missing `dancetrack0049` (`R - F = +25.035220` HOTA, yet `VIDEO` chose `F`) and `dancetrack0016` (`R - F = -10.446960` HOTA, yet `VIDEO` chose `R`). That `VIDEO` (`81.678116`) still slightly exceeds `R` (`81.659102`, `+0.019014`, `12/10/10` W/T/L) is driven by avoiding several large `R` regressions rather than accurate per-video discrimination.

---

## 3. Strictly Prohibited Claims

The following claims are **explicitly unsupported or contradicted** by S45 v1 evidence and **must not** be made:

1. **No `motion_dev8`, DanceTrack `val25`, `test35`, SportsMOT, or MOT17 claims:** Stage C was `NOT_RUN` (`NOT_RUN_STOPPED_AT_STAGE_B_STOP_TRAIN`). Zero S45 predictions or scores exist outside `motion_train32`.
2. **No SOTA, thesis-benchmark, or online-tracking claims:** S45 uses full-video offline selection between precomputed forward/backward trajectories on `motion_train32` (`seed=73` only) and failed Gate B against `R` and `VIDEO`/`GROUP`/`FLAT`.
3. **No generalization beyond repeatedly-seen `train32`:** `motion_train32` belongs to DanceTrack `train`; `YOLOX-X` (`train40`), `MIX` (`train32`), and `F`/`R` recipes have prior exposure on this split, and 4-fold OOF isolates only the new 300-coefficient ridge head.
4. **No promotion via `GT_CUT`/`GT_SPLIT` or `ANCHOR_CUT > ANCHOR_SPLIT`:** Protocol explicitly forbids using `GT_*` oracle gaps (`85.82`) or anchor-only `CUT > SPLIT` (`+0.270444`) to override failed full-support Gate B checks (`g1`, `g2`, `g4`).
5. **No causal attribution of whole-video HOTA changes to a single unit in `cases.json`:** Sequences with changed `CUT` vs `SPLIT` decisions differ on `2–20` cells simultaneously, and `CUT` can reduce IDSW (`73 -> 44` on `dancetrack0006`) while losing `-3.875202` HOTA.
6. **No blanket impossibility claim beyond S45 v1:** S45 v1 refutes only this specific instantiation (the 23-dim / 300-coeff quadratic ridge head trained on the fixed-matching `a^2/(L+G-n)` lower-bound terms over native `F`/`R` cell blocks). Because `GT_CUT = 85.818630` demonstrates `+4.159528` HOTA oracle headroom inside the exact same cell partition, S45 v1 does **not** prove that native F/R path selection or min-cut formulation itself lacks value—only that this learned scoring head fails to realize that headroom (`FLAT > CUT`, `VIDEO > CUT`, `R > CUT`).
