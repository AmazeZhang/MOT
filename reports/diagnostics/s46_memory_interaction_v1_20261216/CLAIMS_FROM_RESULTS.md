# S46 Round 1 Claims & Evidence Boundary (`s46_memory_interaction_v1_20261216`)

**Authoritative Run:** `s46_memory_interaction_v1_20261216` (code commit `99eeb690d48e54d5e06908cd70e42b32ced63120`, clean diff; protocol `s46_memory_interaction_v1_20261216` v1, sha256 `edf551bbe46e6c658752cefbb6d50a7d5145dcd57da7b49e9dac772e3a5d0894`)  
**Scope:** DanceTrack `motion_train32` same-state 4-fold video OOF linear-probe screening (`32` videos, `34,231` frames, `5,901` overlapping events, `11,802` queries)  
**Final Decision:** `STOP_CURRENT_METHOD` (Stage A `PASS_TO_B`, Stage B `PASS_TO_C`, Stage C Gate C `4/6` checks passed -> `FAIL`)

---

## 1. Permitted Findings on `motion_train32`

### 1.1 Dataset, Support, and Engineering Acceptance (Observed)
- **Event & query coverage (Stage A, GT-blind):** `32/32` sequences (`34,231` frames) yielded `5,901` distinct `(seq, t)` overlapping-pair events (out of `6,668` candidate `t` steps; `5,700/5,901` events had distinct `(a1, a2, b1, b2)` quadruples for the two queries) and `11,802` total queries. Fold event counts were `1,451 / 1,632 / 1,553 / 1,265` (`min = 1,265 >= 64`).
- **True-class support (Stage C, from `train32_gt.npz`):** Across the `11,802` queries, class counts are `n_cls0 = 2,845` (`2,684` `d_gt_matched_outside_pair` + `161` `d_gt_unmatched`), `n_cls1 = 6,439`, and `n_cls2 = 2,518` (`n_pos12 = 8,957`). All 4 held-out folds satisfied `>= 25` of every class (`min` held-out class count = `550` for class 2 in fold 3) and non-empty training classes.
- **Frozen SAM extraction & probe optimization (Stage B & C):** Stage B executed on physical GPU `1` (`NVIDIA GeForce RTX 4090 D`, UUID `GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e`, `0.4863 GPUh`, peak VRAM `2.1421 GiB`, `12,403` backbone frames, `25,716` prompts, `13,376` chain propagations, `66,635` reads, `0` small-box fallback reads, `502` absent-object reads with `ell <= 0` retained). Stage C completed all `24` deterministic float64 L-BFGS-B fits (`101–140` iterations, max final gradient infinity norm `6.616e-07 <= 1e-5`) and `28` fold evaluations in `16.32s` CPU wall time.

### 1.2 Seven-Arm OOF Quantitative Results (`motion_train32_oof_probe`, seed `73`)

| Condition | Nominal Dim (Rank) | Pooled OOF NLL (`nat/q`) | Equal-Video NLL (`nat/q`) | Top-1 Acc (All, `n=11,802`) | Top-1 Acc (Pos `{1,2}`, `n=8,957`) | Cls-0 False Owner Rate (`n=2,845`) | Cls-0 Matched Outside (`n=2,684`) | Cls-0 Unmatched (`n=161`) | Same-`a` Pair Conflict (`n=5,901` events) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PRIOR` | 0 (—) | 1.007018 | 1.016058 | 0.545585 | 0.718879 | 1.000000 | 1.000000 | 1.000000 | 0.504660 (`2978`) |
| `BASE` | 57 (`45`) | 0.227536 | 0.231552 | 0.927894 | 0.939154 | 0.107557 (`306`) | 0.094635 (`254`) | 0.322981 (`52`) | 0.010676 (`63`) |
| `DIRECT` (`B*`) | 75 (`63`) | 0.210544 | 0.215245 | 0.933740 | 0.945629 | 0.103691 (`295`) | 0.089791 (`241`) | 0.335404 (`54`) | 0.013049 (`77`) |
| `ADD` | 84 (`72`) | 0.210867 | 0.215217 | 0.933232 | 0.945294 | 0.104745 (`298`) | 0.090909 (`244`) | 0.335404 (`54`) | 0.012710 (`75`) |
| `PRODUCT` | 87 (`75`) | 0.211189 | 0.215659 | 0.932808 | 0.945629 | 0.107557 (`306`) | 0.092772 (`249`) | 0.354037 (`57`) | 0.013218 (`78`) |
| `SHAM` | 87 (`75`) | 0.210988 | 0.215250 | 0.933062 | 0.945071 | 0.104745 (`298`) | 0.092027 (`247`) | 0.316770 (`51`) | 0.013218 (`78`) |
| `FULL` | 87 (`75`) | **0.207709** | **0.212970** | **0.934248** | **0.946857** | 0.105448 (`300`) | 0.090909 (`244`) | 0.347826 (`56`) | **0.010507** (`62`) |

- **Strongest non-`FULL` baseline `B*`:** `B* = DIRECT` (`mean_nll = 0.210544`, `mean_nll_equal_video = 0.215245`).
- **`FULL` vs comparators (pooled OOF NLL reduction):**
  - vs `PRIOR`: `+0.799309` nat/query (`1.007018 -> 0.207709`)
  - vs `BASE`: `+0.019828` nat/query (`0.227536 -> 0.207709`; equal-video `+0.018582`)
  - vs `DIRECT` (`B*`): **`+0.002836` nat/query** (`0.210544 -> 0.207709`; equal-video `+0.002275`)
  - vs `ADD`: `+0.003158` nat/query (`0.210867 -> 0.207709`; equal-video `+0.002247`)
  - vs `PRODUCT`: `+0.003481` nat/query (`0.211189 -> 0.207709`; equal-video `+0.002689`)
  - vs `SHAM`: `+0.003279` nat/query (`0.210988 -> 0.207709`; equal-video `+0.002280`)

### 1.3 Gate C Outcome (`4/6` Passed -> `STOP_CURRENT_METHOD`)
1. `fold_support_ge_25_each_class`: **PASS** (`min` held-out count = `550 >= 25`).
2. `pooled_nll_reduction_ge_0_010`: **FAIL** (`0.002836 < 0.010` nat/query; `28.4%` of required threshold).
3. `fold_wins_ge_3_of_4`: **PASS** (`4/4` folds strictly lower NLL for `FULL` vs `DIRECT`: fold 0 `+0.003377`, fold 1 `+0.003450`, fold 2 `+0.000466`, fold 3 `+0.004332`).
4. `video_wins_gt_half_nonempty`: **PASS** (`21/32` videos strictly lower NLL for `FULL` vs `DIRECT`, `0` tied, `11/32` higher NLL; per-video delta range `-0.022515` on `dancetrack0062` to `+0.012998` on `dancetrack0023`, median `+0.002715`).
5. `pos12_top1_acc_gain_ge_0_02`: **FAIL** (`+0.001228 < +0.020`; `0.945629 -> 0.946857`, `+11` net queries out of `8,957`, `6.1%` of required threshold).
6. `cls0_false_owner_rate_delta_le_0_005`: **PASS** (`+0.001757 <= +0.005`; `0.103691 -> 0.105448`, `+5` false-owner predictions out of `2,845`).

---

## 2. Mechanism Analysis (Strictly from Observed Evidence)

### 2.1 Where the Signal Lives: `BASE -> DIRECT` vs `DIRECT/ADD -> FULL`
- **Dominance of single-prompt and chain readouts (`BASE -> DIRECT`):** Adding the 18 `SINGLE` and `CHAIN` readout channels without the `2x2` grid reduces pooled OOF NLL by `+0.016992` nat/query (`0.227536 -> 0.210544`; equal-video `+0.016307`) and increases `top1_acc_pos12` by `+0.006475` (`93.92% -> 94.56%`, driven mainly by class 2 rising from `88.68%` to `90.59%`, `+48` queries, alongside class 1 `+10` queries). Of the total `BASE -> FULL` pooled NLL gain (`+0.019828` nat/query), **`85.7%` comes from `BASE -> DIRECT`** and only **`14.3%` (`+0.002836` nat/query) comes from `DIRECT -> FULL`**.
- **Why `ADD`, `PRODUCT`, and `SHAM` underperform `DIRECT` while `FULL` improves slightly:**
  - Across the 4 training folds, mean training NLL decreases monotonically as parameters are added from `DIRECT` (`0.194131`, `L2=5.2732`) to `ADD` (`0.192660`, `L2=5.2893`), `PRODUCT` (`0.192448`, `L2=5.2877`), and `SHAM` (`0.192243`, `L2=5.3010`), yet all three **worsen** pooled OOF NLL relative to `DIRECT` (`-0.000323`, `-0.000645`, and `-0.000444` nat/query, respectively).
  - The 9 additive `2x2` grid marginals (`m, R, C` per channel in `ADD`) provide no net OOF generalization beyond `SINGLE + CHAIN` (`DIRECT`) because `SINGLE` and `CHAIN` already encode the individual `a_i` and `b_j` readouts; adding `m, R, C` adds variance (`-0.000323` pooled, `+0.000028` equal-video).
  - Likewise, `PRODUCT` (`R*C` on raw contrasts) and `SHAM` (query-level random-sign `s*I`) only fit small noise in training: their 3 extra weights are tiny and/or fold-unstable (`prod_*` mean `|w|` `<= 0.065`; `sham_mean_sI` `w1 = -0.0094 ± 0.1178`, `w2 = +0.0799 ± 0.0931`, `sham_siou_sI` `w1 = +0.0928 ± 0.0953`, `w2 = -0.0734 ± 0.0843`), degrading OOF NLL.
  - Only `FULL` (unscrambled `I_ell, I_mean, I_siou`) lowers both training NLL (`0.189033`) and total weight L2 norm (`5.2002`, lower than `DIRECT`–`SHAM`), delivering a consistent OOF gain (`+0.002836` over `DIRECT`, `+0.003158` over `ADD`, `+0.003279` over `SHAM`) across `4/4` folds and `21/32` videos. However, this real non-additive signal is far too weak (`+0.002836 < 0.010` nat/query; `pos12` accuracy `+0.1228 pp`, `+18` class-2 minus `7` class-1 queries = `+11` net queries) to move top-1 classification decisions materially.
- **Note on design-matrix rank:** Every learned arm has a constant `12`-column rank deficiency from `G` (`BASE` `45/57`, `DIRECT` `63/75`, `ADD` `72/84`, `PRODUCT/SHAM/FULL` `75/87`), with zero constant-variance columns (`effective_nonzero_sd_cols == nominal_dim` in all fits).

### 2.2 Class-0 False Owner Rate Breakdown and Same-Event Pair Conflicts
- **Class-0 false owner rate (`n_cls0 = 2,845` = `2,684` `matched_outside_pair` + `161` `unmatched`):**
  - Across all learned arms (`BASE` through `FULL`), `FOR0` on truly unmatched detections (`31.68%–35.40%`, `51–57 / 161`) is ~`3.5x–3.9x` higher than on detections matched to a GT track outside `{a1, a2}` (`8.98%–9.46%`, `241–254 / 2,684`), though `matched_outside_pair` accounts for `81%–83%` of absolute class-0 errors because it dominates class-0 support (`94.34%`).
  - Moving from `DIRECT` to `FULL` increases `FOR0` by `+0.001757` (`295/2,845 -> 300/2,845`, `+5` errors: `+3` on `matched_outside_pair` `241 -> 244`, `+2` on `unmatched` `54 -> 56`), passing the `<= +0.005` safety bound.
- **Same-event `a_index` pair conflicts (`n = 5,901` events):**
  - `PRIOR` conflicts on `50.47%` (`2,978/5,901`) of events (both queries predict class `1` and share `a1`, leaving `2,923` distinct-`a` pairs).
  - `BASE` has `1.0676%` (`63/5,901`) conflicts (`3,447` distinct-owner pairs); `DIRECT` rises to `1.3049%` (`77/5,901`, `3,493` distinct), and `ADD`/`PRODUCT`/`SHAM` stay at `1.2710%–1.3218%` (`75–78/5,901`).
  - `FULL` reduces conflicts back down to `1.0507%` (`62/5,901`, `-15` conflict events vs `DIRECT`, with `3,504` distinct-owner pairs), consistent with `I` providing weak mutual-exclusion structure between paired detections—but affecting only `0.25%` of events.

### 2.3 `FULL` Standardized Probe Weights for `I_ell, I_mean, I_siou` (from `fold_fits_and_scalers.json.gz`)

In the 3-class softmax parameterization (class `0` reference logit `0`; standardized training features `mean=0, sd=1`), the top standardized features across the 4 folds by fold-mean `max(|w1|, |w2|, |w1 - w2|)` are dominated by `S36` post-decision cache indicators and `SINGLE/CHAIN` readouts (`#1` `g_s36_a1_same_tid` `3.1960`, `#2` `g_s36_a2_same_tid` `2.5225`, `#3` `z_chain_a1_siou` `1.2153`, `#4` `z_single_a1_mean` `0.9716`, `#5` `z_chain_a2_siou` `0.9554`, `#6` `g_s36_a2_both_linked` `0.9489`, `#7` `z_single_a1_siou` `0.9241`, `#8` `z_single_a2_siou` `0.8827`, `#9` `z_single_a2_mean` `0.8161`), followed at **`#10/87` by `g2x2_ell_I` (`0.8030`)**, while `g2x2_mean_I` ranks **`#21/87` (`0.2979`)** and `g2x2_siou_I` ranks **`#26/87` (`0.2576`)**:

| Feature (`FULL`) | Train Mean ± SD (fold avg) | Fold 0 `(w1, w2)` | Fold 1 `(w1, w2)` | Fold 2 `(w1, w2)` | Fold 3 `(w1, w2)` | 4-Fold Mean `w1` ± SD | 4-Fold Mean `w2` ± SD | Mean `|w1-w2|` | Rank `/87` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `g2x2_ell_I` | `+0.4584` (`1.3072`) | `(+0.3626, -0.3676)` | `(+0.3788, -0.3919)` | `(+0.4107, -0.5027)` | `(+0.4294, -0.3684)` | `+0.3954 ± 0.0262` | `-0.4076 ± 0.0557` | `0.8030` | `#10` |
| `g2x2_mean_I` | `-0.0009` (`0.0239`) | `(-0.2219, -0.2454)` | `(-0.2454, -0.2091)` | `(-0.3821, -0.1677)` | `(-0.3185, -0.1777)` | `-0.2920 ± 0.0630` | `-0.2000 ± 0.0303` | `0.1037` | `#21` |
| `g2x2_siou_I` | `-0.0007` (`0.0219`) | `(+0.2430, +0.1663)` | `(+0.2324, +0.1383)` | `(+0.2637, +0.1600)` | `(+0.2913, +0.1176)` | `+0.2576 ± 0.0225` | `+0.1455 ± 0.0192` | `0.1121` | `#26` |

- `g2x2_ell_I` exhibits a stable, opposite-signed `w1` (`+0.3954`) vs `w2` (`-0.4076`) contrast across all 4 folds, discriminating `a1` vs `a2` ownership.
- `g2x2_mean_I` (`w1, w2 < 0`) and `g2x2_siou_I` (`w1, w2 > 0`) carry opposite signs to each other and same-sign shifts across classes 1 and 2 relative to class 0, partially offsetting one another unless mask-confidence coverage (`mean_I`) and foreground-weighted overlap (`siou_I`) diverge.

### 2.4 Representative Case Summary (`cases.jsonl`, `n=33`)
`cases.jsonl` records `33` deterministic representative queries (`3` `corrected`, `3` `broken`, `3` `unchanged`, and `2` `worst_loss_diff` per true class `0, 1, 2`):
- **GT ownership breakdown in `cases.jsonl`:** `2` queries have `d_gt_unmatched = true` (both true class `0`: `dancetrack0002 t=226 d=5`, unchanged wrong `pred=2`, `dloss=-0.1164`, partner `y=1` unchanged right; `dancetrack0016 t=1641 d=5`, worst loss diff `pred=1`, `dloss=+1.5165` with extreme `I_ell=+7.8906`, partner `y=1` unchanged right `dloss=-0.0205`). `9` queries have `d_gt_matched_outside_pair = true` (all `9` remaining class-`0` primary queries, plus `6` partners whose `y_true=0` are also `matched_outside_pair`).
- **Corrected vs broken trade-offs and partner behavior:**
  - In `corrected` class-`0` cases (`dancetrack0074 t=1026 d=1`, `dancetrack0029 t=516 d=5`, `dancetrack0049 t=1146 d=7`), `FULL` flips `DIRECT`'s false owner prediction `1 -> 0` (`dloss = -0.4899, -0.0883, -0.1098`), but in `dancetrack0074 t=1026` the partner (`d=2, y=0, matched_outside_pair`) simultaneously flips `0 -> 1` (`dloss=+0.3402`), illustrating zero-sum swaps between paired detections.
  - In `corrected` class-`1` (`dancetrack0015 t=231, 226`, `dancetrack0045 t=1051`) and class-`2` (`dancetrack0023 t=1361, 1411`, `dancetrack0052 t=531`), `FULL` recovers ownership (`dloss = -0.1316` to `-0.9944`) while partners stay correctly predicted.
  - Conversely, in `broken` and `worst_loss_diff` cases, large `I` excursions hurt confidence or flip predictions: e.g., `dancetrack0098 t=911 d=5` (`y=1`, `b*=1 -> full=0`, `dloss=+1.1864`, `I_ell=-2.5625`), `dancetrack0023 t=431 d=7` (`y=0`, `b*=0 -> full=2`, `dloss=+0.4175`, `I_mean=+0.3213, I_siou=+0.2473`), and the coupled worst-loss pair `dancetrack0062 t=156` (`d=1, y=1, pred=2, dloss=+2.5949, I_ell=-4.3125, I_mean=+0.2470`; partner `d=2, y=2, pred=1, dloss=+4.6080, I_ell=+4.3125, I_mean=-0.2136`), where swapped-pair interaction drove both detections into high-confidence swapped errors (`dancetrack0062` is also the worst per-video NLL regression at `-0.022515`).

---

## 3. Strictly Prohibited Claims

The following claims are **explicitly unsupported and prohibited** on the basis of `s46_memory_interaction_v1_20261216`:
1. **No closed-loop tracking or benchmark generalization claims:** Do **not** claim any `motion_dev8`, DanceTrack `val25`, DanceTrack `test35`, SportsMOT, or MOT17 improvement, nor any TrackEval `HOTA`, `AssA`, `IDF1`, `DetA`, or `IDSW` metric effect. No tracker rollout was executed (`PROHIBITED_IN_ROUND1_S46_V1`).
2. **No justification for downstream tracker engineering, SOTA, or novelty claims:** Do **not** claim that the `2x2` interaction signal justifies building a full downstream crossed-memory tracker, nor claim SOTA performance or methodological novelty for an unvalidated tracking system.
3. **No generalization beyond `motion_train32` reuse and `G` context:** Do **not** generalize these probe metrics as independent held-out dataset performance. `S26` YOLOX-X was trained on `train40`, `G` includes `S36` post-decision `S0` cache features (`through t`), and `motion_train32` was previously inspected in `S36/S43/S44/S45`. The 4-fold video OOF split isolates only the linear probe head on this fixed `motion_train32` event/cache distribution.
4. **Scope of the refutation (do not over-claim in the negative either):** S46 Round 1 refutes the **threshold magnitude** (`>= 0.010` nat/query NLL reduction and `>= +0.02` `pos12` top-1 accuracy gain) of this specific **frozen `CleanSamModels` (`sam2.1_hiera_large.pt`) `2x2` prompt-crossed 3-channel scalar readout linear probe** layered over `G + SINGLE + CHAIN`. It does **not** refute all possible memory interaction mechanisms, fine-tuned/learned memory architectures, multi-frame spatial/token attention models, or non-linear readout formulations.
