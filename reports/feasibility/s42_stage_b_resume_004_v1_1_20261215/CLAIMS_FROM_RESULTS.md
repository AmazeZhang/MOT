# S42 Round 1 Claims-From-Results Audit (`s42_stage_b_resume_004_v1_1_20261215`)

- **Attempt & Lineage:** `attempt_004_stage_b_resume` (resumed from `attempt_003_stage_b_initial` / `attempt_002_failed_stage_b`, after `attempt_002` Stage A PASS `383.265s`)
- **Status & Frozen Decision:** `COMPLETED` -> **`FAIL_CLOSE_S42_NO_RETUNE`** (`1/8` joint gate criteria passed; `7/8` failed)
- **Scope & Compute:** `motion_dev8` (`8` sequences, `7,565` frames, `78,549` MIX/DET rows; single seed `73`; CPU-only `CUDA_VISIBLE_DEVICES=""`, `0.0 GPUh`, `369.2981s` resume wall, `931.121s` cumulative active wall, `471.856s` cumulative Stage B wall, max RSS `1114.266 MiB`)
- **Authoritative Sources Audited:**
  - `docs/a2a/S42_STAGE_B_RESUME_004_TASK.md`
  - `manifests/protocols/s42_stage_b_resume_004_v1_1_20261215.yaml` (inheriting `s42_association_value_v1_20261215.yaml`)
  - `reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/` (`README.md`, `report.json`, `checks.json`, `findings.json`, `aggregate_metrics.csv`, `per_sequence_metrics.csv`, `evidence/oracle_metrics.csv`, `evidence/counterfactual_strata.csv`, `evidence/counterfactual_cases.json`, `evidence/block_and_oracle_stats.json`, `evidence/stage_r0_lock.json`, `evidence/stage_r1_regression.json`, `evidence/stage_r2_prediction_lock.json`, `evidence/training_curves.csv`)

---

## Executive Verdict

1. **Engineering & Causal Integrity (`R0 -> R1 -> R2 -> R3`): `PASS`.**
   - Strictly read-only reuse of Stage A (`40` anchor predictions, `max_parity_abs_diff = 0.0`, `clamped_alpha = 0.9076528040395438`), `DET/MK3/MK4/MK5` (`32` files), `shared_init.pt`, `scaler_stats.npz`, and `model_E.pt` / `model_S.pt` / `model_V.pt` (`3,713` trainable parameters each, `4,632` updates, `2,368,500` sample exposures on `train32`; `0` new optimizer steps, `0` new training exposures).
   - `R1` float32 precision regression passed: synthetic `256 + 2^-15 .. 800` gave `old_err = 3.0517578125e-05` and `new_err = 0.0` on both width and height, `+1e-4` perturbation was rejected on both axes, archived `dancetrack0012` frame `855` (`row_idx=8707, tid=16`) reproduced `old_h_err = 3.0517578125e-05` -> `new_h_err = 0.0`, and all `78,549` `dev8` MIX rows passed (`new_max_err_w = 0.0`, `new_max_err_h = 0.0`).
   - `R2` trained-weight causal prefix truncation on `dancetrack0012` (`7 x 81` blocks) passed; all `128` prediction files (`40 + 32 + 56`) were SHA-256 locked before TrackEval scoring; exported CSVs match source JSON (`16` aggregates + `128` per-sequence rows, `max_abs_diff = 0.000e+00 < 1e-9`), with `ORACLE` (`1 + 8` rows) separated.
2. **Scientific Hypothesis (`VALUE`): `FALSIFIED` under the frozen 8-part joint gate (`FAIL_CLOSE_S42_NO_RETUNE`).**
   - `VALUE` (`62.086964` HOTA) fails against both the strongest system baseline `C = MK3` (`63.527089`) and the strongest equal-architecture block control `L = KEEP` (`63.122654`, identical to `MIX`), passing only the `DetA >= -0.30` tolerance (`+0.107944` vs `R = MK3`) while failing all HOTA, AssA, IDF1, strict per-sequence win (`2/8 < 5/8`), and IDSW (`+126 > 0`) gates.
3. **Mandatory Stop / Closure:** Per protocol `s42_stage_b_resume_004_v1_1_20261215` and `s42_association_value_v1_20261215`, S42 is **closed without retuning** (`FAIL_CLOSE_S42_NO_RETUNE`). No threshold/block/loss tuning, no 3-seed replication, no `val25`/`test35`, and no SportsMOT/MOT17 escalation are permitted.

---

## Q1. Rule/System Baselines & Equal-Architecture Controls vs. `VALUE`

### Q1.1 Complete `motion_dev8` Aggregate Results (`TrackEval COMBINED_SEQ`, `7,565` frames)

| Condition | Group | Rows | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | Frag |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MK3` (`C`, `R`) | `system_baseline` | 78,531 | **63.527089** | 82.151139 | **49.275419** | 62.956838 | 89.716273 | 904 | 2,434 | 5,002 | 1,305 |
| `MK5` | `system_baseline` | 78,520 | 63.329375 | 82.126510 | 48.986459 | **63.295723** | 89.719972 | 898 | 2,430 | 5,009 | 1,301 |
| `DET` | `system_baseline` | 78,549 | 63.172019 | 82.577509 | 48.465800 | 61.398827 | 89.615162 | 978 | 2,447 | 4,997 | 1,325 |
| `MK4` | `system_baseline` | 78,523 | 63.147366 | 81.954885 | 48.806763 | 63.189285 | **89.721205** | 896 | 2,432 | 5,008 | 1,302 |
| `MIX` | `system_baseline` | 78,549 | 63.122654 | 82.406479 | 48.508042 | 61.422630 | 89.705175 | 925 | 2,437 | 4,987 | 1,300 |
| `K5` | `system_baseline` | 78,525 | 62.370634 | 79.592627 | 49.090186 | 62.993034 | 87.965326 | 790 | 3,198 | 5,772 | 1,536 |
| `K3` | `system_baseline` | 78,527 | 62.349308 | 79.617769 | 49.038672 | 62.709082 | 87.969026 | 789 | 3,198 | 5,770 | 1,540 |
| `K4` | `system_baseline` | 78,525 | 62.328631 | 79.532629 | 49.058732 | 62.942916 | 87.978890 | **783** | 3,196 | 5,770 | 1,535 |
| `M3` | `system_baseline` | 78,549 | 61.926651 | 79.838884 | 48.253384 | 61.140760 | 87.952996 | 814 | 3,203 | 5,753 | 1,538 |
| `KEEP` (`L`) | `block_control` | 78,549 | **63.122654** | 82.406479 | **48.508042** | **61.422630** | **89.705175** | **925** | 2,437 | 4,987 | 1,300 |
| `SIGN` | `block_control` | 78,549 | 62.316579 | 82.444233 | 47.263792 | 59.130086 | 89.615162 | 998 | 2,437 | 4,987 | 1,301 |
| `LENGTH` | `block_control` | 78,549 | 62.232322 | 82.490987 | 47.111365 | 58.904590 | 89.601598 | 1,007 | 2,438 | 4,988 | 1,302 |
| `EDGE` | `block_control` | 78,549 | 61.794734 | 82.556421 | 46.416453 | 58.179244 | 89.604064 | 1,005 | 2,438 | 4,988 | 1,302 |
| `CONST` | `block_control` | 78,549 | 46.160647 | 80.446678 | 26.653674 | 44.608138 | 88.430190 | 1,955 | 2,439 | 4,989 | 1,307 |
| `NEW` | `block_control` | 78,549 | 12.170406 | **83.576947** | 1.781220 | 2.010673 | 83.316687 | 6,080 | 2,450 | 5,000 | 1,318 |
| `VALUE` | `primary_block` | 78,549 | 62.086964 | 82.259083 | 47.023714 | 59.722640 | 89.575704 | 1,030 | 2,437 | 4,987 | 1,301 |

*Disclosure note:* System linkers `K3/K4/K5` (`78,527 / 78,525 / 78,525` rows) and `MK3/MK4/MK5` (`78,531 / 78,523 / 78,520` rows) drop rare negative-lag overlap rows during tracklet deduplication, whereas `MIX`, `DET`, and all block decoders preserve all `78,549` MIX rows. Also, `KEEP` and `MIX` are numerically identical across every aggregate and per-sequence metric (`max_abs_diff = 0.0`).

### Q1.2 Frozen 8-Part Joint Gate Evaluation (`C = MK3`, `L = KEEP`, `R = MK3`)

| Gate Criterion | Required | Observed | Status |
|---|---|---|---|
| `VALUE_minus_C_HOTA_ge_1_50` | `>= +1.50` | `-1.440126` (`62.086964 - 63.527089`) | **FAIL** |
| `VALUE_minus_C_AssA_ge_2_50` | `>= +2.50` | `-2.251706` (`47.023714 - 49.275419`) | **FAIL** |
| `VALUE_minus_C_IDF1_ge_1_00` | `>= +1.00` | `-3.234198` (`59.722640 - 62.956838`) | **FAIL** |
| `VALUE_minus_L_HOTA_ge_0_50` | `>= +0.50` | `-1.035690` (`62.086964 - 63.122654`) | **FAIL** |
| `VALUE_minus_L_AssA_ge_0_50` | `>= +0.50` | `-1.484329` (`47.023714 - 48.508042`) | **FAIL** |
| `VALUE_vs_R_strict_wins_ge_5` | `>= 5/8` | `2/8` (`dancetrack0037 +2.526802`, `dancetrack0044 +0.491902`) | **FAIL** |
| `VALUE_minus_R_DetA_ge_minus_0_30` | `>= -0.30` | `+0.107944` (`82.259083 - 82.151139`) | **PASS** |
| `VALUE_minus_R_IDSW_le_0` | `<= 0` | `+126` (`1030 - 904`) | **FAIL** |

### Q1.3 Answer to Q1 (Where `VALUE` Improved vs. Where It Was Falsified)

- **Falsification by Strong Rule/System Baselines (`MK3`–`MK5`, `MIX`, `DET`, `K3`–`K5`):** Yes. All nine system baselines outperform `VALUE` on `AssA` (`48.253384`–`49.275419` vs. `47.023714`) and `IDF1` (`61.140760`–`63.295723` vs. `59.722640`) with fewer `IDSW` (`783`–`978` vs. `1,030`), and 8 of 9 (`MK3`, `MK5`, `DET`, `MK4`, `MIX`, `K5`, `K3`, `K4`) outperform `VALUE` on `HOTA` (`62.328631`–`63.527089` vs. `62.086964`; only unlinked `M3` at `61.926651` has lower `HOTA` due to `DetA = 79.838884`). Against `C = MK3`, `VALUE` loses `-1.440126` HOTA, `-2.251706` AssA, `-3.234198` IDF1, wins only `2/8` sequences, and adds `+126` IDSW.
- **Falsification by Equal-Architecture Controls (`KEEP`, `SIGN`, `LENGTH`, `EDGE`, `CONST`, `NEW`):** Yes. Simple identity-retention (`L = KEEP`, `63.122654` HOTA / `48.508042` AssA / `61.422630` IDF1 / `925` IDSW) dominates `VALUE` by `+1.035690` HOTA, `+1.484329` AssA, `+1.699990` IDF1, and `-105` IDSW, winning `4/8` sequences outright against `VALUE` (`dancetrack0012 +5.126610`, `0020 +1.827377`, `0033 +0.781006`, `0086 +0.722563`), tying on `0024` (`93.946689`), and losing on `3/8` (`0037 -1.037228`, `0044 -1.248670`, `0053 -0.012732`). Moreover, equal-capacity `SIGN` (`62.316579` HOTA, `47.263792` AssA, `998` IDSW) and `LENGTH` (`62.232322` HOTA, `47.111365` AssA, `1,007` IDSW) also beat `VALUE` on `HOTA`, `AssA`, `DetA`, `MOTA`, and `IDSW`.
- **Cleanly Documented Narrow Gains of `VALUE` vs. `EDGE`/`LENGTH`/`SIGN` (and Trivial Controls):**
  - `VALUE` beats `NEW` (`+49.916557` HOTA, `+45.242494` AssA, `+57.711966` IDF1, `-5,050` IDSW) and `CONST` (`+15.926316` HOTA, `+20.370039` AssA, `+15.114502` IDF1, `-925` IDSW).
  - Against `EDGE` (direct `y` classifier without length scaling), `VALUE` improves `HOTA` by **`+0.292230`** (`62.086964 - 61.794734`), `AssA` by **`+0.607261`** (`47.023714 - 46.416453`), and `IDF1` by **`+1.543395`** (`59.722640 - 58.179244`), though with `+25` IDSW (`1,030` vs. `1,005`) and `-0.297338` DetA.
  - Against `LENGTH` (`h * E`) and `SIGN` (`h * S`), `VALUE` improves **`IDF1`** by **`+0.818050`** (`59.722640 - 58.904590`) and **`+0.592554`** (`59.722640 - 59.130086`), respectively, while losing on `HOTA` (`-0.145358` vs. `LENGTH`, `-0.229615` vs. `SIGN`), `AssA` (`-0.087652` vs. `LENGTH`, `-0.240079` vs. `SIGN`), and `IDSW` (`+23` vs. `LENGTH`, `+32` vs. `SIGN`).
  - *Mechanism clue:* In `block_and_oracle_stats.json`, `VALUE` marks `10.4345%` (`10,238 / 98,117`) of candidate edges positive (vs. `5.6378%` for `KEEP`, `5.1976%` for `EDGE`, `5.1823%` for `LENGTH`, `5.3396%` for `SIGN`, and `6.1935%` for `ORACLE`), indicating over-permissive positive edge scoring (`actions_link = 5,317`, `actions_new = 284`) without threshold calibration, which helps link across some fragments (`IDF1` vs. `EDGE/LENGTH/SIGN`) at the cost of extra identity merges/switches (`IDSW = 1,030`) and lower `AssA`/`HOTA` than `KEEP`, `SIGN`, `LENGTH`, and `MK3`.

---

## Q2. Same-State Counterfactual Analysis (`at VALUE's Pre-Decision States`, `509` Blocks Across `dev8`)

Per protocol, counterfactual replay evaluates each control's Hungarian action at `VALUE`'s exact pre-decision states (`509` blocks across `dev8`). Blocks with any changed decision are stratified by changed-edge regime priority **`mixed > incomplete > pure`** (`mixed`: any involved node/history contains multiple matched GT IDs; `incomplete`: unmatched predictions or GT prefix not fully covered by the two nodes; `pure`: complete single-ID same or different GT segments).

### Q2.1 Complete Stratified Counterfactual Summary (`evidence/counterfactual_strata.csv` & `counterfactual_cases.json`)

| Comparison | `blocks_total` | `blocks_identical` | `blocks_changed` | `mixed` (chg / + / - / `delta_U`) | `incomplete` (chg / + / - / `delta_U`) | `pure` (chg / `delta_U`) | `total_delta_U` | Node Breakdown (`same` / `diff_p` / `val_link` / `ctrl_link`) |
|---|---:|---:|---:|---|---|---|---:|---|
| `VALUE_vs_NEW` | 509 | 8 | 501 | `439` (`434+` / `5-` / `+64954.866733`) | `62` (`62+` / `0-` / `+9787.187777`) | `0` (`0.0`) | **`+74742.054509`** | `284` / `0` / `5,317` / `0` |
| `VALUE_vs_CONST` | 509 | 178 | 331 | `308` (`295+` / `13-` / `+36132.167337`) | `23` (`18+` / `5-` / `+1104.132514`) | `0` (`0.0`) | **`+37236.299851`** | `2,534` / `2,875` / `10` / `182` |
| `VALUE_vs_KEEP` | 509 | **345** | **164** | `141` (`65+` / `76-` / **`-42.336398`**) | `23` (`9+` / `14-` / **`-30.396723`**) | `0` (`0.0`) | **`-72.733121`** | `5,321` / `144` / `64` / `72` |
| `VALUE_vs_EDGE` | 509 | 316 | 193 | `175` (`92+` / `83-` / `+379.242561`) | `18` (`10+` / `8-` / `+67.067023`) | `0` (`0.0`) | **`+446.309585`** | `5,201` / `84` / `305` / `11` |
| `VALUE_vs_LENGTH` | 509 | 319 | 190 | `172` (`88+` / `84-` / `+302.638244`) | `18` (`9+` / `9-` / `+42.228048`) | `0` (`0.0`) | **`+344.866292`** | `5,214` / `71` / `305` / `11` |
| `VALUE_vs_SIGN` | 509 | 363 | 146 | `126` (`62+` / `64-` / `+50.742300`) | `20` (`10+` / `10-` / `+33.193523`) | `0` (`0.0`) | **`+83.935822`** | `5,326` / `67` / `186` / `22` |
| `VALUE_vs_ORACLE` | 509 | 204 | 305 | `283` (`0+` / `283-` / `-10904.921495`) | `22` (`0+` / `22-` / `-242.110094`) | `0` (`0.0`) | **`-11147.031588`** | `4,084` / `1,130` / `285` / `102` |

*(Zero-delta changed blocks `zero_blocks` = `0` across every stratum and comparison; `first3_zero_changed = []` for all 7 comparisons.)*

### Q2.2 Exact Case Locators from `evidence/counterfactual_cases.json`

1. **`VALUE_vs_KEEP` (`345` identical / `164` changed, `total_delta_U = -72.733121`):**
   - `first3_pos` (positive local gains where `VALUE` escapes a corrupted/wrong-ID `S0` continuation or links a broken segment):
     - `dancetrack0012:[136,150]:s0_15` (`incomplete`, `delta_U = +1.840844`): node `s0_tid=15` (`gt=4`) linked to `uid:9` (`gt=4`) instead of `NEW`.
     - `dancetrack0012:[361,375]:s0_1` (`mixed`, `delta_U = +14.490565`): node `s0_tid=1` (`gt=[1,2]`) switched from impure `uid:1` (`gt=[1,2,4,6,9]`, `U_ctrl = -8.588624`) to `uid:10` (`gt=[1,3,4]`, `U_value = +5.901941`).
     - `dancetrack0012:[376,390]:s0_1` (`mixed`, `delta_U = +8.307003`): node `s0_tid=1` (`gt=[2]`) avoided impure `uid:1` (`U_ctrl = -8.311890`) by choosing `uid:21` (`U_value = -0.004887`).
   - `first3_neg` (collateral harm where `VALUE` breaks valid continuations or swaps onto impure histories):
     - `dancetrack0012:[91,105]:s0_9` (`incomplete`, `delta_U = -1.191309`): `s0_tid=9` (`gt=4`) emitted `NEW` instead of continuing `uid:9` (`gt=4`).
     - `dancetrack0012:[106,120]:s0_13` (`mixed`, `delta_U = -3.336326`): `s0_tid=13` (`gt=11`) emitted `NEW` instead of `uid:13` (`gt=[6,9,11]`).
     - `dancetrack0012:[121,135]:s0_13` (`mixed`, `delta_U = -2.861328`): `s0_tid=13` (`gt=[9,11]`) switched from `uid:13` (`U_ctrl = +4.157237`) to `uid:15` (`U_value = +1.295909`).

2. **`VALUE_vs_EDGE` (`316` identical / `193` changed, `total_delta_U = +446.309585`):**
   - `first3_pos`: `dancetrack0012:[136,150]:s0_13` (`mixed`, `+3.303413`), `dancetrack0012:[316,330]:s0_12` (`incomplete`, `+24.830802`), `dancetrack0012:[361,375]:s0_1` (`mixed`, `+23.283962`).
   - `first3_neg`: `dancetrack0012:[106,120]:s0_13` (`mixed`, `-3.336326`), `dancetrack0012:[151,165]:s0_11` (`mixed`, `-2.673709`), `dancetrack0012:[166,180]:s0_16` (`incomplete`, `-0.010148`).

3. **`VALUE_vs_LENGTH` (`319` identical / `190` changed, `total_delta_U = +344.866292`):**
   - `first3_pos`: `dancetrack0012:[136,150]:s0_13` (`mixed`, `+3.303413`), `dancetrack0012:[361,375]:s0_1` (`mixed`, `+23.283962`), `dancetrack0012:[376,390]:s0_1` (`mixed`, `+17.883259`).
   - `first3_neg`: `dancetrack0012:[106,120]:s0_13` (`mixed`, `-3.336326`), `dancetrack0012:[151,165]:s0_11` (`mixed`, `-2.673709`), `dancetrack0012:[166,180]:s0_16` (`incomplete`, `-0.010148`).

4. **`VALUE_vs_SIGN` (`363` identical / `146` changed, `total_delta_U = +83.935822`):**
   - `first3_pos`: `dancetrack0012:[76,90]:s0_9` (`incomplete`, `+11.445021`), `dancetrack0012:[346,360]:s0_15` (`mixed`, `+5.904796`), `dancetrack0012:[361,375]:s0_1` (`mixed`, `+31.872585`).
   - `first3_neg`: `dancetrack0012:[106,120]:s0_13` (`mixed`, `-3.336326`), `dancetrack0012:[136,150]:s0_4` (`mixed`, `-5.530210`), `dancetrack0012:[151,165]:s0_13` (`mixed`, `-0.654822`).

5. **Other Comparisons (`NEW`, `CONST`, `ORACLE`):**
   - `VALUE_vs_NEW` (`8` identical / `501` changed, `total_delta_U = +74742.054509`): `first3_pos` = `dancetrack0012:[16,30]:s0_1` (`incomplete`, `+160.227273`), `dancetrack0012:[31,45]:s0_1` (`mixed`, `+192.467771`), `dancetrack0012:[46,60]:s0_1` (`mixed`, `+198.807083`); `first3_neg` = `dancetrack0012:[616,630]:s0_1` (`mixed`, `-8.269347`), `dancetrack0012:[631,645]:s0_1` (`mixed`, `-6.097347`), `dancetrack0012:[646,660]:s0_1` (`mixed`, `-7.351494`).
   - `VALUE_vs_CONST` (`178` identical / `331` changed, `total_delta_U = +37236.299851`): `first3_pos` = `dancetrack0012:[46,60]:s0_9` (`mixed`, `+75.085520`), `dancetrack0012:[61,75]:s0_9` (`mixed`, `+68.922660`), `dancetrack0012:[76,90]:s0_9` (`mixed`, `+87.585149`); `first3_neg` = `dancetrack0037:[811,825]:s0_2` (`mixed`, `-13.658474`), `dancetrack0037:[826,840]:s0_2` (`mixed`, `-9.755936`), `dancetrack0037:[841,855]:s0_2` (`mixed`, `-9.539461`).
   - `VALUE_vs_ORACLE` (`204` identical / `305` changed, `total_delta_U = -11147.031588`, `0` positive blocks): `first3_neg` = `dancetrack0012:[76,90]:s0_13` (`incomplete`, `-17.232088`), `dancetrack0012:[91,105]:s0_11` (`mixed`, `-5.630276`), `dancetrack0012:[106,120]:s0_11` (`mixed`, `-25.232762`).

### Q2.3 Answer to Q2

- **Zero `pure` changes:** Across all 7 counterfactual comparisons, `pure` changed blocks = **`0`** (`delta_U = 0.0`), meaning `VALUE` and every control agree on every clean, complete single-identity transition; all action divergence occurs in `mixed` (`126`–`439` blocks) and `incomplete` (`18`–`62` blocks) states.
- **Same-state vs. `KEEP`:** `VALUE` matches `KEEP` on `345/509` blocks (`67.78%`) and diverges on `164` blocks (`141` `mixed`, `23` `incomplete`), yielding a net **negative** local payoff difference in **both** active strata (`mixed: 65+ / 76-`, `delta_U = -42.336398`; `incomplete: 9+ / 14-`, `delta_U = -30.396723`; total `-72.733121`).
- **Same-state vs. learned controls (`EDGE`, `LENGTH`, `SIGN`):** Although `VALUE` achieves positive same-state `delta_U` over `EDGE` (`+446.309585`), `LENGTH` (`+344.866292`), and `SIGN` (`+83.935822`), those local greedy-block gains fail to translate into closed-loop `HOTA` or `AssA` improvements over `LENGTH` and `SIGN` (or `KEEP`), showing that single-step `U` regression at teacher/pre-decision states does not solve closed-loop error accumulation.

---

## Q3. Closed-Loop TrackEval, Offline `ORACLE`, and Closure Scope

### Q3.1 Paired Per-Sequence Closed-Loop TrackEval (`VALUE` vs. `R = MK3` and `L = KEEP`)

| Sequence | Frames | `VALUE` HOTA / AssA / IDF1 / IDSW | `MK3` (`R`) HOTA / AssA / IDF1 / IDSW | `KEEP` (`L`) HOTA / AssA / IDF1 / IDSW | `VALUE - MK3` HOTA (IDSW) | `VALUE - KEEP` HOTA (IDSW) |
|---|---:|---|---|---|---:|---:|
| `dancetrack0012` | 1,203 | `48.391065 / 28.995579 / 46.070333 / 184` | `53.420115 / 35.382283 / 52.552907 / 143` | `53.517675 / 35.466456 / 52.718118 / 144` | `-5.029050` (`+41`) | `-5.126610` (`+40`) |
| `dancetrack0020` | 583 | `58.391178 / 46.021593 / 57.175428 / 361` | `60.086173 / 48.569223 / 60.368461 / 331` | `60.218555 / 48.762447 / 59.610851 / 333` | `-1.694995` (`+30`) | `-1.827377` (`+28`) |
| `dancetrack0024` | 763 | `93.946689 / 92.848366 / 97.842204 / 3` | `95.102501 / 95.146650 / 99.236472 / 2` | `93.946689 / 92.848366 / 97.842204 / 3` | `-1.155812` (`+1`) | `0.000000` (`0`) |
| `dancetrack0033` | 803 | `70.955187 / 59.240764 / 79.782220 / 66` | `71.080965 / 60.623270 / 81.456200 / 53` | `71.736193 / 60.578990 / 80.058508 / 53` | `-0.125778` (`+13`) | `-0.781006` (`+13`) |
| `dancetrack0037` | 1,203 | `68.166107 / 50.500816 / 63.835699 / 39` | `65.639305 / 47.245914 / 66.384778 / 37` | `67.128879 / 48.977828 / 63.328300 / 37` | **`+2.526802`** (`+2`) | **`+1.037228`** (`+2`) |
| `dancetrack0044` | 1,203 | `39.441648 / 19.805822 / 32.397376 / 284` | `38.949746 / 19.209635 / 32.709040 / 247` | `38.192979 / 18.439741 / 31.844646 / 262` | **`+0.491902`** (`+37`) | **`+1.248670`** (`+22`) |
| `dancetrack0053` | 1,204 | `82.691860 / 74.026483 / 83.004616 / 11` | `87.758374 / 83.388484 / 92.706672 / 9` | `82.679129 / 74.023116 / 83.004616 / 11` | `-5.066514` (`+2`) | **`+0.012732`** (`0`) |
| `dancetrack0086` | 603 | `69.227904 / 56.768984 / 73.112753 / 82` | `69.950467 / 57.973337 / 74.633258 / 82` | `69.950467 / 57.973337 / 74.633258 / 82` | `-0.722563` (`0`) | `-0.722563` (`0`) |

- In closed-loop `COMBINED_SEQ`, `VALUE` achieves `HOTA = 62.086964`, `DetA = 82.259083`, `AssA = 47.023714`, `IDF1 = 59.722640`, `MOTA = 89.575704`, `IDSW = 1,030`, `FP = 2,437`, `FN = 4,987`, `Frag = 1,301`, losing on `6/8` sequences against `MK3` (with severe regressions on `dancetrack0053`: `-5.066514`, `dancetrack0012`: `-5.029050`, and `dancetrack0020`: `-1.694995`) and increasing `IDSW` in `7/8` sequences (`+126` total).

### Q3.2 Offline `ORACLE` Reference (Strictly Non-Deployable Diagnostic Only)

- **Aggregate (`COMBINED_SEQ`, `7,565` frames, `evidence/oracle_metrics.csv`):**
  - `HOTA = 80.247450` (`80.24744987487793`), `DetA = 82.784957`, `AssA = 77.863050`, `IDF1 = 87.327120`, `MOTA = 89.538712`, `IDSW = 1,052`, `FP = 2,441`, `FN = 4,991`, `Frag = 1,307`.
- **Per-Sequence `ORACLE` HOTA / AssA / IDF1 / IDSW:**
  - `dancetrack0012`: `70.210665 / 60.583174 / 73.212178 / 178`
  - `dancetrack0020`: `70.529515 / 66.710311 / 77.612250 / 378`
  - `dancetrack0024`: `95.144916 / 95.231527 / 99.214341 / 4`
  - `dancetrack0033`: `86.721539 / 86.495751 / 95.676906 / 61`
  - `dancetrack0037`: `92.033499 / 91.862285 / 97.891876 / 44`
  - `dancetrack0044`: `77.372247 / 75.261098 / 89.579188 / 275`
  - `dancetrack0053`: `92.469156 / 92.555779 / 98.900546 / 10`
  - `dancetrack0086`: `86.011899 / 86.356527 / 95.342114 / 102`
- **Epistemic Boundary:** `ORACLE` uses post-lock `dev8` GT directly to compute true `U` on its own greedy block histories (`10.6002s` scoring after all 128 deployable prediction files were locked). It is **strictly a non-deployable recoverability diagnostic** under the fixed 15-frame `S0`-node block decoder — **NOT** a claimable global upper bound (note even `ORACLE` incurs `1,052` IDSW from `S0`-node purity limits and greedy block commitments), and cannot be used for model selection or to offset `VALUE`'s gate failure.

### Q3.3 Explicit Limitations, Stop/Closure Verification, & Prohibited Extrapolations

- **Limitations Recorded on Disk (`report.json`):**
  1. Development subset `motion_dev8` (`8` sequences, `7,565` frames) only; upstream YOLOX-X detector saw DanceTrack `train` (including `dev8`).
  2. Single training seed (`73`) on `train32`; `val25` and `test35` remain untouched.
  3. System linkers (`K3`–`K5`, `MK3`–`MK5`) drop rare negative-lag overlap rows (`78,520`–`78,531` emitted vs. `78,549` in block decoders).
  4. `independent_reproduction_claimed: false`; run executed from dirty workspace (`git.commit = 4b569a02a4c4e11ed03f6638b616ed5a68cf9c66`, untracked `scripts/s42_resume_004.py`).
- **Strict Closure & Non-Escalation Check:**
  - `decision = FAIL_CLOSE_S42_NO_RETUNE` is recorded identically in `README.md`, `report.json`, `checks.json`, and `findings.json`.
  - **Prohibited actions under this closure:** no retuning (no block length, threshold, calibration, loss, or seed-cherry-picking retries), no 3-seed confirmation (`13, 37, 73`), no `val25` or `test35` evaluation, and no extrapolation to SportsMOT or MOT17.
