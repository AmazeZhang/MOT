# S36-rev2 Claims & Scientific Review (`CLAIMS_FROM_RESULTS.md`)

- **Experiment ID:** `s36_rev2_st_idc_unlock_and_test35_20261213` (`version: 2`)
- **Protocol:** [`manifests/protocols/s36_rev2_st_idc_unlock_and_test35_20261213.yaml`](../../../manifests/protocols/s36_rev2_st_idc_unlock_and_test35_20261213.yaml) (`sha256: e6597ca304aeead886deb0e62504928498eec6852a2d6e5ffefe26dbaf55d2d8`, `deviations: []`)
- **Task Document:** [`docs/a2a/S36_REV2_ST_IDC_UNLOCK_AND_TEST35_TASK.md`](../../../docs/a2a/S36_REV2_ST_IDC_UNLOCK_AND_TEST35_TASK.md)
- **Code Commit / Dirty Record:** `c41f2d1a7f340bf487c8bcfd2af85d5befb495bc` (`dirty: true`; `s36_*.py` & `s36r2_*.py` recorded in `dirty_source_record.json`)
- **Authoritative Sources Verified:**
  - `reports/feasibility/s36_rev2_st_idc_unlock_and_test35_20261213/` (`README.md`, `aggregate_metrics.csv`, `per_sequence_metrics.csv`, `dev8_internal_metrics.csv`, `learning_curves.csv`, `diagnostics.json`, `cases.jsonl`, `causality_checks.json`, `test35_packaging_verification.json`, `calibration_lock.json`, `runtime_lock.json`, `run_manifest.json`, `checks.json`)
  - Cross-checked against S36 v1 anchor (`reports/feasibility/s36_amodal_sam2_st_idc_mot_20261213/aggregate_metrics.csv`)
- **Verdict:** **`SUPPORTED_WITH_EXPLICIT_BOUNDARIES_AND_KINEMATIC_PARITY_NUANCE`**
  - Protocol Stage C breakthrough gate (`max(A4, A5) >= 68.0`, `>= +0.80 HOTA` or `>= +1.50 AssA` over `A2`, `> A3`) and Stage D blind `test35` packaging gates **PASSED** (`A5_ST_IDC_SPLIT_LINK = 68.548 HOTA`).
  - **Critical Scientific Nuance:** Most of the `+1.56` to `+1.58` HOTA jump from strictly online `A2 (66.972)` to near-online `A3/A4/A5 (68.439–68.548)` comes from **bounded lookahead tracklet linking (`W <= 60f`)** rather than the learned `ST-IDC` transformer or collision splitting. Over the zero-parameter kinematic linker control `A3_KIN_LINK_CTRL (68.533)`, `A5_ST_IDC_SPLIT_LINK (68.548)` improves aggregate HOTA by only **`+0.015`** (`+0.030 AssA`, `+0.364 IDF1`, `7/6/12` per-sequence W/T/L), while `A4_ST_IDC_LINK (68.439)` achieves the strongest `IDF1 (72.423, +0.633 vs A3)` and lowest `IDSW (1,358, -10 vs A3)`.
- **Recommended Next Action:** Preserve the complete S36-rev2 report bundle and verified blind `test35` ZIPs (`A0`, `A2`, `A5` under `/media/imc/data/mot-data/submissions/s36_rev2/`); optionally perform manual CodaBench submission of `test35` ZIPs and/or proceed to research-approved multi-seed (`13, 37, 73`) / second-benchmark validation. Do NOT auto-upload or auto-launch S37 without explicit approval.

---

## 1. Read-Only Reuse, Anchor Parity & Operational Invariants

### Supported Claims
1. **Exact `A0/A1/A2` Anchor Parity Against S36 v1 (`max_abs_diff = 0.0`):**
   - S36-rev2 symlinked the unmodified S36 v1 `val25` track outputs for `A0_S0_PERSISTENT_SAM2`, `A1_S0_RULE_CTRL`, and `A2_S0_M3_ONLINE` and re-scored all 6 arms (`A0..A5`) together under unified CPU TrackEval (`scripts/s36_score.py`, `envs/s01-motip`).
   - All three online anchors match S36 v1 identically to full floating-point precision:
     - `A0_S0_PERSISTENT_SAM2`: `64.057457447052` HOTA (`75.321400` DetA, `54.693526` AssA, `67.921289` IDF1, `83.645424` MOTA, `1025` IDSW, `14092` FP, `21705` FN, `3363` Frag).
     - `A1_S0_RULE_CTRL`: `64.31041955947876` HOTA (`75.763190` DetA, `54.797417` AssA, `68.104716` IDF1, `84.416917` MOTA, `1102` IDSW, `13185` FP, `20798` FN, `3329` Frag).
     - `A2_S0_M3_ONLINE`: `66.97162389755249` HOTA (`79.446632` DetA, `56.615955` AssA, `68.862821` IDF1, `87.504219` MOTA, `1413` IDSW, `9554` FP, `17167` FN, `2704` Frag).
   - Exported CSVs match source TrackEval JSON with `max_abs_diff = 0.000e+00` (`checks.json`).
2. **S36 v1 Cache Integrity & Safety Compliance:**
   - `147` reused S36 v1 files (`cache/train40`, `cache/val25`, `m3_train32.pt`, `m3_train40.pt`, `stage_a1` tracks) passed SHA-256 verification with `0` mismatches (`diagnostics.json`, `runtime_lock.json`).
   - Physical GPUs `0` and `5` were excluded (`gpu_allowlist = [1, 2, 3, 4, 6, 7]`); `mot-det` (`310` packages) remained immutable; zero heuristic DINOv2 or Meta-gated weights were used (`Apache-2.0` `sam2.1_hiera_large.pt` + clean `S26` `YOLOX-X` with `gt_read = false`).
   - Resources stayed well within protocol ceilings: `5188.9s` (`1.441h <= 4.5h`), `2.058 GPUh <= 20.0 GPUh`, `0.283 GiB <= 15.0 GiB`, peak VRAM `2.170 GiB`. One failed Stage C profiling attempt (`c_prof_a3_kin_link_ctrl_r1`, exit code `1`, `108.5s`, calling `s36_worker.py` instead of `s36r2_worker.py`) is preserved in `run_manifest.json` alongside its successful retry `c_prof_a3_kin_link_ctrl_r2`.

---

## 2. Stage B: Zero-Leakage Internal Training & Calibration (`motion_train32 -> motion_dev8 -> train40`)

### Supported Claims
1. **Strict Split Hygiene (`train40 ∩ val25 = ∅`, `train40 ∩ test35 = ∅`):**
   - `STIDCNet` (`478,338` trainable parameters) was first trained strictly on `motion_train32` (`32` sequences, `1,106` windows, `38,759` edges / `11,793` positives, `seed=73`, `24` epochs: `loss 0.3703 -> 0.0951`, `focal_bce 0.2244 -> 0.0630`, `infonce 0.4171 -> 0.0916`).
   - Discrete linking thresholds were calibrated strictly on `motion_dev8` (`8` sequences, `7,565` frames, zero `val25` access), yielding the locked configuration (`calibration_lock.json`):
     - `A3_KIN_LINK_CTRL`: `0.35` (`A3_kin_035`)
     - `A4_ST_IDC_LINK`: `0.40` (`A4_link_040`)
     - `A5_ST_IDC_SPLIT_LINK`: `0.45` (`A5_split_045`, with `a5_split_miou = 0.55`, `a5_split_nu = 0.45`, `a5_min_run = 2`)
   - On `motion_dev8`, all three near-online linkers improved over `A2_S0_M3_ONLINE`:

| `motion_dev8` Condition (`7,565` frames) | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | ΔHOTA vs A2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A2_S0_M3_ONLINE` | 61.927 | 79.839 | 48.253 | 61.141 | 87.953 | 814 | — |
| `A3_KIN_LINK_CTRL` (`th=0.35`) | 62.349 | 79.618 | 49.039 | 62.709 | 87.969 | 789 | `+0.423` |
| `A4_ST_IDC_LINK` (`th=0.40`) | 62.329 | 79.533 | 49.059 | 62.943 | 87.979 | 783 | `+0.402` |
| `A5_ST_IDC_SPLIT_LINK` (`th=0.45`) | 62.371 | 79.593 | 49.090 | 62.993 | 87.965 | 790 | `+0.444` |

2. **Final `train40` Fit (`st_idc_train40.pt`):**
   - Trained with the identical locked recipe on all `40` `train40` sequences (`seed=73`, `1,400` windows, `53,166` edges / `16,271` positives, `24` epochs: `loss 0.3755 -> 0.1169`, `focal_bce 0.2233 -> 0.0766`, `infonce 0.4350 -> 0.1150`; zero NaNs).

### Stage B Calibration Boundary
- Every chosen threshold (`A3=0.35`, `A4=0.40`, `A5=0.45`) landed on the **lowest endpoint** of its candidate grid (`[0.35..0.65]`, `[0.40..0.75]`, `[0.45..0.72]`), and `A5` beat `A3` on `dev8` by only `+0.021` HOTA (`62.371` vs `62.349`). No lower thresholds were explored (frozen protocol grid).

---

## 3. Stage C: Unseen `DanceTrack val25` 6-Arm Outcomes & Mechanism Analysis

### Aggregate Unseen `val25` Results (`25` sequences, `25,508` frames, `seed=73`)

| Arm | Latency | HOTA | DetA | AssA | IDF1 | MOTA | IDSW (`HighOvl` / `AfterGap`) | FP | FN | Frag | `dt0004` FPS / VRAM |
| :--- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `A0_S0_PERSISTENT_SAM2` | Online `0f` | 64.057 | 75.321 | 54.694 | 67.921 | 83.645 | 1025 (640 / 794) | 14092 | 21705 | 3363 | 12.14 / 2.170 GiB |
| `A1_S0_RULE_CTRL` | Online `0f` | 64.310 | 75.763 | 54.797 | 68.105 | 84.417 | 1102 (705 / 805) | 13185 | 20798 | 3329 | 12.12 / 2.170 GiB |
| `A2_S0_M3_ONLINE` | Online `0f` | 66.972 | 79.447 | 56.616 | 68.863 | 87.504 | 1413 (937 / 821) | 9554 | 17167 | 2704 | 11.93 / 2.170 GiB |
| `A3_KIN_LINK_CTRL` | Near-online `<=60f` | 68.533 | 79.188 | 59.471 | 71.790 | 87.524 | 1368 (920 / 784) | 9540 | 17182 | 2708 | 11.93 / 2.170 GiB |
| `A4_ST_IDC_LINK` | Near-online `<=60f` | 68.439 | 79.007 | 59.436 | **72.423** | 87.523 | **1358 (912 / 776)** | 9535 | 17199 | 2710 | 11.88 / 2.170 GiB |
| `A5_ST_IDC_SPLIT_LINK` | Near-online `<=60f` | **68.548** | 79.182 | **59.501** | 72.153 | 87.519 | 1380 (926 / 788) | 9528 | 17192 | 2708 | 11.84 / 2.170 GiB |

### Supported Claims
1. **Strictly Online `A2_S0_M3_ONLINE` Anchor (`0f` latency):**
   - `A2_S0_M3_ONLINE = 66.972` HOTA beats `A0_S0_PERSISTENT_SAM2 (64.057)` by **`+2.914`** HOTA (`+4.125` DetA, `+1.922` AssA, `+0.942` IDF1, `+3.859` MOTA; `25/25` sequence wins), beats `A1_S0_RULE_CTRL (64.310)` by **`+2.661`** HOTA (`25/25` wins), beats protocol-pinned CVPR 2026 `FDTA_HUNGARIAN (64.919)` by **`+2.053`** HOTA (`+2.334` vs `FDTA_ORIG = 64.638`), and beats Phase 1 `B2_PAFPN_RT_3seed_mean (59.607)` by **`+7.365`** HOTA.
2. **Protocol Stage C Breakthrough Gate Passed (`A5_ST_IDC_SPLIT_LINK`):**
   - `A5_ST_IDC_SPLIT_LINK = 68.548` HOTA (`68.5477`) satisfies all three pre-registered criteria of `stage_c_val25_st_idc_breakthrough_gate`:
     - `HOTA >= 68.0`: **PASS** (`68.548`, `+0.548` above threshold; `-1.452` below the `70.0` stretch target).
     - `ΔHOTA vs A2 >= +0.80` (`+1.5761`) and `ΔAssA vs A2 >= +1.50` (`+2.8855`): **PASS**.
     - `A5 > A3` (`68.5477 > 68.5333`, `+0.0145`): **PASS**.
   - Relative to `A2`, all three bounded-lookahead linkers (`A3/A4/A5`) deliver substantial association gains:
     - `A3` vs `A2`: `+1.562` HOTA (`14/8/3` W/T/L), `+2.855` AssA, `+2.927` IDF1, `-45` IDSW (`-37` AfterGap).
     - `A4` vs `A2`: `+1.467` HOTA (`14/3/8` W/T/L), `+2.820` AssA, `+3.560` IDF1 (`19/25` seq wins), `-55` IDSW (`-45` AfterGap).
     - `A5` vs `A2`: `+1.576` HOTA (`15/3/7` W/T/L), `+2.885` AssA (`16/25` wins), `+3.291` IDF1 (`18/25` wins), `-33` IDSW (`-33` AfterGap).
3. **Reproducible Sequence-Level Mechanisms (`cases.jsonl`, `per_sequence_metrics.csv`, `diagnostics.json`):**
   - **Strongest positive gain (`dancetrack0007`):** `A2 (76.505) -> A3/A4/A5 (85.857 HOTA, +9.352; AssA +16.804; IDF1 +14.170; IDSW 16 -> 12)`, eliminating the newborn fragmentation at frame `369` (`gap=4`).
   - **Learned + split recovery (`dancetrack0014`):** `A2 (52.445)` and `A3 (51.972)` are improved by `A4 (55.355, +3.383 vs A3)` and `A5 (57.988, +6.015 vs A3, +5.543 vs A2)`.
   - **Failure / collateral harm case (`dancetrack0026`):** `A5` regresses to `45.589` HOTA (`-1.707` vs `A2 = 47.295`, `-2.111` vs `A3 = 47.700`; `IDF1 47.616` vs `A3 = 50.792`; `IDSW 173` vs `169`), showing that aggressive collision splitting (`169` splits, `308` links across `12,639` candidates in `A5` vs `187` links in `A4` and `98` links in `A3`) can over-fragment and mis-stitch dense rapid-crossing sequences.
   - **Unchanged clean baseline (`dancetrack0018`):** `0.0` delta across `A2/A3/A4/A5` (`89.088 HOTA`, `0` IDSW).
   - **Minor `DetA` trade-off (`-0.259` to `-0.439` vs `A2`):** `MIN_GAP_DT = -3` permits up to 3-frame overlap during tracklet stitching, where causal per-frame ID deduplication suppresses duplicate rows (`-41` rows on `test35` in `A5`), slightly lowering `DetA` (`79.447 -> 79.007..79.188`) while raising `MOTA` (`+0.015..+0.020`).

### Critical Scientific Nuance: Bounded Lookahead (`A3`) vs Learned `ST-IDC` (`A4/A5`)
- **What actually drives the `+1.56` HOTA jump:** Zero-parameter kinematic linking (`A3_KIN_LINK_CTRL = 68.533 HOTA / 59.471 AssA`) already accounts for **`99.1%` of `A5`'s HOTA gain over `A2`** (`+1.5616` out of `+1.5761`) and **`99.0%` of `A5`'s AssA gain** (`+2.8552` out of `+2.8855`).
- **What learned `ST-IDC` (`A4/A5`) adds — and does NOT add:**
  - `A5` vs `A3` aggregate HOTA margin is **only `+0.0145` (`68.548` vs `68.533`)**, with **`+0.030` AssA** (`59.501` vs `59.471`), **`-0.004` MOTA**, and **`+12` more IDSW** (`1,380` vs `1,368`; `AfterGap` `788` vs `784`). Per sequence on `val25`, `A5` vs `A3` is **`7` wins / `6` ties / `12` losses** in HOTA (`dancetrack0014 +6.015` and `dancetrack0090 +1.046` offset by `dancetrack0026 -2.111`, `dancetrack0034 -1.437`, `dancetrack0019 -1.414`, `dancetrack0025 -0.961`, `dancetrack0063 -0.837`, etc.).
  - `A4_ST_IDC_LINK` (`68.439 HOTA`, `-0.094` vs `A3`, `9/7/9` HOTA W/T/L vs `A3`) achieves the **best `IDF1 = 72.423`** (`+0.633` over `A3`, `13/25` seq wins) and **lowest `IDSW = 1,358`** (`-10` vs `A3`, `-22` vs `A5`) and **lowest `AfterGap = 776` / `HighOvl = 912`** among linked arms.
  - Thus, for thesis writing, the supported claim is **NOT** that `STIDCNet` or collision splitting yields a large HOTA breakthrough over kinematic linking; rather:
    1. **`S0 + M3` (`A2`)** provides the primary online breakthrough (`+2.914` HOTA over persistent SAM 2 `A0`, `+2.053` over `FDTA`).
    2. **Bounded lookahead (`W <= 60f`) tracklet linking** provides the `+1.56` HOTA / `+2.86` AssA near-online boost (`A3/A4/A5` reaching `~68.5` HOTA).
    3. **Learned `ST-IDC` (`A4/A5`)** exhibits **near-parity with `A3` on aggregate HOTA (`-0.094` to `+0.015`)** while providing clearer long-horizon identity consistency improvements in **`IDF1` (`+0.364` to `+0.633` over `A3`)** and `IDSW` reduction in `A4` (`-10`), with `A5` collision splitting acting as a high-variance trade-off (`+0.109` HOTA vs `A4`, but `-0.270` IDF1 and `+22` IDSW).

---

## 4. Causal Latency, Prefix Truncation Parity & Blind `test35` Packaging

### Supported Claims
1. **Throughput, VRAM & Real-Video Bounded Causality (`causality_checks.json`):**
   - On GPU 1 (`batch=1`, `dancetrack0004`, `1,203` frames), end-to-end runtime stays at **`11.84–12.14 FPS`** and **`2.170 GiB`** peak VRAM across all 6 arms (`A0: 12.14`, `A1: 12.12`, `A2: 11.93`, `A3: 11.93`, `A4: 11.88`, `A5: 11.84` FPS).
   - Physical truncation parity passed with **`0` exact diffs**:
     - `val25` `dancetrack0004` (`A0/A1/A2` `200f` prefix: `792` rows, `0` diffs; `A3/A4/A5` `260f -> 200f` prefix: `792 / 791 / 792` rows, `0` diffs, `max_lookahead_verified = 60 <= 60`).
     - `test35` `dancetrack0003` (`A0/A2` `200f` and `A5` `260f -> 200f`: `2,168` rows, `diffs_le_200 = 0`, `cache_trunc_diffs_le_200 = 0`, `gt_read = false`).
2. **Blind `DanceTrack test35` CodaBench ZIP Packaging (`test35_packaging_verification.json`):**
   - `A0_S0_PERSISTENT_SAM2_test35.zip` (`277,287` rows, `sha256: 258f2583...`), `A2_S0_M3_ONLINE_test35.zip` (`277,287` rows, `sha256: 9fc8cb21...`), and `A5_ST_IDC_SPLIT_LINK_test35.zip` (`277,246` rows, `sha256: 30a323d6...`) all passed `35/35` sequence, `38,551` frame, and `gt_read = false` checks under `/media/imc/data/mot-data/submissions/s36_rev2/`.
   - `auto_upload_executed = false` (no automatic CodaBench submission).

---

## 5. Explicit Boundaries & Forbidden Claims

Do **NOT** claim any of the following from S36-rev2 evidence:
1. **No large HOTA advantage of learned `ST-IDC` over kinematic linking:** Do NOT claim `STIDCNet` or collision splitting (`A5`) outperforms the zero-parameter kinematic linker `A3` meaningfully on HOTA (`+0.015` aggregate HOTA, `7/6/12` per-sequence W/T/L); state clearly that bounded lookahead (`W <= 60f`) drives `~99%` of the HOTA gain over `A2`, while `ST-IDC`'s distinct empirical signal is `IDF1` (`+0.364` to `+0.633` over `A3`).
2. **No `70+` HOTA claim:** Stretch target `70.0` was not reached (`68.548`, `-1.452` short).
3. **No `0f`-online equivalence for `A3/A4/A5`:** `A3/A4/A5` incur up to `W = 60` frames of emission latency (near-online) and must always be separated from `0f`-online `A0/A1/A2` (`66.972` max).
4. **No `test35` accuracy claims:** `test35` ZIPs are packaged and verified for format/causality only; official CodaBench ground-truth scores are unavailable locally.
5. **No multi-seed or cross-benchmark claims:** All S36-rev2 runs used `seed=73` on `DanceTrack` only; multi-seed variance (`13, 37, 73`) and generalization to `SportsMOT`/`MOT17` remain untested.
