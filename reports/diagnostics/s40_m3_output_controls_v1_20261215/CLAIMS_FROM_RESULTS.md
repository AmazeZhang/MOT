# Claims From Results: S40 (`s40_m3_output_controls_v1_20261215`)

**Verification Basis:** Direct read-only review of `manifests/protocols/s40_m3_output_controls_v1_20261215.yaml`, `docs/a2a/S40_M3_OUTPUT_CONTROLS_TASK.md`, `scripts/s40_controls.py`, `scripts/s40_score.py`, `scripts/s40_common.py`, `scripts/s40_run.py`, and `reports/diagnostics/s40_m3_output_controls_v1_20261215/{README.md,aggregate_metrics.csv,per_sequence_metrics.csv,learning_curves.csv,cases.jsonl,diagnostics.json,run_manifest.json,checks.json}`.

- **Run Status & Decision:** `STATUS = COMPLETED` (`LOCK -> FIT -> SCORE -> EXPORT` on `motion_dev8`, `7/7` aggregate rows, `56/56` per-sequence rows) | Frozen Gate Outcome: **`STOP_MECHANISM_ROUTE_NO_RETUNING`** (`0/5` gate checks passed; `gate.passed = false`).
- **Provenance & Code State:** Protocol SHA-256 `faa95ac73c24826390af274e64f2515c92df7f02fe42f0f2fa936664553bdb7a`; Split manifest SHA-256 `dd0b7fefd353532e04fb36206c7a1cf624cc661054b198653173f23e320926ff`; Git commit `a905de4256a19be2a0874786db6f15fe03ee1498` (`dirty: true`, untracked `scripts/s40_{common,controls,run,score}.py`); frozen historical reference checkpoint `m3_train32.pt` SHA-256 `a6aa813b4b09bae8a928f4af89a12b8576708f07f1afb930e940c92bfa3a0623`.
- **Resources & Retry Disclosure:** CPU-only execution (`CUDA_VISIBLE_DEVICES = ""`, `0.0` GPU-hours, `0.3549` CPU core-hours, `319.402s` total wall time, `0.0262 GiB` extra disk). One engineering export retry occurred (`s40_export_r1` failed because `pip` is absent in the `uv`-provisioned `sam2` env; `s40_export_r2` succeeded cleanly via `--export-only` reusing locked `LOCK`/`FIT`/`SCORE` summaries).
- **Experimental Regime & Overlap Disclosure:** Strictly `fixed_S0_output_only` (`xyxy_only` coordinate changes over identical frozen `S0` `(frame, original_tid, score)` rows; `prediction_key_score_order_parity = true`). All fits (`SCALE`, `MIX`, `LIN22`, `NO_CONTEXT`, and historical `M3`) used `motion_train32` (`32` sequences, `34,231` frames, `259,811` matched pairs, `16,385` non-clean proxy pairs) exclusively for fitting. `motion_dev8` (`8` sequences, `7,565` frames, `81,099` GT object-frames) overlaps `YOLOX-X` `train40` fine-tuning and was repeatedly inspected across `S35–S39`; `SAM 2.1-L` pretrain overlap is unknown.

---

## 1. Supported Claims (Strictly Grounded in S40 Empirical Evidence)

### 1.1 Verification Integrity & Anchor Parity (`PASS`)
- **M3 Anchor Parity:** On `motion_dev8` (`COMBINED_SEQ`, `7,565` frames), frozen `M3` (`A2_S0_M3_ONLINE`, `12,292` nominal params, `seed=73`) reproduced the `S36-rev2` anchor (`dev8_internal_metrics.csv`) with `HOTA = 61.92665100097656` (`61.926651`), `DetA = 79.83888387680054`, `AssA = 48.25338423252106`, `IDF1 = 61.14075967127681`, `MOTA = 87.95299572127892`, `IDSW = 814`, `FP = 3203`, `FN = 5753`, `Frag = 1538` (exact count match and `< 1e-5` ratio parity; `max_abs_diff = 0.000e+00` between `score_summary.json` and exported CSVs).
- **Row & Score Invariance:** All `7` arms (`A0`, `A1`, `SCALE`, `MIX`, `LIN22`, `NO_CONTEXT`, `M3`) share identical `(frame, tid, score)` row ordering across all `8` `motion_dev8` sequences with zero duplicate keys and zero non-finite values.

### 1.2 Strongest Simple Control `C = MIX` Outperforms `M3` Across Every Metric and Sequence
Aggregate TrackEval + CLEAR metrics on `motion_dev8` (`COMBINED_SEQ`, `7,565` frames; `aggregate_metrics.csv`):

| Arm | Seed | Params / Scalars | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | Frag |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A0` | `NA` | 0 | `56.82700276374817` | `71.09853625297546` | `45.848047733306885` | `59.4307476448186` | `78.7839554125205` | 630 | 7013 | 9563 | 2085 |
| `SCALE` | `NA` | 2 scalars | `57.23468065261841` | `71.74656391143799` | `46.06792628765106` | `59.56604529965925` | `79.43624458994563` | 637 | 6745 | 9295 | 2022 |
| `A1` | `NA` | 0 | `57.51451849937439` | `72.50019311904907` | `46.00876867771149` | `59.905542192824214` | `81.35488723658739` | 681 | 5945 | 8495 | 1987 |
| `LIN22` | `73` | 92 active | `60.792070627212524` | `77.79688239097595` | `47.80125916004181` | `60.89396672679895` | `87.08122171666727` | 943 | 3492 | 6042 | 1689 |
| `M3` | `73` | 12292 (frozen) | `61.92665100097656` | `79.83888387680054` | `48.25338423252106` | `61.14075967127681` | `87.95299572127892` | 814 | 3203 | 5753 | 1538 |
| `NO_CONTEXT` | `73` | 11812 active / 12292 | `61.987483501434326` | `79.9634337425232` | `48.26456010341644` | `61.14075967127681` | `87.98012305947053` | 816 | 3191 | 5741 | 1534 |
| `MIX` | `NA` | 1 scalar | `63.12265396118164` | `82.40647912025452` | `48.508042097091675` | `61.42262978552816` | `89.70517515629047` | 925 | 2437 | 4987 | 1300 |

- **`MIX` (`1` Fitted Scalar) Decisively Beats `M3` (`12,292` Params):** Fitted on `258,786` `has_det` pairs in `motion_train32` (`99.605%` of all `259,811` paired examples), the single least-squares convex blend scalar `alpha = 0.9076528040395438` (`0.907653`, `numerator = 111.0854109048151`, `denominator = 122.38755877845053`; rule `modal + alpha*(det - modal)` when `has_det`, else `modal`, with S36 boundary clipping) achieves **`HOTA = 63.12265396118164` (`63.122654`)**.
- **Aggregate `M3 - MIX` (`M3 - C`) Deficits:** `M3` trails `MIX` across all primary and secondary aggregate tracking metrics:
  - `HOTA`: `61.92665100097656 - 63.12265396118164 = -1.1960029602050781` (`-1.196003`)
  - `DetA`: `79.83888387680054 - 82.40647912025452 = -2.5675952434539795` (`-2.567595`)
  - `AssA`: `48.25338423252106 - 48.508042097091675 = -0.2546578645706177` (`-0.254658`)
  - `IDF1`: `61.14075967127681 - 61.42262978552816 = -0.28187011425134756` (`-0.281870`)
  - `MOTA`: `87.95299572127892 - 89.70517515629047 = -1.7521794350115414` (`-1.752179`)
  - `FP`: `+766` (`3203` vs `2437`), `FN`: `+766` (`5753` vs `4987`), `Frag`: `+238` (`1538` vs `1300`)
- **Per-Sequence `M3` vs `MIX` (`per_sequence_metrics.csv`, `diagnostics.json`):** `MIX` wins **`8/8`** sequences on `HOTA` (`M3` strict wins vs `MIX` = **`0/8`**):

| Sequence | Frames | `MIX` HOTA | `M3` HOTA | `M3 - MIX` HOTA | `MIX` IDSW | `M3` IDSW | `M3 - MIX` IDSW (`new - rem`) | `MIX`-only matched | `M3`-only matched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dancetrack0012` | 1203 | `53.51767539978027` | `53.043925762176514` | `-0.47374963760375977` | 144 | 134 | `-10` (`26 - 36`) | 116 | 41 |
| `dancetrack0020` | 583 | `60.218554735183716` | `58.27600359916687` | `-1.9425511360168457` | 333 | 285 | `-48` (`51 - 99`) | 463 | 137 |
| `dancetrack0024` | 763 | `93.94668936729431` | `93.13944578170776` | `-0.8072435855865479` | 3 | 3 | `0` (`0 - 0`) | 4 | 1 |
| `dancetrack0033` | 803 | `71.73619270324707` | `70.70099711418152` | `-1.0351955890655518` | 53 | 46 | `-7` (`8 - 15`) | 43 | 15 |
| `dancetrack0037` | 1203 | `67.1288788318634` | `66.81221723556519` | `-0.3166615962982178` | 37 | 31 | `-6` (`3 - 9`) | 15 | 8 |
| `dancetrack0044` | 1203 | `38.192978501319885` | `36.689603328704834` | `-1.5033751726150513` | 262 | 238 | `-24` (`14 - 38`) | 253 | 19 |
| `dancetrack0053` | 1204 | `82.67912864685059` | `82.07914233207703` | `-0.5999863147735596` | 11 | 13 | `+2` (`7 - 5`) | 21 | 8 |
| `dancetrack0086` | 603 | `69.95046734809875` | `68.39763522148132` | `-1.5528321266174316` | 82 | 64 | `-18` (`11 - 29`) | 127 | 47 |

- **CLEAR Reconciliation Explaining Raw `IDSW` (`925` vs `814`):** Over all `81,099` GT object-frames on `motion_dev8`, `M3` vs `MIX` yields `both_matched = 75,070`, `baseline_only_matched = 1,042`, `m3_only_matched = 276`, `both_unmatched = 4,711`, and `same_correct_continuation_count = 73,986`. Exact per-GT-frame CLEAR replay yields `new_idsw = 120`, `removed_idsw = 231`, `shared_idsw = 694`, exactly reconciling `120 - 231 = -111` (`814 - 925`). `MIX`'s higher raw `IDSW` is driven by matching **`1,042` `baseline_only_matched` GT frames** where `M3` fails to meet the IoU `0.5` CLEAR match threshold (`-766` FN and `-766` FP in `MIX` vs `M3`), thereby exposing upstream `S0` trajectory ID switches rather than degrading association (witnessed by `MIX` beating `M3` in both `AssA` and `IDF1`). Consistent with this mechanism, `cases.jsonl` (`s40_M3_vs_MIX_removed_idsw_dancetrack0012_f112_gt11` and `s40_M3_vs_MIX_new_idsw_dancetrack0012_f113_gt11`) shows `MIX` matching `gt_id=11` with `tracker_id=7` at frame 112 (`IoU = 0.7050946950912476`, switching from `prev_tracker_id=13` at frame 99) while `M3` drops `gt_id=11` at frame 112 and incurs the same `13 -> 7` switch one frame later at frame 113 (`IoU = 0.5905871987342834` vs `MIX` `0.7828034162521362`). Similarly, vs `A0`, `M3` has `+184` `IDSW` (`new_idsw = 390`, `removed_idsw = 206`, `shared_idsw = 424` across `m3_only_matched = 4,232` vs `baseline_only_matched = 422`; e.g., `s40_M3_vs_A0_new_idsw_dancetrack0012_f73_gt7`).

### 1.3 Joint Context Ablation (`NO_CONTEXT`) Refutes Positive Net Value from `roll_wh` + `nbr_box` Under Fixed `S0`
- **Active Capacity & Training Dynamics:** Setting `roll_wh = (0, 0)` and `nbr_box = None` before 22-dim feature construction fixes `7` input columns (`mw_over_rw=1.0`, `mh_over_rh=1.0`, `has_nbr=0.0`, `nbr_dx_rw=0.0`, `nbr_dy_rh=0.0`, `nbr_w_rw=0.0`, `nbr_h_rh=0.0`), leaving `15` active input columns and **`11,812` active gradient-updated parameters** (out of `12,292` nominal), trained for `8,128` optimizer steps (`4,156,976` sample exposures, `seed=73`, `step0_giou_loss = 0.11995355039834976 -> final_giou_loss = 0.06473110616207123`, `occ_step0_giou_loss = 0.22278280556201935 -> occ_final_giou_loss = 0.13718517124652863`).
- **`NO_CONTEXT` Slightly Exceeds `M3`:** On `motion_dev8`, `NO_CONTEXT` achieves **`HOTA = 61.987483501434326` (`61.987484`)**, `DetA = 79.9634337425232`, `AssA = 48.26456010341644`, `IDF1 = 61.14075967127681`, `MOTA = 87.98012305947053` (`IDSW = 816`, `FP = 3191`, `FN = 5741`, `Frag = 1534`). Thus `M3 - NO_CONTEXT`:
  - `HOTA = -0.06083250045776367` (`-0.060833`)
  - `DetA = -0.12454986572265625` (`-0.124550`)
  - `AssA = -0.011175870895385742` (`-0.011176`)
  - `IDF1 = 0.0` (exact tie)
  - `NO_CONTEXT` also exceeds `M3` in `HOTA` on all `8/8` `motion_dev8` sequences (`per_sequence_metrics.csv`).
- **Mechanism Conclusion:** Under fixed `S0`, the explicit temporal scale (`roll_wh`) and nearest overlapping neighbor (`nbr_box`) context channels in `M3` provide **no positive net HOTA/DetA/AssA/IDF1 benefit** over the `15` remaining per-frame modal/detection/quality features (`NO_CONTEXT`).

### 1.4 `LIN22` (`92` Params) Captures Most of `M3 - A0` While Naive `SCALE` Lags Strongly
- **`LIN22` (`92` nominal / `92` active gradient params):** Using the exact `22` inputs, bounded S36 decoder, and `16`-epoch CPU training budget (`step0_giou_loss = 0.11995355039834976 -> final_giou_loss = 0.07619526982307434`, `occ_final_giou_loss = 0.22838805615901947`), `LIN22` reaches `HOTA = 60.792070627212524` (`60.792071`), capturing **`+3.965068` HOTA** (`77.75%`) of the `+5.099648` HOTA gain of `M3` (`61.926651`) over `A0` (`56.827003`), while `MIX` (`1` scalar) captures **`+6.295651` HOTA** (`123.45%` of `M3 - A0`).
- **`SCALE` (`2` fitted scalars):** Componentwise median GT/modal scaling on `motion_train32` yields `raw_median_w_ratio = 1.027956989247312` and `raw_median_h_ratio = 1.0023854362837414` (both within `[1, 2]`), giving `HOTA = 57.23468065261841` (`57.234681`, only `+0.407678` over `A0` and `-5.887973` below `MIX`), confirming that simple fixed center-preserving modal box inflation is far weaker than detection-blended correction (`MIX`).

### 1.5 Frozen S40 Stage-1 Gate Outcome (`0/5` Pass -> `STOP_MECHANISM_ROUTE_NO_RETUNING`)
All five mandatory conjunction checks in `s40_m3_output_controls_v1_20261215.yaml` fail (`gate.passed = false`):

| Frozen Gate Requirement (`motion_dev8`, unrounded) | Observed Value | Verdict |
| --- | ---: | --- |
| `M3 - C` (`MIX`) `HOTA >= +0.50` | `-1.1960029602050781` | `FAIL` |
| `M3 - C` (`MIX`) `AssA >= 0.0` | `-0.2546578645706177` | `FAIL` |
| `M3 - C` (`MIX`) `IDF1 >= 0.0` | `-0.28187011425134756` | `FAIL` |
| Strict `M3 > C` (`MIX`) sequence `HOTA` wins `>= 6 / 8` | `0 / 8` | `FAIL` |
| `M3 - NO_CONTEXT` `HOTA >= +0.20` | `-0.06083250045776367` | `FAIL` |

---

## 2. Strictly Prohibited / Overclaimed Conclusions

1. **No Generalization Claim to `val25`, `test35`, `SportsMOT`, or `MOT17`:** S40 evaluated only `motion_dev8` (`8` sequences, `7,565` frames). Per `prohibit: [train40_head, val25, test35, SportsMOT, MOT17, SAM_forward, detector_forward, track_linking, upload]`, `MIX`, `NO_CONTEXT`, `LIN22`, and `SCALE` have zero evaluation on held-out `DanceTrack val25` or blind `test35`, and `motion_dev8` itself overlaps `YOLOX-X` `train40` fine-tuning and was repeatedly inspected across `S35–S39` (no fresh-holdout claim).
2. **No Closed-Loop Tracking or Re-Association Claim:** S40 froze upstream `S0` trajectory IDs and confidence scores (`xyxy_only`). Results cannot be extrapolated to closed-loop tracking where refined boxes feed back into detector association, SAM memory writes, or track linking (`A3`/`A4`/`A5`).
3. **No Multi-Seed or Statistical Significance Claim:** Learned controls (`LIN22`, `NO_CONTEXT`, and frozen historical `M3`) are evaluated at a single seed (`73`). Results are strictly descriptive; no confidence intervals, p-values, or variance claims are permitted, and historical `M3` cannot be claimed to have exact paired initialization with S40-trained `NO_CONTEXT`.
4. **No Broad Claim That Occlusion-Aware / Amodal Box Modeling Is Useless in General:** S40 refutes only the necessity of this specific fixed-`S0` `12K M3` MLP refiner (and its explicit context features) relative to a single-scalar detection convex blend (`MIX`) on `S0` rollouts. Additionally, `clean` vs `non_clean_proxy` (`nu < 0.85 or miou >= 0.08`) is a heuristic loss-weighting proxy, not occlusion ground truth.
5. **No Disentanglement of `roll_wh` vs `nbr_box`:** `NO_CONTEXT` jointly zeroes both `roll_wh = (0, 0)` and `nbr_box = None` (fixing `7` feature columns simultaneously); S40 provides no evidence separating the individual effect of temporal rolling scale (`roll_wh`) from nearest-neighbor box context (`nbr_box`).
6. **No Alternative Adjudication or Threshold Retuning:** Per-GT-frame CLEAR reconciliation is an explanatory diagnostic tool and does not replace HOTA internal matching or manual identity adjudication. Post-hoc gate changes, parameter scans, or silent Round 2 retuning are strictly prohibited.

---

## 3. Authoritative Next Scientific Action

Aligned with `AGENTS.md`, `manifests/protocols/s40_m3_output_controls_v1_20261215.yaml`, and `docs/a2a/S40_M3_OUTPUT_CONTROLS_TASK.md`:

1. **Enforce `STOP_MECHANISM_ROUTE_NO_RETUNING`:** Terminate the S40 `M3` explicit-context output-refiner claim cleanly. Retain the simplified empirical finding that on fixed `S0` `YOLOX-X + SAM 2.1` rollouts (`motion_dev8`), a `1`-scalar modal-detection convex blend (`MIX`, `alpha = 0.907653`, `HOTA = 63.122654`) outperforms `12K M3` (`61.926651`), and withdraw any necessity claim for `M3`'s explicit `roll_wh` + `nbr_box` context channels (`NO_CONTEXT = 61.987484`).
2. **Hard Execution Stop (No Automatic Escalation):** Do **NOT** execute S40 Round 2, 3-seed runs, `val25` runs, `test35` runs, parameter sweeps, or any GPU workloads without an explicit new research/user instruction.
3. **Governance & Handoff Hygiene:** Record this S40 stop verdict and `CLAIMS_FROM_RESULTS.md` boundary in `reports/README.md`, `docs/progress_log.md`, and `docs/a2a/LATEST.md`, and leave the working tree uncommitted for user review (do not run `git commit` or `git push` unless explicitly asked).
