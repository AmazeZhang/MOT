# S44 Round 1 Claims-From-Results Audit (`s44_exchange_credit_v1_20261215`)

- **Protocol & Decision:** `manifests/protocols/s44_exchange_credit_v1_20261215.yaml` · **Status:** `STOPPED` · **Final Stage:** `C` · **Decision:** **`STOP_CAL`** (Stage D `NOT_RUN`)
- **Scope & Compute:** `motion_train32` (`32` sequences, `34,231` frames, `264,279` F rows; single seed `73`; `4,803.44s` total wall / `1.0776 GPUh` total <= `3.70 GPUh`; Stage C CPU-only `770.70s` wall / `0.0 GPUh`; max RSS `1,171.31 MiB`)
- **Authoritative Sources Audited:**
  - `docs/research/s44_icml_decision_20261215.md`
  - `docs/a2a/S44_EXCHANGE_CREDIT_TASK.md`
  - `manifests/protocols/s44_exchange_credit_v1_20261215.yaml`
  - `reports/feasibility/s44_exchange_credit_v1_20261215/` (`README.md`, `run_manifest.json`, `checks.json`, `findings.json`, `diagnostics.json`, `omissions.json`, `aggregate_metrics.csv`, `per_sequence_metrics.csv`, `cases.json`, `evidence/per_sequence_graph_summary.csv`, `evidence/stage_c_fits_and_weak_diag.json`, `evidence/stage_c_arm_provenance.json`, `evidence/train32_switches_compressed.csv.gz`)

---

## Executive Verdict

1. **Engineering & Export Integrity (Stages A & B, Stage C Parity): `PASS`.**
   - Stage A verified `23/23` repository locks (with `2/23` S42-004 CSV locks checked via `git HEAD` and LF normalization due to `text=auto` CRLF working copy), exact `40/40` `F` replay parity (`264,279` `train32` rows and `78,531` `dev8` rows), `8` rational math fixtures (`53` `Q` values, `max_abs_err = 4.44e-16`), `100` `Random(73)` stress cases (`max_abs_err = 2.22e-16`), and an isolated `96`-frame GPU smoke test on `dancetrack0001` (`9.98 FPS`, `2.79 GiB` VRAM, `0` non-finite events, `gt_read = false`).
   - Stage B completed `32/32` full-video reverse SAM 2.1 (`sam2.1_hiera_large.pt`, `BF16`) runs (`1.0734 GPUh`, `4,009.31s` wall, `gt_read = false`), locking the blind exchange graph and `74`-dimensional features (`blind_bundle_sha256 = 0144724d...`) before any `train32` GT access.
   - Stage C verified `F` parity (`f_parity_max_diff = 0.00e+00`) and full CSV-to-JSON export consistency (`6,237` cells across `32` aggregate and `760` per-sequence rows, `max_abs_diff = 0.000e+00`). `dev8_gt` was `NEVER_ACCESSED`.
2. **Scientific Hypothesis (`PHI` vs. Local/Endpoint/Random-Half Controls): `NOT SUPPORTED / STOPPED AT CALIBRATION` (`STOP_CAL`).**
   - On `motion_train32` 4-fold OOF calibration, **all 5 learned heads** (`EDGE`, `SOLO`, `END`, `HALF`, `PHI`) strictly underperformed `F` (`81.272388` HOTA) at every active threshold (`-0.10`, `0`, `+0.10`) and uniquely selected `OFF` (`= F`, `0` B switches, `dHOTA = +0.000000`, `dAssA = +0.000000`), yielding `PHI != END` on `0/32` videos.
   - Even the non-deployable GT-label diagnostic **`WITNESS`** (selecting `B` wherever raw `PHI > 1e-9`) scored **`80.679363` HOTA** (`-0.593024` below `F`), **`72.144043` AssA** (`-0.947571`), **`82.073631` IDF1** (`-1.167052`), and **`1,152` IDSW** (`+125`).
3. **Mandatory Stop:** Per Gate C, Stage D (`motion_dev8`) was cleanly skipped (`NOT_RUN_STOPPED_AT_STAGE_C_STOP_CAL`) and S44 v1 is closed without retuning.

---

## 1. Permitted Findings from Stage A/B/C on `motion_train32`

### 1.1 Stage B Blind Exchange Graph & Reverse Coverage (`gt_read = false`)

- **Row & Anchor Alignment:** Across `32` sequences (`34,231` frames), `F` (`264,279` rows) and native reverse `R` (`263,399` rows) formed **`257,910` IoU >= 0.50 anchors**, leaving `6,369` unmatched `F` rows and `5,489` unmatched `R` rows (`257,911` packets total: `257,910` anchored + `1` private packet in `dancetrack0075`).
- **Edge Projection Asymmetry (`F` vs. `B`):** `F` contains `257,488` consecutive packet edges vs. `256,800` projected `B` edges (`254,951` common edges), with **`680` overlapping `B` edges dropped** without skipping.
- **Switch & Component Structure:** Symmetric-difference port decomposition yielded **`1,350` switches** (`807` open-port, `543` cycle-port; `913` `replace`, `424` `del_only`, `13` `add_only`), including **`386` true-gap (`dt >= 2`) `B` candidates**. Merging ports yielded **`61` non-empty weak components** (`31` exact with `m <= 8` covering `84` switches; `30` inexact with `m > 8` covering `1,266` switches; `max_weak_m = 251` in `dancetrack0096`).

### 1.2 Stage C Closed-Loop `motion_train32` Evaluation (`TrackEval COMBINED_SEQ`, `34,231` frames)

| Condition | Scope / Type | `n_b_switches` | `n_rows_changed` | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | `dHOTA` vs `F` | `W/T/L` vs `F` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `R` | Offline native reverse (own boxes) | 0 | 0 | **81.659102** | 90.309924 | **73.860854** | **83.911677** | 95.706248 | **764** | **+0.386715** | 16/0/16 |
| `JOIN` | Fixed-row heuristic (`#B > #F` links) | 25 | 12,278 | 81.389856 | 90.328991 | 73.362398 | 83.774408 | 95.819005 | 1,018 | +0.117469 | 6/18/8 |
| `F` | Fixed-row forward baseline (`S43 BASE`) | 0 | 0 | 81.272388 | 90.401530 | 73.091614 | 83.240683 | 95.816392 | 1,027 | 0.000000 | — |
| `SOLO_p010` | Best non-OFF threshold (`SOLO > +0.10`) | 71 | 19,221 | 81.134164 | 90.467030 | 72.792417 | 83.127173 | 95.810791 | 1,044 | -0.138223 | 7/14/11 |
| `PHI_p010` | Best non-OFF `PHI` (`PHI > +0.10`) | 86 | 21,863 | 80.933428 | 90.307266 | 72.560567 | 82.941873 | 95.821245 | 1,020 | -0.338960 | 9/11/12 |
| `END_p010` | Best non-OFF `END` (`END > +0.10`) | 142 | 20,825 | 80.902368 | 90.377134 | 72.449702 | 82.776494 | 95.824606 | 1,001 | -0.370020 | 9/11/12 |
| `WITNESS` | **GT diagnostic only** (`raw PHI > 1e-9`) | 412 | 66,786 | 80.679363 | 90.257758 | 72.144043 | 82.073631 | 95.771961 | 1,152 | -0.593024 | 19/2/11 |
| `HALF_p010` | Best non-OFF `HALF` (`HALF > +0.10`) | 221 | 46,866 | 79.006273 | 90.118670 | 69.292593 | 80.115014 | 95.829086 | 1,007 | -2.266115 | 7/3/22 |
| `SMOOTH` | Fixed-row kinematic margin `> 0` | 469 | 77,036 | 75.494957 | 89.916402 | 63.418120 | 76.416530 | **95.878744** | 930 | -5.777431 | 3/2/27 |
| `EDGE_p010` | Best non-OFF `EDGE` (`EDGE > +0.10`) | 605 | 96,556 | 74.495256 | 90.008104 | 61.690891 | 74.396271 | 95.859703 | 997 | -6.777132 | 2/1/29 |
| `B` | Full projected reverse on `F` packets | 1,350 | 126,912 | 73.843586 | **90.721029** | 60.149002 | 71.370957 | 95.599837 | 1,713 | -7.428801 | 3/1/28 |

Key permitted observations on `motion_train32`:
- **Native offline reverse SAM 2.1 (`R`) improves over `F`:** `R` achieves **`81.659102` HOTA** vs. `F = 81.272388` (`+0.386715` HOTA, `+0.769240` AssA, `+0.670993` IDF1, `-263` IDSW [`764` vs. `1,027`], `16/0/16` W/T/L, median `dHOTA = +0.054070`, range `-10.446960` on `dancetrack0016` to `+25.035220` on `dancetrack0049`). This is strictly an offline, whole-video reverse-inference observation using `R`'s own boxes (`1.0734 GPUh`, `3.93–12.29 FPS`).
- **Conservative link-count preference (`JOIN`) gives a tiny fixed-row gain:** Taking `B` only when `#B-only links > #F-only links` flips `25` switches (`12,278` rows changed across `14` sequences; `6/18/8` W/T/L) and reaches **`81.389856` HOTA** (`+0.117469` HOTA, `+0.270784` AssA, `+0.533724` IDF1, `-9` IDSW).
- **Wholesale projection `B` and kinematic `SMOOTH` suffer catastrophic regression:** `B` drops to **`73.843586` HOTA** (`-7.428801` HOTA, `-12.942612` AssA, `-11.869726` IDF1, `+686` IDSW, losing `28/32` sequences). `SMOOTH` drops to **`75.494957` HOTA** (`-5.777431` HOTA, `-9.673494` AssA, `-6.824153` IDF1, losing `27/32` sequences).
- **GT-supervised `WITNESS` fails to beat `F`:** Flipping the `412` switches (`304` `replace`, `96` `del_only`, `12` `add_only`; `132/386` true-gap candidates) where `PHI > 1e-9` scores **`80.679363` HOTA < `81.272388` (`F`)**, despite winning `19/32` sequences (median `dHOTA = +0.280955`).
- **All 5 learned OOF ridge heads select `OFF` (`STOP_CAL`):** Across `m010 / zero / p010`:
  - `EDGE`: `73.728412 / 73.921019 / 74.495256` -> selects `OFF` (`81.272388`)
  - `SOLO`: `80.332738 / 81.084937 / 81.134164` -> selects `OFF` (`81.272388`)
  - `END`: `80.309296 / 80.729592 / 80.902368` -> selects `OFF` (`81.272388`)
  - `HALF`: `75.854796 / 77.012843 / 79.006273` -> selects `OFF` (`81.272388`)
  - `PHI`: `79.892999 / 80.201316 / 80.933428` -> selects `OFF` (`81.272388`)
  Gate C failed all active criteria (`phi_not_off = false`, `phi_oof_hota_minus_f = 0.0 < +0.20`, `phi_oof_assa_minus_f = 0.0 <= 0`, `phi_diff_from_end_videos_count = 0 < 2`).

---

## 2. Diagnostics: Why `Q`-Marginal Credit (`WITNESS` & All 5 Heads) Regressed

1. **Structural Asymmetry of Projecting `R` onto `F` Packets (`Q_B << Q_F`):**
   - Projecting `R` onto `F`'s indivisible packets requires dropping `680` overlapping `B` edges without skipping (`424` `del_only` switches vs. `13` `add_only`), fragmenting `F` whenever `R` breaks or overlaps. Consequently, **`Q(B) < Q(F)` in `52/61` (`85.2%`) weak components** (`sum Q_F = 151,031.83` vs. `sum Q_B = 116,911.01`). Even on `dancetrack0049`, where native `R` gains `+25.035220` HOTA over `F`, projected `B` gains only `+2.679247`.
2. **Large `m > 8` Monte Carlo Variance Behind the `209` `PHI`-vs-`END` Sign Disagreements:**
   - Across `1,350` switches, `PHI` and `END` disagree in sign on **`209` switches** (`129` `phi_pos_end_nonpos` + `80` `phi_nonpos_end_pos`), but **`208/209` disagreements occur inside the `30` inexact `m > 8` components** (`208/1,266` switches vs. only `1/84` switches in the `31` exact `m <= 8` components).
   - In those `m > 8` components (`m` up to `251`), the 16 complementary permutation pairs exhibit severe 8-vs-8 half-split variance: `phi_half_split_max_abs_diff` reaches **`504.004430`** (`dancetrack0039`, `m=9`), `396.916728` (`dancetrack0052`, `m=20`), `334.797671` (`dancetrack0066`, `m=31`), `279.261661` (`dancetrack0055`, `m=28`), `263.200050` (`dancetrack0029`, `m=17`), and `247.201976` (`dancetrack0023`, `m=97`), with `phi_half_split_sign_stable_rate` dropping as low as **`0.600`** (`dancetrack0052`) and `0.639` (`dancetrack0032`). (`HALF` shows similarly low sign stability down to `0.576` in `dancetrack0032`, `max_abs_diff = 274.214719` in `dancetrack0066`.)
3. **Why Even GT `WITNESS` Regressed Below `F` (`80.679363 < 81.272388`):**
   - **Independent thresholding of marginal Shapley values is non-optimal under strong path coupling:** Even with **zero sampling error** (`dancetrack0057`, `m = 4`, exact enumeration), flipping the `3/4` switches with positive `PHI` (`+2.05, +2.17, +2.99`) drives `WITNESS` to **`80.791891` HOTA** (`-11.417675` below `F = 92.209566`, `AssA 70.010364` vs. `90.495682`, `IDSW 3` vs. `1`), landing far below **both** `F` (`92.209566`) and `B` (`92.200720`).
   - **Proxy-to-TrackEval mismatch & catastrophic tail collapses:** `WITNESS` achieves positive median per-video gain (`19/32` wins, median `+0.280955`), but suffers severe AssA/HOTA collapses on high-baseline sequences—most notably `dancetrack0066` (`-23.584706` HOTA / `-39.795250` AssA / `+10` IDSW, where all `5` `PHI > 0` switches had strongly negative `END` from `-84.72` to `-701.89` and `phi_half_split_max_abs_diff = 334.80`), `dancetrack0039` (`-14.328766` HOTA / `-24.669868` AssA, where both `PHI > 0` switches had negative `END` and `phi_half_split_max_abs_diff = 504.00`), `dancetrack0057` (`-11.417675`), `dancetrack0008` (`-9.968573` HOTA / `-16.591811` AssA / `+9` IDSW), and `dancetrack0051` (`-6.741321` HOTA / `+8` IDSW). Fixed-match `Q` is additive over `(p, g)` overlaps without TrackEval rematching or global HOTA balancing, so local `Q`-positive flips can severely harm TrackEval `AssA`.
4. **Why All 5 Learned OOF Ridge Models Failed to Beat `F`:**
   - Across `4` folds (`890–1,113` fit switches, `23–24` non-empty videos, `587` ridge parameters, `effective_df ≈ 77.31`), held-out weighted MSE degrades sharply relative to training MSE across all heads (`EDGE`: `0.4151 -> 0.5604`; `SOLO`: `0.3616 -> 0.5384`; `END`: `0.4977 -> 0.7846`; `HALF`: `0.5628 -> 0.8464`; `PHI`: `0.4882 -> 0.7157`). Regressing noisy, coupled `Q`-marginals (plus high `m > 8` variance for `PHI`/`HALF`) from `74` static/kinematic edge-summary features produces noisy OOF predictions whose active thresholds (`-0.10`, `0`, `+0.10`) consistently lose HOTA and AssA relative to leaving `F` untouched (`OFF`).

---

## 3. Prohibited Claims

The following claims are **strictly unsupported or prohibited** by S44 v1 evidence:

1. **No `motion_dev8` claims:** Stage D was `NOT_RUN` and `dev8_gt` was never accessed. No inference, metric, or comparison may be claimed on `motion_dev8`.
2. **No external/held-out/multi-seed generalization claims:** No claims on DanceTrack `val25`, DanceTrack `test35`, `SportsMOT`, `MOT17`, or multi-seed replication (`13/37/73`).
3. **No SOTA or online/near-online claims:** `R` and all S44 arms require a complete-video offline reverse pass (`1.0734 GPUh` on `train32`). Claims of online, streaming, bounded-latency (`<= 60` frames), or SOTA tracking are prohibited.
4. **No attribution of `R`'s gain to exchange credit:** `R` (`81.659102` vs. `F = 81.272388`) is an unprojected native reverse SAM 2.1 baseline using its own bounding boxes (`FP = 3,152`, `FN = 7,584`), whereas fixed-row projected `B` collapses to `73.843586`. `R`'s gain cannot be cited as evidence for S44's exchange graph or marginal credit hypothesis.
5. **No "exact Shapley" or "`Q = AssA`" claims:** `1,266/1,350` switches (`30/61` components) used 16-pair Monte Carlo estimates with large variance (not exact Shapley), and `Q` is an unnormalized fixed-match proxy that empirically diverged from TrackEval `AssA`/`HOTA` (including on exact `m=4` `dancetrack0057`).
6. **No blanket impossibility claims beyond S44 v1:** S44 v1 falsifies only this specific setup (projecting reverse SAM 2.1 onto fixed `F` packets, independent per-switch thresholding on `Q`-marginal credit, and 587-coeff random-ReLU ridge on `74` summary features). It does **not** prove impossibility for joint combinatorial solvers, non-projected box/trajectory fusion, alternative global HOTA/AssA-aligned objectives, or richer sequence/appearance models.
