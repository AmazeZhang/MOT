# S31 Result-to-Claim Review (`CLAIMS_FROM_RESULTS.md`)

- **Run / Protocol ID**: `s31_hybrid_motion_occ_mechanism_and_mot17_20261210` (`version: 2`, frozen task `docs/a2a/S31_HYBRID_MOTION_OCC_MECHANISM_AND_MOT17_TASK.md`)
- **Review Basis**: Independent read-only audit of raw TrackEval bundles (`/media/imc/data/mot-data/runs/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/official/{occ,hybrid}/{dance,sports}/bundle.json`), `reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/` (`README.md`, `decision.json`, `track2_decision.json`, `seed_summary.csv`, `aggregate_metrics.csv`, `per_sequence_metrics.csv`, `coverage.json`, `efficiency_frontier.csv`, `quality_same_inputs.json`, `paired_video_diagnostics.json`, `occ_only_target_audit.json`, `mot17_failure_summary.json`, `poststop_cpu_forensics.json`, `training_recipe.json`, `checkpoint_selection.json`, `cases.jsonl`, `case_coverage.json`, `test35_submissions.json`, `diagnostics.json`, `hybrid_cpu_acceptance.json`, `hybrid_prefix_gate.json`, `mot17_availability.json`, `mot17_runtime_lock.json`, `evidence/poststop_cpu/candidate_acceptance_v2.json`).
- **Execution & Archival Status**: `STOPPED_PARTIAL / NO_PROMOTION` (original execution stopped at `2026-12-11T02:38:01+08:00`; `3.853813 h` elapsed / `14.168567 GPUh` / `14.537 GiB` additional data-disk usage; original 8h window expired; user decision: **archive S31 as `STOPPED_PARTIAL / NO_PROMOTION` without rerunning MOT17**).

---

## 1. `claim_supported` (Overall Verdict)

**`PARTIALLY_SUPPORTED_PRIMARY_GATES_FAILED / NO_PROMOTION`** (`claim_level` in protocol v2—`LIGHTWEIGHT_REALTIME_SOTA_HYBRID_MOTION_PLUS_OCCLUSION_MECHANISM_AND_MOT17_GENERALIZATION`—is **NOT supported**).

Across the three experimental tracks and post-stop CPU forensics:
1. **Track 1 (`Hybrid-OC + B2_PAFPN_RT`)**: **Primary SOTA/promotion gates FAILED** on DanceTrack `val25` (`60.270590 < 60.40` required; `+0.663263 < +0.80` over S27 `B2_PAFPN_RT_Y2`; only `2/3` seeds beat `Y2`, with seed 73 at `-0.808120`) and **regressed on SportsMOT `val45`** (`58.754385` vs `Y2` `59.575115`, `-0.820730` HOTA, `0/3` seeds beat `Y2`). Only the relative `B2_HYBRID` vs `B1_HYBRID` DanceTrack gate (`+1.573326 >= +1.50`, `3/3` beat `B0/B1`) and GPU 1 speed gate (`19.08–19.17 FPS >= 17.0 FPS`) passed. `test35` packaging was **not triggered** (`test35_submissions.json`: `NOT_TRIGGERED`).
2. **Track 2 (`B2_PAFPN_RT_SAM2_OCC_ONLY`)**: **Mechanism gate FAILED** (`mechanism_numerical_gate_pass = false`). While `OCC_ONLY` restored GT-free predicted `det_quality` scale (`0.783404` vs `0.339440` on DanceTrack; `0.954005` vs `0.386824` on SportsMOT), it **failed to beat silhouette `B2_PAFPN_RT_SAM2_DISTILL` on DanceTrack `val25`** (`58.582030` vs `59.120544` HOTA, `-0.538514`; `42.995725` vs `43.737015` AssA, `-0.741290`), and **failed against `B2_PAFPN_RT_Y2` on both benchmarks** (`-1.025297` DanceTrack, `-0.462729` SportsMOT) as well as on the Volleyball bonus gate (`-0.338153`, `0/3` wins). Conditional `B2_HYBRID_SAM2_OCC_ONLY` was **not triggered**.
3. **Track 3 (`MOT17` half-split)**: **INCOMPLETE / FAILED_ENGINEERING_UNSCORED** (`0/26` official scored groups). Acquisition, `2657 / 2659` half-split locking, 14 feature scopes, and 6 unscored plain transfer rollouts completed, but calibration crashed on `s31_d_transfer_B1_s13_v1` with `RuntimeError: Nonfinite Hybrid-OC Kalman prediction`, halting the transfer wave and leaving all 12 in-domain fits and 2 shared controls unlaunched.
4. **Post-stop CPU Forensics**: **Engineering fault-localization only** (`19.946447 s`, `853` steps, `0` GPU workloads, `0` tracking scores). Located the exact root cause at `MOT17-02-FRCNN` source train frame 298 (`area = -896.1766892918922`, `aspect = 0.3359019135537576` -> NaN at frame 299 `sqrt`). A detached repair candidate passed pure-state checks (`candidate_acceptance_v2.json`), **was never installed or GPU-tested**, and produces **zero MOT17 performance evidence**.

---

## 2. `per_claim_verdicts`

### Track 1: `Hybrid-OC + B2_PAFPN_RT` (DanceTrack `val25` & SportsMOT `val45`)

| Claim / Frozen Gate | Required Threshold | Verified Observation (Raw TrackEval / Frontier) | Verdict |
|---|---|---|---|
| **DanceTrack `val25` 3-seed mean HOTA (`B2_HYBRID_PAFPN_RT`)** | `>= 60.40` | **`60.270590 ± 0.722408`** (seeds 13/37/73: `60.641116`, `60.732555`, `59.438097`; AssA `45.305418`, DetA `80.489779`, IDF1 `60.274493`, MOTA `89.672127`) | **NOT_SUPPORTED (FAIL)** (`-0.129410` short) |
| **DanceTrack `val25` gain over S27 `B2_PAFPN_RT_Y2`** | `>= +0.80` HOTA | **`+0.663263`** (`60.270590` vs `59.607327`; per-seed deltas: `+1.168585`, `+1.629323`, **`-0.808120`**; `2/3` seeds win; `17/25` seed-mean video wins, worst `dancetrack0007` `-8.575922`) | **NOT_SUPPORTED (FAIL)** |
| **DanceTrack `val25` gain over `B1_HYBRID_PAFPN_RT` & `B0_HYBRID_MOTION`** | `>= +1.50` over `B1_HYBRID` and `3/3` beat `B0_HYBRID` & `B1_HYBRID` | **`+1.573326`** over `B1_HYBRID` (`58.697263 ± 0.149070`; deltas `+1.785266`, `+2.056623`, `+0.878090`, `3/3` wins); **`+4.479510`** over `B0_HYBRID_MOTION` (`55.791080`; deltas `+4.850036`, `+4.941475`, `+3.647017`, `3/3` wins) | **SUPPORTED (PASS)** |
| **Physical GPU 1 `batch=1` online speed (decode excluded)** | `>= 17.0 FPS` | **`19.081466 / 19.154647 / 19.169391 FPS`** (seeds 13/37/73; mean `19.135 FPS`; peak VRAM `0.755252 GiB`; `B0_HYBRID_MOTION`: `21.537482 FPS`, `0.723286 GiB`) | **SUPPORTED (PASS)** |
| **DanceTrack `test35` packaging trigger** | All 4 DanceTrack gates pass | `test35_submissions.json`: `status = "NOT_TRIGGERED"`, `uploaded = false`, `0` packages generated | **NOT_TRIGGERED (PASSIVE)** |
| **Cross-benchmark `SportsMOT val45` `B2_HYBRID` vs `B2_Y2` & `B1_HYBRID`** | Cross-domain improvement | **Regresses vs `Y2` in `3/3` seeds**: `58.754385 ± 0.575670` vs `59.575115 ± 0.500236` (**`-0.820730`** HOTA; per-seed `-0.686961`, `-0.876236`, `-0.898993`; AssA `+1.177305`, IDSW `-63.667`, **DetA `-3.374418`**, **IDF1 `-1.332179`**, **MOTA `-6.202303`**, **FP `+18,413.333`**). Vs `B1_HYBRID` (`58.368603`): `+0.385781` HOTA, only `2/3` seeds win (`+0.287467`, **`-0.261551`**, `+1.131427`). | **REFUTED (CROSS-DOMAIN REGRESSION)** |

---

### Track 2: `B2_PAFPN_RT_SAM2_OCC_ONLY` (Mechanism Closure & Scale Restoration)

| Claim / Frozen Gate | Required Threshold | Verified Observation | Verdict |
|---|---|---|---|
| **Stage A 5-video target construction sanity audit (`occ_only_target_audit.json`)** | Unoccluded `>= 0.90`, high-occ `<= 0.85`, high strictly lower, finite, `0` SAM2 calls | `PASS`: `17,339` boxes across 5 sequences (`all = 0.935603`, `unoccluded [n=9,910] = 0.998537`, `high_occlusion [n=2,620] = 0.761906`), `sam2_calls = 0` | **SUPPORTED (ENGINEERING ACCEPTANCE ONLY)** |
| **Same-input GT-free `det_quality` scale restoration (`quality_same_inputs.json`)** | Higher predicted `det_quality` mean than `SAM2_DISTILL` on identical proposals/ROIs | **Dance (`233,444` dets, 3-seed mean)**: `OCC = 0.783404` vs `SAM2 = 0.339440` vs `Y2 = 0.661704`. **Sports (`1,033,498` dets, 3-seed mean)**: `OCC = 0.954005` vs `SAM2 = 0.386824` vs `Y2 = 0.934976`. | **SUPPORTED (OPEN-LOOP SCALE RESTORATION)** |
| **Closed-loop superiority over silhouette `B2_PAFPN_RT_SAM2_DISTILL` on BOTH domains** | 3-seed mean HOTA and AssA positive on both DanceTrack & SportsMOT | **DanceTrack `val25` FAILS**: HOTA `58.582030 ± 1.386983` vs `59.120544 ± 0.141227` (**`-0.538514`**, per-seed `-2.106094`, `+0.863105`, `-0.372553`); AssA `42.995725` vs `43.737015` (**`-0.741290`**, per-seed `-3.276375`, `+1.482508`, `-0.430003`). **SportsMOT `val45` PASSES**: HOTA `59.112386 ± 0.394202` vs `58.943510 ± 0.292880` (**`+0.168876`**, per-seed `+0.174290`, `-0.063306`, `+0.395644`); AssA `50.910991` vs `48.800519` (**`+2.110472`**, `3/3` wins: `+0.939810`, `+2.962506`, `+2.429101`); DetA drops `68.704456` vs `71.281280` (`-2.576824`), FP rises `+13,455.333`. | **NOT_SUPPORTED (MIXED / OVERALL FAIL)** |
| **Closed-loop superiority over `B2_PAFPN_RT_Y2` (and Volleyball bonus gate)** | Exceed `Y2` on either domain (triggers `Hybrid-OCC`); Volleyball `>= +0.50` & `3/3` wins | **Dance `val25`**: `-1.025297` HOTA (`1/3` seeds: `-2.388781`, `+0.717926`, `-1.405036`), `-1.349111` AssA. **Sports `val45`**: `-0.462729` HOTA (`0/3` seeds: `-0.500721`, `-0.327188`, `-0.560278`), `-0.796521` AssA. **Volleyball bonus**: `67.050809` vs `67.388962` (**`-0.338153`**, `0/3` wins: `-0.083625`, `-0.479627`, `-0.451207`). Conditional `B2_HYBRID_SAM2_OCC_ONLY` **NOT_RUN**. | **REFUTED (FAIL)** |
| **Causal dissociation: `det_quality` collapse was sole mediator of S30 closed-loop failure** | Closed-loop AssA/HOTA restored when `det_quality` scale restored | **Dissociated**: `OCC_ONLY` restored `det_quality` (`0.783` Dance / `0.954` Sports) and SportsMOT AssA (`+2.110` vs silhouette), yet still lost to `Y2` on both benchmarks and lost to silhouette on DanceTrack. Moreover, target change + 6 independent fits + train-tail recalibration alter multiple mediators simultaneously (`track2_decision.json`). | **NOT_SUPPORTED (DISSOCIATED & CONFOUNDED)** |

---

### Track 3: `MOT17` Half-Split Generalization & Post-Stop CPU Forensics

| Sub-component / Claim | Verified Facts | Verdict |
|---|---|---|
| **Data acquisition, weight lock, split & feature extraction** | `MOT17.zip` acquired (`archive_sha256: 7b486bb2...`); official `bytetrack_ablation.pth.tar` strictly loaded (`sha256: 26cb8d28...`, authorized COCO fallback not used); 7 FRCNN sequences (`5,316` frames) split into `2,657` train-half / `2,659` val-half; `14` feature scopes (`7` train + `7` val) extracted. | **SUPPORTED (ENGINEERING PREP ONLY)** |
| **MOT17 transfer & in-domain evaluation (`0/26` scored)** | `6` plain transfer rollouts (`B1_PAFPN_RT`, `B2_PAFPN_RT`, seeds `13/37/73`) wrote GT-free trajectory files (`val_trackers`) **without TrackEval scoring**. The Hybrid transfer wave crashed on `s31_d_transfer_B1_s13_v1` during train-tail calibration (`402` frames, despite legacy console print saying `640`) with `RuntimeError: Nonfinite Hybrid-OC Kalman prediction`; 5 sibling Hybrid jobs were cancelled; `12` in-domain fits and `2` shared controls (`14` groups) never launched. **`0/26` official MOT17 scores exist.** | **INCOMPLETE / FAILED_ENGINEERING_UNSCORED** |
| **Post-stop CPU forensics & detached repair candidate** | Separate post-stop CPU-only replay (`19.946447 s`, `853` steps, `0` GPU/optimizer/TrackEval) reproduced the exact fault: `MOT17-02-FRCNN` source train frame `298` (`cfg=[0.55, 0.35, 0.30]`) yielded finite Kalman state with `area = -896.1766892918922`, `aspect = 0.3359019135537576`, causing `np.sqrt` NaN at frame `299`. Detached candidate retired the invalid state (`0` retained vs `0` native; bitwise-identical valid predictions in `candidate_acceptance_v2.json`), **but no repair was installed and no GPU gate or MOT17 rollout was run**. | **SUPPORTED AS BOUNDED FAULT LOCALIZATION ONLY (NO MOT17 PERFORMANCE EVIDENCE)** |

---

## 3. `what_results_support`

1. **Exact engineering & accounting completeness on Tracks 1 and 2**: All `20` fresh condition-seed rollouts (`700` video rows) and `22` reused baseline groups (`770` video rows) completed `3/3` seeds (`13, 37, 73`), `25/25` DanceTrack `val25` videos (`25,508` frames), and `45/45` SportsMOT `val45` videos (`26,970` frames) with exact cell-level equality across `14,175` CSV-to-TrackEval cells, `204,390` finite optimizer step records across the `6` `OCC_ONLY` fits (`356,482` declared trainable params, fixed epoch 6), and `55` GPU launches verified on physical GPUs `1,2,3,4,6,7` (excluding `0` and `5`).
2. **Appearance head (`B2_PAFPN_RT`) retains value inside the custom `Hybrid-OC` frontend on DanceTrack `val25`**: `B2_HYBRID_PAFPN_RT` (`60.270590`) beats both `B0_HYBRID_MOTION` (`55.791080`, `+4.479510`, `3/3` seeds) and `B1_HYBRID_PAFPN_RT` (`58.697263`, `+1.573326 >= +1.50`, `3/3` seeds) while preserving real-time speed (`19.08–19.17 FPS >= 17.0 FPS` at `0.755 GiB` VRAM on physical GPU 1, decode excluded).
3. **`Hybrid-OC` provides a modest motion-only gain over `B0_KALMAN_MATCHED` (`+1.521` DanceTrack, `+1.463` SportsMOT) and `B1_PAFPN_RT` on DanceTrack (`+1.634`), but is NOT a reliable cross-benchmark improvement over `B2_PAFPN_RT_Y2`**: Even on DanceTrack, `B2_HYBRID` wins only `2/3` seeds (`+1.169`, `+1.629`, `-0.808`), increases mean `IDSW` (`+32.333`) and `FN` (`+131.667`), and fails `60.40` / `+0.80`; on SportsMOT, it reduces `IDSW` (`-63.667`) and boosts `AssA` (`+1.177`) at the cost of massive false-positive inflation (`FP +18,413.333`, `DetA -3.374`, `MOTA -6.202`, `HOTA -0.821`, `0/3` seed wins vs `Y2`).
4. **Open-loop `det_quality` scale collapse is reversible without `SAM 2.1` re-extraction, and `OCC_ONLY` mitigates SportsMOT AssA loss relative to silhouette distillation**: On identical detector proposals/ROIs, `OCC_ONLY` restores predicted quality (`0.783404` Dance, `0.954005` Sports vs `0.339440` / `0.386824` silhouette) and improves SportsMOT `AssA` by `+2.110472` (`3/3` seeds) over `SAM2_DISTILL`, while failing to match `Y2` (`-0.462729` SportsMOT, `-1.025297` DanceTrack) and trailing silhouette on DanceTrack (`-0.538514` HOTA, `-0.741290` AssA).
5. **Diagnostic localization of the MOT17 Hybrid-OC numerical crash**: Reproducibly pinpointed to a finite Kalman state entering negative-area / positive-aspect geometry at `MOT17-02-FRCNN` train frame 298 (`area = -896.176689`) and producing `NaN` in `np.sqrt` at frame 299 during `402`-frame train-tail calibration.

---

## 4. `what_results_dont_support` (Explicitly Blocked Overclaims)

1. **DO NOT claim ORU novelty or an ORU ablation**: `hybrid_cpu_acceptance.json` and `README.md` confirm `PolicyTracker` **already invoked native OC-SORT `update(None)` / Kalman freeze-unfreeze ORU** prior to S31 (`B0_KALMAN_MATCHED`, `B1_PAFPN_RT`, `B2_PAFPN_RT` already included native ORU). S31 introduces no absent-baseline ORU component and provides zero component-only ORU attribution.
2. **DO NOT claim S31 reproduces official `Hybrid-SORT` or achieves lightweight real-time SOTA**: `Hybrid-OC` is a custom motion/recovery bundle (`HMIoU` + angular-normalized `OCM` `0.20*(0.5 - acos(cos)/pi)*conf` + native `ORU` + `TCM` + `Stage-3 OCR`), not an official Hybrid-SORT reproduction. It failed the prespecified DanceTrack `60.40` / `+0.80` gate, triggered zero `test35` submissions, and degraded SportsMOT HOTA in `3/3` seeds (`-0.821`).
3. **DO NOT claim `det_quality` is the sole causal mediator of visibility-head tracking performance**: Restoring `det_quality` (`0.339 -> 0.783` on DanceTrack, `0.387 -> 0.954` on SportsMOT) did **not** restore `Y2`-level HOTA/AssA on either domain and degraded DanceTrack below silhouette. Moreover, changing the target simultaneously re-trained independent heads and recalibrated `(w_app, high_min, low_min)` on train-tails (`track2_decision.json` `claim_boundary`), confounding single-mediator attribution.
4. **DO NOT claim `OCC_ONLY` uses true depth/occlusion ground truth**: `occ_only_target_audit.json` explicitly records that targets are `28x28 uint8` quantized `SAM 2.1` pseudo-masks using other-GT-exclusive overlap (`clip(1 - max_{k!=g} occ_k, 0, 1)`), which cannot distinguish front vs back depth ordering (`diagnostics.json`).
5. **DO NOT infer any MOT17 tracking performance or cross-benchmark generalization**: The `6` plain transfer trajectory sets (`val_trackers`) have **zero TrackEval scores**, `6` Hybrid transfer groups failed/cancelled, and `14` in-domain/control groups never started. Trajectory existence and post-stop CPU fault reproduction provide **zero** HOTA/AssA/IDF1/MOTA evidence on MOT17.
6. **DO NOT claim zero-label transfer, exposure-free benchmarks, or COCO-only / MOT17-free lineage**:
   - MOT17 transfer calibrated thresholds on **`402` MOT17 train-tail frames** (even though a legacy print statement logged `640 train40 suffix frames`).
   - DanceTrack reused checkpoints (`B1`, `B2_Y2`) derive from `S26` PAFPN features whose upstream detector lineage included historical full-MOT17 pretraining (`mot17_runtime_lock.json`, `README.md`).
   - DanceTrack `val25` and SportsMOT `val45` were previously exposed across `S21–S30`, and `S27` Dance seed 13 retains a historical non-strict calibration discrepancy.
   - `OCC` training-tail calibration frames (`train40[::8]` / `train45[::9]`) overlap teacher GT mask generation scopes (`diagnostics.json`).
7. **DO NOT claim isolated per-identity causal mechanisms from `cases.jsonl` or statistical significance**: `cases.jsonl` contains only 4 post-result lexicographically sampled video excerpts (`0` unchanged cases, `same_state_causal = false`, branch-local IDs, no candidate-score tables), and no confidence intervals or significance tests were run across the 3 seeds.

---

## 5. `missing_evidence`, `suggested_claim_revision`, and `exact_next_action`

### `missing_evidence`
- **Track 3 (MOT17)**: `0/26` official TrackEval scores (`6` unscored plain transfer, `6` failed/cancelled Hybrid transfer, `12` unlaunched in-domain fits, `2` unlaunched shared controls). **Per user decision (`本轮就此归档，不补跑 MOT17`), this evidence will remain permanently uncollected under S31.**
- **Track 2 conditional Hybrid**: `B2_HYBRID_SAM2_OCC_ONLY` (`0/3` seeds on Dance & Sports) — intentionally not run because the trigger gate failed.
- **DanceTrack `test35`**: `0/5` submission ZIPs — intentionally not triggered because Track 1 gates failed.
- **Same-state decision forensics & per-epoch val curves**: No per-epoch validation curves (`validation_frequency`: final epoch 6 only), no same-state association candidate logs, and SportsMOT transient ROI RAM bytes were released at process exit (only digest receipts vs S30 v2 remain).

### `suggested_claim_revision`
> Replace the S31 capstone claim (`LIGHTWEIGHT_REALTIME_SOTA_HYBRID_MOTION_PLUS_OCCLUSION_MECHANISM_AND_MOT17_GENERALIZATION`) with a **bounded negative/diagnostic empirical finding**:
> 1. *Front-end coupling (`Track 1`)*: Upgrading the `356K`-param `B2_PAFPN_RT` tracker with a custom `Hybrid-OC` motion/recovery bundle preserves `19.1 FPS` GPU speed and preserves `B2 > B1 > B0` on DanceTrack `val25` (`60.271` vs `58.70` / `55.79`), but falls short of the `60.40` / `+0.80` promotion gate (`+0.663`, `2/3` seeds) and **fails to generalize to SportsMOT `val45`** (`-0.821` HOTA, `+18,413` FP), refuting the custom bundle as a universal upgrade over the `Y2` baseline.
> 2. *Occlusion-supervision mechanism (`Track 2`)*: Replacing silhouette `SAM 2.1` targets with background-preserving `SAM2_OCC_ONLY` targets restores open-loop `det_quality` (`0.783` Dance / `0.954` Sports) and improves SportsMOT `AssA` (`+2.110` vs silhouette), but fails to beat silhouette on DanceTrack (`-0.539` HOTA) or match `Y2` on either benchmark (`-1.025` Dance, `-0.463` Sports), demonstrating that mean `det_quality` collapse alone does not explain why `Y2` geometric supervision outperforms `SAM 2.1`-derived pixel targets.
> 3. *MOT17 (`Track 3`)*: Halted as an unscored engineering failure (`Nonfinite Hybrid-OC Kalman prediction` at `MOT17-02-FRCNN` frame 298/299 during train-tail calibration; `0/26` official scores) and archived without rerun.

### `exact_next_action`
1. **Archive S31 permanently as `STOPPED_PARTIAL / NO_PROMOTION`** (zero `test35` packaging/uploads, zero MOT17 reruns, detached `v3` MOT17 repair proposal `local/s31_mot17_runtime_repair_v3/proposal.yaml` left unexecuted and archived as post-stop forensic context only).
2. Finalize `EXPERIMENT_AUDIT.md`, `CLAIMS_FROM_RESULTS.md`, `reports/README.md`, `docs/progress_log.md`, and `docs/a2a/LATEST.md` reflecting the user's decision **not** to rerun MOT17, keeping the working tree uncommitted for user Git review.
3. For thesis/research next steps outside S31: pivot cleanly from `Hybrid-OC` / `SAM2_OCC_ONLY` incremental variants rather than further micro-tuning on `val25`/`val45`.
