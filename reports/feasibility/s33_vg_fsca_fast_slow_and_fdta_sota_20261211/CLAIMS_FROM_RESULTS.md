# S33 Claims From Results (`CLAIMS_FROM_RESULTS.md`)

- **Protocol & Task**: [`manifests/protocols/s33_vg_fsca_fast_slow_and_fdta_sota_20261211.yaml`](../../../manifests/protocols/s33_vg_fsca_fast_slow_and_fdta_sota_20261211.yaml) · [`docs/a2a/S33_VG_FSCA_FAST_SLOW_AND_FDTA_SOTA_TASK.md`](../../../docs/a2a/S33_VG_FSCA_FAST_SLOW_AND_FDTA_SOTA_TASK.md)
- **Authoritative Report**: [`reports/feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/README.md`](README.md)
- **Overall Claim Disposition**: **`PARTIALLY_SUPPORTED_PRIMARY_GATES_FAILED / NO_PROMOTION`**
- **Scope & Verification Limits**: All 25 DanceTrack `val25` sequences (`25,508` frames) were evaluated for every scheduled Part A (`A0, A1, A2`) and Part B1 (`B0, B1, B2, B3`) arm under `report_verification.json` (`PASS`, `1,872/1,872` metric cells matched against raw TrackEval CSVs with max diff `2.966e-06`, `175` unique rollout receipts [`200` total main `val25` receipts including `a1_fdta_audit` reuse] with `gt_read: false`, `61/61` GPU guards excluding physical GPUs `0` and `5`, `6.815 h` wall / `8.481 GPUh` / `7.257 GiB` extra disk, `independent_reproduction = false`). Conditional Pareto sweeps (`5% / 10%`), `B3_CTRL_FDTA_MARGIN_SAM2L`, SportsMOT `val45` secondary checks, and `test35` ZIP packaging were **`NOT_TRIGGERED`** (`test35_submissions.json`: `status = "NOT_TRIGGERED", uploaded = false`).

---

## 1. Gate-by-Gate Evaluation Against Frozen Protocol

| Branch / Proposed Claim | Frozen Promotion Gate | Observed Result (`dancetrack_val25`, `25,508` frames) | Verdict |
| --- | --- | --- | --- |
| **Part A · Stage A1 Smoke** (`dancetrack0004`, GPU 1) | VRAM `<= 18.0 GiB`; 6-GPU projected `val25 <= 1.5 h`; `A2 >= A0 - 0.50` HOTA | `A2 = 61.669719` vs `A0 = 61.379665` (`+0.290054` HOTA); peak `4.462994 GiB`; projected `0.054873 h` (`stage_a1_smoke.json`) | **PASS** (Engineering/Non-destructive gate only) |
| **Part A · Standalone Fast-Slow (`A2_B2_VG_FSCA_SAM2L`)** | `A2 - A0 >= +1.00` HOTA (`>= +1.50` for `test35`); beats `A1` at `<= 15%` `val25` SAM2 frames; GPU 1 `>= 5.0 FPS` | `A2 = 60.145807` vs `A0 = 60.246217` (`-0.100410` HOTA, `-0.120735` AssA, `IDSW 2109 -> 2151`); `A2 - A1 = +0.025648` HOTA at `22.754%` vs `24.224%`; `13.060 FPS / 4.463 GiB` (`part_a_decision.json`) | **FAIL** (`pass_gate = false`; `pareto_sweep_executed = false`) |
| **Part B1 · Zero-Leakage Split Audit** (`DanceTrack.pth`) | `val25 HOTA in [63.0, 74.5]` -> Case 1 clean `train-only`; `> 78.0` -> Case 2 leakage pivot | `B0_FDTA_ORIG = 64.638019` HOTA (`55.763865` AssA, `75.275916` DetA); `start_epoch: 11, global_step: 111749` (`part_b1_split_decision.json`, `fdta_ckpt_inspection.json`) | **PASS** (`CASE_1_CLEAN_DANCETRACK_VAL25` / `CLEAN_TRAIN_ONLY`) |
| **Part B1 · Zero-Training Plugins (`B2` / `B3`)** | On clean unseen val: `>= +0.40` HOTA or `>= +0.70` AssA vs `B0`; beats `B1_FDTA_HUNGARIAN_CTRL`; `IDSW <= +5.0%` vs `B0`; SAM2 `<= 15%` | `B2 = 63.094282` (`-1.543737` HOTA, `-2.695191` AssA, `IDSW 3244 [+20.42%]`); `B3 = 63.012350` (`-1.625669` HOTA, `-2.830422` AssA, `IDSW 3217 [+19.41%]`, `48.518%` SAM2 frames, `6.818 FPS`); both trail `B1 = 64.918709` (`part_b1_decision.json`) | **FAIL** (`pass_gate = false`; `winner = null`; `promote_test35 = false`) |

---

## 2. Part A (`B2_PAFPN_RT` + Shared Local `SAM 2.1 Large` Arbitrator): Supported vs. Refuted

### What IS Supported
1. **Bounded Engineering Feasibility of Short-Window `SAM 2.1 Large` Arbitration**:
   - The causal localized window arbitrator (`Sam2LocalWindowArbitrator`, `window_len <= 20`, `merge_gap <= 8`, `delta_arb = 0.15` calibrated on `train40[::8]`) cleared `stage_a1_smoke.json` on `dancetrack0004` (`4.462994 GiB <= 18.0 GiB`, `0.054873 h <= 1.5 h`, `+0.290054` HOTA).
   - On GPU 1 (`batch=1`, `dancetrack0004` profile), `A2_B2_VG_FSCA_SAM2L` achieved **`13.060 FPS / 4.463 GiB`** (`76.570 ms/f`), above the `5.0 FPS` target and `7.95×` faster than full-video online `SAM 2` in S30 v2 (`1.642 FPS / 5.114 GiB` baseline context).
2. **Relative Efficiency & Slight Edge Over Black-Box Margin Trigger (`A2` vs. `A1`)**:
   - At `train`-calibrated thresholds (`A2`: `tau_vis=0.45, tau_m_vis=0.01, tau_iou=0.20` -> `11.600%` of `5,793` train frames; `A1`: `tau_m=0.008` -> `12.066%`), `A2` invoked SAM 2.1 on fewer `val25` frames than `A1` (**`22.754%` [`5,804/25,508`, `803` windows, `61` overrides] vs. `24.224%` [`6,179/25,508`, `876` windows, `76` overrides]**), ran slightly faster (`13.060` vs `12.734 FPS`), and edged out `A1` by **`+0.025648` HOTA** (`60.145807` vs `60.120159`), **`+0.064871` AssA** (`45.238280` vs `45.173410`), and **`+0.008525` IDF1** (`60.577639` vs `60.569114`), with per-sequence HOTA `W/T/L = 7/11/7`.

### What FAILED / Cannot Be Claimed
1. **No Net Closed-Loop Improvement Over Unmodified `B2_PAFPN_RT`**:
   - Both SAM2-augmented arms underperformed `A0_B2_PAFPN_RT_FAST` (`60.246217` HOTA / `45.359015` AssA / `60.893389` IDF1 / `2,109` IDSW @ `19.124 FPS / 0.755 GiB`).
   - `A2` incurred **`-0.100410` HOTA / `-0.120735` AssA / `-0.315750` IDF1 / `+42` IDSW (`2,151`)** with per-sequence HOTA `W/T/L = 3/11/11` (best: `dancetrack0041 +3.990826`; worst: `dancetrack0073 -3.366327`).
   - `A1` incurred **`-0.126058` HOTA / `-0.185606` AssA / `-0.324275` IDF1 / `+24` IDSW (`2,133`)** with `W/T/L = 6/11/8` (worst: `dancetrack0025 -7.175404`).
2. **Train-to-Val Trigger Budget Drift (`> 15%` Gate Failure)**:
   - Margin-based triggering calibrated strictly on `train40[::8]` (`11.600%` for `A2`, `12.066%` for `A1`) nearly doubled on unseen `val25` (**`22.754%` for `A2`, `24.224%` for `A1`**), failing the `<= 15%` budget constraint.
3. **Sparse Override Yield vs. Residual Mis-Permutation**:
   - Across `5,804` invoked frames (`3,863` skipped below `delta_arb = 0.15`), `A2` executed only **`61` overrides** across all `25` sequences—insufficient to offset occasional collision-window mis-assignments (e.g., `dancetrack0073`, `dancetrack0025`, `dancetrack0034`, `dancetrack0043`).
   - **Disallowed claims**: Cannot claim a positive `HOTA-FPS` Pareto frontier (`pareto_sweep_executed = false`) or that localized `SAM 2.1 Large` improves `B2_PAFPN_RT` on DanceTrack.

---

## 3. Part B1 (`FDTA` Zero-Leakage Audit & Cross-Paradigm Plugins): Supported vs. Refuted

### What IS Supported
1. **Verified Zero-Leakage Official SOTA Anchor (`B0_FDTA_ORIG`)**:
   - Official HuggingFace `DanceTrack.pth` (`789,476,548 B`, SHA-256 `8fed9a07ab281e1cc733aa3d89a5f22c06ad3985ae5be35ba184ca1ca8bc56c9`, `start_epoch: 11, global_step: 111749`) operates in pure RGB mode without depth maps and scores **`64.638019` HOTA / `55.763865` AssA / `75.275916` DetA / `69.837780` IDF1 / `84.984544` MOTA / `2,694` IDSW** (`10.433 FPS / 0.717 GiB`) on DanceTrack `val25`—cleanly inside `[63.0, 74.5]`, establishing `CASE_1_CLEAN_DANCETRACK_VAL25` (`CLEAN_TRAIN_ONLY`).
2. **Quantified `FDTA_ORIG` Failure Modes on `val25` (`25,508` frames)**:
   - Causal baseline instrumentation directly verified the hypothesized structural bottlenecks in `models/runtime_tracker.py`: **`3,688`** `object_max_runnerup_competing_drops`, **`1,433`** `object_max_runnerup_forced_newborn`, **`1,475`** `late_newborn_births`, **`1,377`** `post_gap_miss_tolerance_deletions`, and **`12,201`** `high_overlap_low_margin_frames`.
3. **Simple Built-In Hungarian Assignment Control (`B1_FDTA_HUNGARIAN_CTRL`) Improves `B0_FDTA_ORIG` at Zero Cost**:
   - Switching `assignment_protocol` from `object-max` to upstream `hungarian` (`0` extra parameters, `0` SAM2 frames, `10.510 FPS / 0.717 GiB`) achieved **`64.918709` HOTA / `56.315762` AssA / `69.837135` IDF1 / `2,531` IDSW**, a net gain of **`+0.280690` HOTA / `+0.551897` AssA / `-163` IDSW** (`-130` `high_overlap_idsw`: `1,833 -> 1,703`), winning **`15/2/8`** sequences on HOTA (best: `dancetrack0019 +3.455800`; worst: `dancetrack0034 -4.132321`). (Note: `B1` was an unmodified protocol control, not a proposed thesis method, and itself fell short of the `+0.40` HOTA plugin threshold.)

### What FAILED / Cannot Be Claimed
1. **Training-Free Hard Feature-Masking & Dormant Cosine Re-Entry (`B2_FDTA_VG_HYGIENE`) Severely Degraded `FDTA`**:
   - On `val25`, `B2` gated **`31,526`** high-overlap writes (`trajectory_masks[-1, col] = True`, `trajectory_features[-1, col].zero_()`) and performed **`249`** dormant cosine re-entry rescues (`tau_ov=0.55, tau_det_clean=0.65, tau_re=0.84`, `10.406 FPS`).
   - Result: **`63.094282` HOTA / `53.068674` AssA / `66.247466` IDF1 / `3,244` IDSW** — a loss of **`-1.543737` HOTA / `-2.695191` AssA / `-3.590313` IDF1 / `+550` IDSW (`+20.42%`)** vs `B0` (and **`-1.824427` HOTA** vs `B1`), losing **`17/25`** sequences (`W/T/L = 8/0/17`, worst `dancetrack0019 -10.744533`). High-overlap IDSW jumped from `1,833` (`B0`) / `1,703` (`B1`) to **`2,369`**, and after-gap IDSW rose from `1,145` (`B0`) to **`1,323`**.
   - **Mechanism attribution**: `FDTA`'s `trajectory_modeling` and `IDDecoder` were trained end-to-end without high-IoU hard masking of historical token slots, and raw DETR `output_embeds` are not trained with a re-ID cosine metric loss for dormant archival matching; post-hoc zeroing disrupts learned temporal attention while cosine re-entry introduces false merges.
2. **Localized `SAM 2.1 Large` Arbitration on Top of `B2` (`B3_FDTA_VG_FSCA_SAM2L`) Also Failed**:
   - `B3` scored **`63.012350` HOTA / `52.933443` AssA / `66.151206` IDF1 / `3,217` IDSW @ `6.818 FPS / 4.430 GiB`** (`-1.625669` HOTA vs `B0`; `-0.081933` vs `B2`, `W/T/L = 5/5/15` vs `B2`).
   - Strictly `train`-calibrated trigger thresholds (`tau_iov_sam=0.40, tau_m_fdta=0.08, delta_arb=0.20`, yielding **`11.500%`** [`230/2,000`] on `train40[::8]`) exploded **`4.22×`** on unseen `val25` to **`48.518%`** (`12,376/25,508` frames, `2,567` windows, `288` overrides, `4,835` skips), violating the `<= 15%` budget gate by `> 3×`.
   - **Disallowed claims**: Cannot claim `VG-HYGIENE` or `VG-FSCA` improves `FDTA`, cannot run or extrapolate `B3_CTRL_FDTA_MARGIN_SAM2L` or `test35` packaging, and cannot isolate SAM2's effect on clean `B1` (because `B3` inherited `B2`'s `-1.54` HOTA regression).

---

## 4. Cross-Paradigm Synthesis & Anti-Rabbit-Hole Closure Recommendation

### Scientifically Supported Chapter 5 Conclusions
1. **Cross-Paradigm Negative Evidence on Uncalibrated Margin Trigger Drift (`train -> val`)**:
   - Across two distinct tracking paradigms (`B2_PAFPN_RT` TBD and `FDTA` E2E DETR+IDDecoder), score-margin conflict triggers calibrated strictly on seen `train` sequences (`11.600%` in Part A; `11.500%` in Part B1) systematically **over-triggered by `1.96×–4.22×` on unseen `val25`** (`22.754%` and `48.518%`), because learned association heads produce sharper, higher-margin posteriors on training sequences than on unseen crowded sequences. Any budget-constrained fast-slow router calibrated via in-distribution margins is structurally fragile under distribution shift.
2. **Incompatibility of Post-Hoc Hard Feature-Masking with End-to-End Temporal ID Decoders**:
   - While visibility/overlap-gated memory protection helps explicit heuristic/TBD trackers, applying post-hoc hard token zeroing (`trajectory_masks = True`, `features = 0`) + raw-embedding cosine dormant re-entry at inference time directly degrades a pre-trained end-to-end transformer ID decoder (`FDTA`: `-1.5437` HOTA, `+550` IDSW), whereas a simple protocol-level assignment fix (`object-max -> hungarian` in `B1`) captures `+0.2807` HOTA / `-163` IDSW cleanly with zero architectural changes.
3. **Ceiling of Conservative Post-Hoc Box-to-Mask Permutation Arbitration**:
   - Even when localized to short `<= 20`-frame windows (`4.43–4.46 GiB` VRAM, `6.8–13.1 FPS`), invoking `SAM 2.1 Large` purely as a post-hoc box-level permutation override over already-strong trackers (`B2_PAFPN_RT 60.25` / `FDTA 64.92`) yields too few safe overrides (`61` and `288` across `25,508` frames) to outweigh collision-window error propagation.

### Strictly Prohibited Claims
- Do **not** claim `VG-FSCA` or `VG-HYGIENE` improves either `B2_PAFPN_RT` or `FDTA`.
- Do **not** cite `dancetrack0004` smoke `+0.290` HOTA or `A2 > A1` (`+0.026` HOTA) as positive evidence for fast-slow tracking over `A0`.
- Do **not** cite `B1_FDTA_HUNGARIAN_CTRL` (`+0.281` HOTA) as a novel thesis method—it is an upstream assignment toggle (`hungarian`) serving as the baseline control.

### Anti-Rabbit-Hole Closure Recommendation
- **Decision**: **`CLOSE_S33_POST_HOC_VG_FSCA_ROUTE` (`NO_PROMOTION`, `NO_FURTHER_TUNING`)**.
- **Action**:
  1. **Stop** all post-hoc `val25` threshold retuning, `5%/10%` Pareto sweeps, `B3` on `B1`, `SportsMOT val45` extensions, and `test35` packaging under S33.
  2. Archive S33 cleanly as completed Chapter 5 cross-paradigm negative/mechanistic evidence alongside S30 v2 (teacher-student visibility alignment vs. closed-loop dissociation) and S32 Part 1 (completed Chapter 3 `B2_PAFPN_RT` three-benchmark validation).
  3. Any future Chapter 5 work—only if explicitly pursued—must **not** patch S33 thresholds; it would require a fundamentally different mechanism (e.g., training-aware occlusion/masking inside an end-to-end tracker, or decoupling fast-slow trigger calibration onto held-out/OOD validation proxies rather than seen training sequences).
