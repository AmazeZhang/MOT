# Claims From Results: S41-B (`s41_hota_prefix_audit_v1_20261215`)

**Verification Basis:** Direct read-only review of `manifests/protocols/s41_hota_prefix_audit_v1_20261215.yaml`, `docs/a2a/S41_HOTA_PREFIX_AUDIT_TASK.md`, `docs/research/s41_icml_evaluation_novelty_20261215.md`, `docs/thesis_paper_pack/06_thesis_and_icml_review_20261215.md`, and `reports/diagnostics/s41_hota_prefix_audit_v1_20261215/{README.md,aggregate_metrics.csv,per_sequence_metrics.csv,threshold_parity.csv,prefix_pairs.csv,certificates.csv,leave_one_out.csv,controls.json,cases.jsonl,checks.json,diagnostics.json,run_manifest.json,artifacts.json,dirty_source_record.json,environment_summary.json}`.

- **Run Status & Decision:** `STATUS = COMPLETED` (`B0 -> B1 -> B2 -> B3 -> B4` on `motion_dev8`, `4/4` aggregate rows, `32/32` per-sequence rows, `684/684` threshold-parity rows, `342/342` prefix-pair rows, `18/18` certificate rows, `16/16` leave-one-out rows) | Frozen Gate Outcome: **`STOP_PREFIX_CLAIM_NO_RETUNING`** (`0/3` primary scientific gates passed at `alpha = 0.50`; `scientific_gate_passed = false`).
- **Provenance & Code State:** Protocol SHA-256 `3ddeaed286b573de8b2b141473da4152795469af9561f1eda3e8f9e1660b72fa`; Split manifest SHA-256 `dd0b7fefd353532e04fb36206c7a1cf624cc661054b198653173f23e320926ff`; S41-A receipt SHA-256 `3c837d042d90ecbaa6db42eec223d5d622c8d0ae3c3ca726f9c8418c2b287b9c`; Git commit `3f4cce5e3745d6b65464514f9dbf7eb7a461e053` (`dirty: true`, untracked `scripts/s41b_{common,matcher,run,stages}.py`); official evaluator `/media/imc/data/mot-data/third_party/MOTIP/TrackEval` (`ffc0e905ac196a603027eca8d18fb0dff48c8bcc`, matching `12c8791b` HOTA algorithm with `np.float32` box inputs in `MotChallenge2DBox`).
- **Resources & Retry Disclosure:** Pure CPU-only execution (`CUDA_VISIBLE_DEVICES = ""`, `cpu_only_enforced = true`, `gpu_probed = false`, `0.0` GPU-hours, `0.23361` CPU core-hours, `210.249s` total wall time `<= 14400s`, max peak RAM `1.0529 GiB <= 16.0 GiB`, extra disk `0.0155 GiB <= 3.0 GiB`). One allowed engineering retry occurred: `s41b_b2_r1` failed on the 19-threshold parity check (`max_tp_fp_fn = 1`, `max_ratio = 0.014198`) and exported `s41b_b4_export_r1`; after fixing the parity mismatch in `scripts/s41b_*`, `s41b_b1_r2 -> s41b_b2_r2 -> s41b_b3_r1 -> s41b_b4_export_r2` completed cleanly with `0.0` parity discrepancy across all 684 rows.
- **Experimental Regime & Overlap Disclosure:** Offline fixed-prefix suffix-geometry audit over frozen S40 `A0`, `M3` (`seed=73`), and `MIX` predictions (`78,549` rows per arm; zero training, fitting, relinking, or inference). Every condition (`R0 = A0[:k]+A0[k:]`, `X0 = A0[:k]+MIX[k:]`, `R3 = M3[:k]+M3[k:]`, `X3 = M3[:k]+MIX[k:]`) preserves identical `1..k` (`k = floor(T/2)`) prefix box coordinates and identical full-video tracker IDs, confidence scores, and row ordering; only suffix `k+1..T` coordinates (`xyxy`) change. `motion_dev8` (`8` sequences, `7,565` full frames, `3,779` prefix frames, `40,734` prefix GT object-frames) was repeatedly inspected in `S35–S40` and overlaps `YOLOX-X` `train40` fine-tuning (`SAM 2.1` pretrain overlap unknown).

---

## 1. Supported Claims (Strictly Grounded in S41-B Empirical & Formal Results)

### 1.1 Verification Integrity, Official Parity, & Control Checks (`PASS`)
- **S40 Anchor & Official Metric Parity:** On `motion_dev8` (`COMBINED_SEQ`, `7,565` frames), `R0` (`A0/A0`) and `R3` (`M3/M3`, `seed=73`) reproduce S40 `A0` and `M3` across all `2` aggregate rows and `16` per-sequence rows with **`max_ratio_diff = 0.0`** (`HOTA`, `DetA`, `AssA`, `IDF1`, `MOTA`) and **`max_count_diff = 0`** (`IDSW`, `FP`, `FN`, `Frag`). Exported `aggregate_metrics.csv` (`4/4`) and `per_sequence_metrics.csv` (`32/32`) match `b2_summary` with `max_abs_diff = 0.000e+00`.
- **Independent Auditor 684-Row Threshold Parity:** Across all `4` conditions × `9` scopes (`8` sequences + `COMBINED_SEQ`) × `19` thresholds (`0.05..0.95`), the independent matching auditor (`scripts/s41b_matcher.py`) matches official TrackEval on **`684 / 684`** rows with `diff_TP = 0`, `diff_FN = 0`, `diff_FP = 0`, `diff_DetA = 0.0`, `diff_AssA = 0.0`, and `diff_HOTA = 0.0`.
- **Unit Fixtures & Positive Two-Frame Mathematical Witness (`B1`):** All unit boundary tests passed (`empty_frame`, `exact_tie` with `gap = 0.0` and `strict_flagged = false`, `rectangular_2x3_3x2` with `gap_23 = 0.7` and `gap_32 = 0.7`, `duplicate_id_error`, and `infeasible_1x1_exclusion` returning `infeasible = true` and `gap = "+inf"`). The tie-free 2-frame witness (`witness_2f`, `alpha = 0.50`) strictly flips frame-1 assignment from **`GT 1 -> ID 1`** (`IoU = 0.75`, `G = 0.368570`, `G*S = 0.276428`, `exclusion_gap = 0.066522`) to **`GT 1 -> ID 2`** (`IoU = 0.70`, `G = 0.353756`, `G*S = 0.247629`, `exclusion_gap = 0.012491 > 1e-10`) when only frame-2 box width for ID 2 changes (`strict_diff_id_at_050 = 1`), formally proving HOTA prefix reassignment is mathematically possible without ties or ID changes.
- **Negative Controls (`4/4` Passed) & Zero Certificate Violations:** For both `R0_vs_X0` and `R3_vs_X3`, `identity_copy`, `prefix_only`, and `frozen_global_alignment` produce `max_diff_matches_all_alphas = 0` across all `19` thresholds, and `clear_prefix` yields `0 / 40,734` mismatched prefix GT frames. Stability certificates show **`0` violations** across both `R0_vs_X0` and `R3_vs_X3`.

### 1.2 Main Fixed-Prefix Audit (`R0` vs `X0`: `A0` vs `A0[:k]+MIX[k:]`)
- **Full-Video Context (`COMBINED_SEQ`, `7,565` frames; `aggregate_metrics.csv`):** Replacing only suffix `A0` boxes with `MIX` changes full-video official metrics substantially (`R0 -> X0`: `HOTA 56.827003 -> 59.767801` [`+2.940798`], `DetA 71.098536 -> 76.386428` [`+5.287892`], `AssA 45.848048 -> 47.017369` [`+1.169321`], `IDF1 59.430748 -> 60.431700`, `IDSW 630 -> 792`), confirming the suffix perturbation itself is non-trivial.
- **Primary Endpoint (`alpha = 0.50`, `prefix_gt_frames = 40,734`; `prefix_pairs.csv`, `diagnostics.json`):**
  - `strict_diff_id = 0 / 36,154` both-accepted prefix GT frames (**`0.000000 / 1000`**), `ambiguous_diff_id = 0`, `diff_id = 0`, and **`0 / 8`** sequences with any strict switch.
  - `same_id = 36,154`, `both_unmatched = 4,575`, with only **`1` exit** (`ref_only_matched`, `dancetrack0020`, `f130_gt14`) and **`4` entrants** (`int_only_matched`, `dancetrack0020`, e.g., `f133_gt38`).
  - Diagnostic `prefix_AssA` shifts from `67.195605` (`R0`) to `67.190937` (`X0`), i.e., `Δ = -0.004668` percentage points (`|Δ| = 0.004668 < 0.10`).
- **All 19 Thresholds (`0.05..0.95`):** Across every single threshold `alpha` in `0.05..0.95`, `R0_vs_X0` exhibits **`diff_id = 0`**, **`strict_diff_id = 0`**, and **`ambiguous_diff_id = 0`** across all `8` sequences, with at most `8` exits (`alpha = 0.05, 0.10`), `8` entrants (`alpha = 0.05`), and `|Δ prefix_AssA| <= 0.011894` (largest `Δ = -0.011894` at `alpha = 0.10`; exact `0.0` at `alpha >= 0.80`).

### 1.3 Secondary Sensitivity Audit (`R3` vs `X3`: `M3` vs `M3[:k]+MIX[k:]`, `seed=73`)
- **Full-Video Context (`aggregate_metrics.csv`):** `R3 -> X3` yields `HOTA 61.926651 -> 62.482983` (`+0.556332`), `DetA 79.838884 -> 81.074464` (`+1.235580`), `AssA 48.253384 -> 48.345229` (`+0.091845`), `IDF1 61.140760 -> 61.247244`, `IDSW 814 -> 876`.
- **At `alpha = 0.50` (`prefix_pairs.csv`, `diagnostics.json`):**
  - `strict_diff_id = 0 / 37,897` (**`0.000000 / 1000`**), `ambiguous_diff_id = 0`, `diff_id = 0`, and **`0 / 8`** sequences with any strict switch.
  - `same_id = 37,897`, `both_unmatched = 2,831`, with **`2` exits** (`dancetrack0012` = `1`, `dancetrack0020` = `1`) and **`4` entrants** (`dancetrack0012` = `1`, `dancetrack0020` = `2`, `dancetrack0044` = `1`).
  - Diagnostic `prefix_AssA` shifts from `68.606872` (`R3`) to `68.600778` (`X3`), i.e., `Δ = -0.006094` percentage points (`|Δ| = 0.006094 < 0.10`).
- **Threshold Sensitivity (`0.05..0.95`):** At all thresholds `alpha >= 0.45`, `diff_id = 0` (`strict_diff_id = 0`). At lower IoU thresholds (`0.05..0.40`), **`1–2` strict switches** occur exclusively in **`dancetrack0044`** (`2` at `alpha = 0.05..0.20`, rate `0.051343–0.051565 / 1000`; `1` at `alpha = 0.25..0.40`, rate `0.025848–0.026094 / 1000`, `1/8` sequences), which remains ~20x below `1.0 / 1000` and produces `|Δ prefix_AssA| <= 0.007817` (peak at `alpha = 0.45`).

### 1.4 Prefix Stability Certificates (`alpha = 0.50`; `certificates.csv`, `diagnostics.json`)
Using only prefix cumulative `P` and suffix co-occurrence bound `[P, P+K]` (`W(M) - W(N) > 1e-10`), in `~1.06s` per pair:
- **`R0_vs_X0` (`36,155` prefix reference accepted edges):** **`20,825` (`57.5992%` / `57.60%`)** certified stable across arbitrary suffix box perturbations (`15,330` uncertified; `1` lost-match exit in uncertified edges, `0` switches, **`0` violations**).
  - Single local candidate (`cand = 1`, `S >= 0.50`): `19,855 / 33,240` (`59.73%`) certified (`0` changed, `0` violations).
  - Competitive multi-candidate (`cand >= 2`, `S >= 0.50`): **`970 / 2,915` (`33.28%`)** certified (`1` uncertified lost-match exit, `0` switches, `0` violations).
- **`R3_vs_X3` (`37,899` prefix reference accepted edges):** **`21,468` (`56.6453%` / `56.65%`)** certified stable (`16,431` uncertified; `2` lost-match exits in uncertified edges, `0` switches, **`0` violations**).
  - Single local candidate (`cand = 1`): `20,240 / 34,131` (`59.30%`) certified (`1` uncertified lost-match exit, `0` violations).
  - Competitive multi-candidate (`cand >= 2`): **`1,228 / 3,768` (`32.59%`)** certified (`1` uncertified lost-match exit, `0` switches, `0` violations).
- *Export note:* In `certificates.csv`, the 8 per-sequence rows list the pair label (`R0_vs_X0` / `R3_vs_X3`) in the `sequence` column rather than sequence IDs, though their counts match the canonical `motion_dev8` sequence order and sum exactly to the `COMBINED_SEQ` row (`36,155` and `37,899`).

### 1.5 Frozen Gate Outcome & Leave-One-Out Robustness (`STOP_PREFIX_CLAIM_NO_RETUNING`)
All three mandatory conjunction gates fail on primary pair `R0_vs_X0` at `alpha = 0.50` (`0/3` pass):

| Frozen Gate Requirement (`R0_vs_X0`, `alpha = 0.50`) | Observed Value | Threshold | Verdict |
| --- | ---: | ---: | --- |
| Strict prefix switch rate (`per 1000 both_accepted`) | `0.000000` (`0 / 36,154`) | `>= 1.0` | `FAIL` |
| Sequences with `>= 1` strict switch | `0 / 8` | `>= 4 / 8` | `FAIL` |
| Diagnostic `|Δ prefix_AssA|` (percentage points) | `0.004668` (`-0.004668`) | `>= 0.10` | `FAIL` |

Leave-one-sequence-out (`leave_one_out.csv`, `8` subsets per pair) confirms `0/3` gates pass in every 7-sequence subset for both `R0_vs_X0` (`rate = 0.0`, `seqs = 0/7`, `max |Δ prefix_AssA| = 0.006150`) and `R3_vs_X3` (`rate = 0.0`, `seqs = 0/7`, `max |Δ prefix_AssA| = 0.006825`).

---

## 2. Strictly Prohibited / Overclaimed Conclusions

1. **No Claim of Material Prefix Reassignment Under Fixed-`S0` Box Interventions:** It is strictly prohibited to claim that future-frame / global-alignment reassignment occurs noticeably in fixed-`S0` `A0/M3 -> MIX` interventions. Primary `R0_vs_X0` had literally **`0` ID switches across all 19 IoU thresholds** (`0.05..0.95`), and `R3_vs_X3` had `0` switches at all `alpha >= 0.45` and at most `2` switches in one sequence (`dancetrack0044`) at `alpha <= 0.20`.
2. **No Over-Generalization of This Null Result to All Trackers or Perturbations:** Conversely, S41-B's negative empirical result on fixed-`S0` `dev8` does **not** prove that arbitrary trackers, detectors, track-linking shifts, or adversarial/synthetic suffix perturbations can never trigger HOTA prefix reassignments. The tie-free 2-frame mathematical witness (`witness_2f`) explicitly exists, passed `B1`, and proves formal non-causality.
3. **No Extrapolation to Held-Out Splits, Other Datasets, Independent Tracker Families, or Alternate Cutpoints:** Results are restricted to `motion_dev8` (`8` sequences repeatedly used in `S35–S40`, overlapping `YOLOX-X train40`), shared upstream `SAM 2.1` track IDs (`A0/M3/MIX` are not independent tracker families), and the single midpoint cutpoint `k = floor(T/2)`. Do **not** extrapolate to `val25`, `test35`, `SportsMOT`, `MOT17`, or alternative cutpoints `k != floor(T/2)`, and do **not** retune `alpha` or cutpoints (`STOP_PREFIX_CLAIM_NO_RETUNING`).
4. **No Misrepresentation of Uncertified Edges, Diagnostic `prefix_AssA`, or S40 `M3`:**
   - Uncertified reference edges (`42.40%` in `R0_vs_X0`; `43.35%` in `R3_vs_X3`) must **not** be described as "unstable" (`[P, P+K]` is a conservative sufficient condition ignoring simultaneous feasibility; in fact, `0` certified or uncertified edges switched ID at `alpha = 0.50`).
   - Diagnostic `prefix_AssA` (`67.195605 -> 67.190937`) is a fixed-assignment prefix recount and must **not** be substituted for official TrackEval `COMBINED_SEQ` `AssA`.
   - S41-B does **not** reopen or rescue S40 `M3` (`STOP_MECHANISM_ROUTE_NO_RETUNING` remains permanently in force).

---

## 3. Authoritative Next Scientific Action

Aligned with `AGENTS.md`, `manifests/protocols/s41_hota_prefix_audit_v1_20261215.yaml`, `docs/a2a/S41_HOTA_PREFIX_AUDIT_TASK.md`, and `docs/thesis_paper_pack/06_thesis_and_icml_review_20261215.md`:

1. **Enforce `STOP_PREFIX_CLAIM_NO_RETUNING` & Close the Fixed-`S0` `dev8` Empirical Route:** Terminate the fixed-`S0` `motion_dev8` prefix-reassignment empirical route cleanly. Do **not** pursue an ICML 2027 submission anchored on this null empirical effect without independent cross-tracker evidence (and do not manufacture post-hoc rescues).
2. **Hard Execution Stop (No Automatic Escalation):** Do **NOT** run S41-B Round 2, threshold/cutpoint sweeps, `val25`, `test35`, `SportsMOT`, `MOT17`, or any GPU workloads, and do **NOT** run `git commit` or `git push` unless explicitly instructed by the user.
3. **Continue Master's Thesis Writing & Governance Handoff:** Proceed with Master's thesis drafting per `docs/thesis_paper_pack/06_thesis_and_icml_review_20261215.md` (preserving all negative/null findings honestly, including S40 and S41-B alongside B2 and M3), and ensure `reports/README.md`, `docs/progress_log.md`, and `docs/a2a/LATEST.md` reflect `STOP_PREFIX_CLAIM_NO_RETUNING` for S41-B while leaving the working tree uncommitted for user review.
