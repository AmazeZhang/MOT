# S35-rev2b Independent Scientific Claims Review

- **Experiment ID:** `s35_rev2b_ca_bisam_full_overnight_20261212`
- **Protocol & Task Contract:** `manifests/protocols/s35_rev2b_ca_bisam_full_overnight_20261212.yaml` (`version: 3`, `round_boundary: ROUND_2_OF_2_FINAL_SAM21_YOLOX_COMPLETION_AMENDMENT`) & `docs/a2a/S35_REV2B_CA_BISAM_FULL_OVERNIGHT_TASK.md`
- **Status:** `STOPPED_AT_STAGE_B_GATE` (`Stage A0 -> A1 -> B` completed; `Stage C val25` and `Stage D test35` 100% `SKIPPED`)
- **Verdict:** **`NEGATIVE_STAGE_B_GATE_CLOSE_SAM21_YOLOX_ROUTE`** *(secondary claims status: `PARTIALLY_SUPPORTED_STAGE_B_GATE_NOT_MET` — mechanistic sub-components verified, primary `motion_dev8 >= 66.0` gate failed)*
- **Source Verification:** Independently reconciled `reports/feasibility/s35_rev2b_ca_bisam_full_overnight_20261212/` (`README.md`, `aggregate_metrics.csv`, `per_sequence_metrics.csv`, `learning_curves.csv`, `diagnostics.json`, `cases.jsonl`, `run_manifest.json`, `calibration_lock.json`) against `/media/imc/data/mot-data/runs/s35_rev2b_ca_bisam_full_overnight_20261212/stage_a0_parity.json`, `stage_a1.json`, and `stage_b.json`. Maximum numeric diff between exported CSVs and source JSONs is `0.0`.

---

## 1. Stage-by-Stage Evidence Boundary & Supported Claims

### Stage A0 (`t_pos` Numerical Parity & Closed-Bijection M2 Unit Tests — `PASS`)
- **What IS Supported:**
  1. **Batched Propagation Parity:** On physical GPU 1 (`stage_a0_parity.json`, `diagnostics.json`), `_batched_propagate_tracks` matches `sam.track_step` across `297` object-steps (`t=2..100`) for both `S0_fifo` (`max_pred_masks_abs_diff = 0.0`, `max_obj_ptr_abs_diff = 0.0`, `max_logit_abs_diff = 9.09e-7`) and `M1_chronological` (`max_pred_masks_abs_diff = 0.0`, `max_obj_ptr_abs_diff = 0.0`, `max_logit_abs_diff = 7.15e-7`).
  2. **Closed-Bijection M2 Unit Tests:** All 3 unit cases passed (`reject_one_sided_half_swap -> {}`, `accept_closed_2cycle_swap -> {31: 37, 37: 31}`, `accept_3cycle_plus_disjoint_stitch -> {1: 2, 2: 3, 3: 1, 10: 50}`).
  3. **Safety & Asset Compliance:** Physical GPUs `{0, 5}` excluded (`{1,2,3,4,6,7}` verified in `hardware_preflight.json`), `non_finite_events = 0`, `gt_read = False`.
- **Boundary:** Unit-level forward numerical parity and synthetic graph-constraint tests only; does not establish tracking accuracy.

### Stage A1 (`dancetrack0020`, `S0, S1, S1_M3_ONLINE, S2` — `PASS`)
- **What Amendments 1 & 2 Achieved (`stage_a1.json`):**
  - **Amendment 1 (M2 Closed-Bijection Swap Guard):** On `dancetrack0020` (`583` frames, GPU 1), `S2_CA_BI_ISLAND` opened `175` islands, evaluated `151`, and committed `2` swaps + `2` stitches (`4` non-zero interventions) with **`m2_deleted_surviving_tracks = 0`**, eliminating the S35-rev2 `+120 FN` living-track deletion bug (`FN 3,927 -> 3,816` vs rev2 `S2`, `HOTA 53.334 -> 53.793`, `+0.334 HOTA` over rev2b `S1 = 53.459`, though `IDSW 357 -> 368`).
  - **Amendment 2 (Amodal-Aligned Stage A1 Gate):** All Stage A1 engineering and accuracy thresholds passed: `max_peak_vram_gib = 8.275 <= 18.0`, `max_projected_6gpu_val25_hours = 0.731 <= 1.5`, `non_finite_events = 0`, modal `max(S0, S1) = 53.459 >= 52.0` (`S0 = 52.025`, `S1 = 53.459`), and `S1_M3_ONLINE = 61.195 >= 58.0` (`DetA = 71.662`, `AssA = 52.636`, `IDF1 = 65.750`, `MOTA = 79.900`, `IDSW = 595`).
- **Mandatory Evidence Disclosures:**
  - `dancetrack0020` is a **single `train40` sequence** (`motion_dev8` member; frozen S26 `train40` `YOLOX-X` detector weight overlap disclosed).
  - `S1_M3_ONLINE` in Stage A1 reused the **frozen S35 v1 `motion_train32`-only M3 checkpoint** (`/media/imc/data/mot-data/runs/s35_ca_bisam_native_sam21_mot_20261212/stage_b/m3_train32.pt`, strictly disjoint from `dancetrack0020`).
  - Stage A1 ran at `seed = 73` only with pre-calibration defaults (`S2` did not use `cal6`-locked thresholds).

### Stage B (`motion_dev8`, 8 seqs, 7,565 frames — `FAIL (STOP)`)

#### Full 6-Arm Stage B Results (`stage_b.json` & `aggregate_metrics.csv`, `seed=73`)
*(Calibration locked strictly on zero-overlap `cal6_motion_train32_step6` [`6,995` frames]: `S0_td050_tn030`, `S1_nu055_r055`, `S2_ds005_st045`.)*

| Arm | HOTA | ΔHOTA vs `S0` | DetA | AssA | ΔAssA vs `S0` | IDF1 | MOTA | IDSW (HighOvl / AfterGap) | Mean FPS | Peak VRAM (GiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `S0_SAM2_NATIVE_BASE` | 56.443 | 0.000 | 71.289 | 45.098 | 0.000 | 59.029 | 78.949 | 618 (403 / 487) | 7.540 | 4.061 |
| `S1_CA_MEM_ONLINE` | 54.743 | -1.700 | 69.936 | 43.138 | -1.960 | 58.088 | 75.727 | 1822 (1162 / 867) | 7.403 | 4.438 |
| `S1_M3_ONLINE` | **60.206** | **+3.763** | **78.982** | **46.048** | **+0.950** | **60.515** | **85.775** | 2515 (1685 / 742) | 7.198 | 4.437 |
| `S2_CA_BI_ISLAND` | 53.794 | -2.649 | 69.726 | 41.795 | -3.303 | 56.436 | 75.564 | 1828 (1191 / 878) | 5.546 | 8.284 |
| `S3_RULE_CTRL` | 54.746 | -1.697 | 71.702 | 42.039 | -3.059 | 57.293 | 79.248 | 2089 (1409 / 884) | 5.526 | 8.284 |
| `S3_CA_BI_AMODAL` | 59.094 | +2.651 | 78.625 | 44.568 | -0.530 | 58.926 | 85.530 | 2502 (1725 / 757) | 5.451 | 8.293 |

#### What IS Supported on `motion_dev8`:
1. **`S0` Persistent Occlusion Propagation (`+6.602 HOTA` vs S35 v1 `S0`):** Separating SAM 2.1 propagation from emission for occluded non-`TERMINATED` tracks executed `378` `persistent_sam2_recoveries` on `motion_dev8`, lifting `S0_SAM2_NATIVE_BASE` from S35 v1's `49.841 HOTA / 35.866 AssA / 49.673 IDF1` to **`56.443 HOTA (+6.602) / 45.098 AssA (+9.232) / 59.029 IDF1 (+9.356)`** (`IDSW 627 -> 618`).
2. **`M3` (`AmodalRefinerMLP`) Learned Amodal Box Gain (`S1_M3_ONLINE = 60.206`):** Trained strictly on disjoint `motion_train32` (`12,292` trainable params, `260,487` samples [`17,285` occluded], `16` epochs, `occ_giou_loss 0.2254 -> 0.1460`), `S1_M3_ONLINE` reached **`60.206 HOTA`**, outperforming:
   - `S1_CA_MEM_ONLINE` on **`8/8` sequences** (`+5.463 HOTA`, `+9.046 DetA`, `+2.909 AssA`, `+2.427 IDF1`, `+10.048 MOTA`; `FP 8509 -> 4088`, `FN 9354 -> 4933`);
   - `S0_SAM2_NATIVE_BASE` on **`5/8` sequences** (`+3.763 HOTA`, `+7.693 DetA`, `+0.950 AssA`, `+1.486 IDF1`, `+6.826 MOTA`);
   - Phase 1 calibrated `motion_dev8` anchor `T2_TH040 = 57.572` by **`+2.634 HOTA`**.
   - Similarly, `S3_CA_BI_AMODAL` (`59.094 HOTA`) beat zero-parameter analytic `S3_RULE_CTRL` (`54.746 HOTA`) on **`8/8` sequences** (`+4.347 HOTA`, `+6.923 DetA`, `+2.529 AssA`, `+6.282 MOTA`).
   - *Collateral cost:* Recovering occluded detections also exposed many high-overlap switches (`IDSW 1822 -> 2515` for `S1_M3` vs `S1`, `HighOvl 1162 -> 1685`), and `S1_M3_ONLINE` still regressed vs `S0` on `3/8` sequences (`dt0033 -13.028`, `dt0037 -3.652`, `dt0053 -1.038`).
3. **`M2` Closed-Bijection Zero Track-Deletion Guarantee:** Across `1,034` opened and `860` evaluated islands on `motion_dev8` (`S2`, `S3_RULE_CTRL`, `S3_CA_BI_AMODAL`), `M2` committed `11` swaps + `30` stitches = `41` interventions with **`m2_deleted_surviving_tracks = 0`**, improving ultra-crowded `dancetrack0044` (`S1 31.120 -> S2 32.271`, `S1_M3 36.183 -> S3 37.562`; `dt0044 IDSW 737 -> 677` and `963 -> 852`).

#### What is REFUTED / NOT MET on `motion_dev8`:
1. **Primary Stage B Gate Failed (`60.206 < 66.0 HOTA`):** Best arm `S1_M3_ONLINE = 60.206` missed the non-negotiable `>= 66.0 HOTA` gate by **`-5.794 HOTA`** (and `ΔAssA = +0.950 < +2.0` vs `S0`). Because `DetA = 78.982`, reaching `66.0 HOTA` requires `AssA ~ 55.2`, whereas `S1_M3_ONLINE` stalled at `AssA = 46.048` (`IDSW = 2,515`).
2. **`M1` (`S1_CA_MEM_ONLINE`) Regressed Below `S0` (`-1.700 HOTA`):** Under `cal6`-selected `theta_nu=0.55, tau_reid=0.55`, `S1` (`54.743`) lost to `S0` (`56.443`) on **`6/8` sequences** (`-1.700 HOTA`, `-1.960 AssA`, `-0.941 IDF1`, `-3.222 MOTA`), tripling `IDSW` (`618 -> 1,822`; `596` DINOv2 Re-ID recoveries, `1,358` CoI suppressions), with severe degradation on uniform-costume/long sequences (`dancetrack0033: 69.439 -> 52.863 [-16.576]`, `dt0037: -6.377`, `dt0053: -6.118`, `dt0044 IDSW: 194 -> 737`).
3. **`M2` (`S2_CA_BI_ISLAND` & `S3_CA_BI_AMODAL`) Regressed Below Matched Online Arms:**
   - `S2_CA_BI_ISLAND` (`53.794`) regressed **`-0.948 HOTA / -1.343 AssA / -1.651 IDF1`** below `S1` (`54.743`), losing on `5/8` sequences (`2` ties, `1` win on `dt0044`), with `-25.1%` FPS (`7.403 -> 5.546`) and `+86.7%` VRAM (`4.438 -> 8.284 GiB`).
   - `S3_CA_BI_AMODAL` (`59.094`) regressed **`-1.112 HOTA / -1.480 AssA / -1.588 IDF1`** below `S1_M3_ONLINE` (`60.206`), losing on `5/8` sequences (`2` ties, `1` win on `dt0044`), e.g. `dancetrack0033` (`56.411 -> 50.813 [-5.598]`) and `dancetrack0086` (`75.715 -> 74.101 [-1.614]`), driven by `cal6`-locked `delta_swap=0.05` triggering harmful swaps under uniform costumes.

---

## 2. Forbidden, Overclaimed, or Unverified Claims

| Disallowed / Overclaimed Statement | Why Forbidden by Evidence Boundaries |
| :--- | :--- |
| **Any claim on DanceTrack `val25` or `test35`** | Stage C (`val25`, `25,508` frames) and Stage D (`test35`, `38,551` frames) were **100% `SKIPPED`** (`aggregate_metrics.csv` rows 30–35, `run_manifest.json`). Zero unseen-benchmark data was touched. |
| **Treating `motion_dev8` (`60.206 HOTA`) as unbiased validation or generalization** | `motion_dev8` is an 8-sequence subset of `train40` where the frozen S26 `YOLOX-X` detector was trained (**detector weight overlap explicitly disclosed**). It is an engineering/dev gate only, single seed (`seed=73`). |
| **Claiming `M1` (`CA-Mem`) or `M2` (`BI-Island`) improved closed-loop MOT over `S0` / `S1_M3`** | On `motion_dev8`, `S1 < S0` (`-1.700 HOTA`), `S2 < S1` (`-0.948 HOTA`), and `S3 < S1_M3` (`-1.112 HOTA`); only `S0` persistence (vs v1) and `M3` amodal refinement (`S1_M3` vs `S1`/`S0`) produced net positive `HOTA` gains. |
| **Claiming multi-seed reproducibility or Stage C causal truncation parity** | Only `seed=73` ran; Stage C's `dancetrack0004` `200/250`-frame truncation parity and GPU 1 `batch=1` profiling were skipped (`diagnostics.json` `stage_c_* = null`; `max_lookahead_verified = 45` is runtime telemetry only). |

---

## 3. Protocol Verdict & Next Action

- **Protocol Compliance Check:**
  - `round_boundary`: `ROUND_2_OF_2_FINAL_SAM21_YOLOX_COMPLETION_AMENDMENT`
  - `stage_b_motion_dev8.on_fail`: `STOP_BEFORE_VAL25_AND_CLOSE_SAM21_YOLOX_ROUTE`
  - Resource usage stayed well within limits (`2.599h <= 9.0h`, `9.188 GPUh <= 45.0 GPUh`, `0.121 GiB <= 25.0 GiB`, GPUs `{1,2,3,4,6,7}` only).
- **Exact Verdict:** **`NEGATIVE_STAGE_B_GATE_CLOSE_SAM21_YOLOX_ROUTE`** *(secondary claims status: `PARTIALLY_SUPPORTED_STAGE_B_GATE_NOT_MET`)*.
- **Exact Next Action:**
  1. **Execute Clean Route Closure:** Finalize `reports/feasibility/s35_rev2b_ca_bisam_full_overnight_20261212/EXPERIMENT_AUDIT.md` & `CLAIMS_FROM_RESULTS.md`, update `reports/README.md`, `docs/progress_log.md`, and `docs/a2a/LATEST.md`, and **STOP cleanly** (`val25`/`test35` untouched, no Round 3 micro-tuning on `SAM 2.1 + YOLOX-X`, no auto-launch of `S36`, no auto git commit/push).
  2. **Research Pivot (Separate Task/Protocol Required):** Close the `SAM 2.1 + YOLOX-X` (`M1/M2` heuristic Re-ID / DINOv2 swap) route per the `ROUND_2_OF_2` boundary and pivot future thesis effort away from appearance-heavy post-hoc SAM2 memory/island patching under `AssA ~ 45–46` toward a stronger unified association / motion-temporal paradigm (without reusing or mutating frozen S35 artifacts).
