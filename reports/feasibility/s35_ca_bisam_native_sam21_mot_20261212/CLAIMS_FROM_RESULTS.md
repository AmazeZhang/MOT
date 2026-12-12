# S35 Independent Scientific Claims Audit (`CLAIMS_FROM_RESULTS.md`)

- **Experiment ID:** `s35_ca_bisam_native_sam21_mot_20261212`
- **Status:** `STOPPED_AT_STAGE_B_GATE` (`NEGATIVE_STAGE_B_GATE_STOPPED_BEFORE_VAL25`)
- **Claims Verdict:** `PARTIALLY_SUPPORTED_STAGE_B_GATE_NOT_MET`
- **Audit Basis:** Independent read-only reconciliation of `README.md`, `aggregate_metrics.csv`, `per_sequence_metrics.csv`, `learning_curves.csv`, `diagnostics.json`, `cases.jsonl`, `run_manifest.json`, `calibration_lock.json`, `S35_CA_BISAM_NATIVE_SAM21_MOT_TASK.md`, and `s35_ca_bisam_native_sam21_mot_20261212.yaml`.

---

## 1. Supported Claims (Strictly Scoped to Verified Evidence)

| Claim ID | Permitted Scientific / Engineering Claim | Quantitative Evidence & Provenance | Mandatory Scope Boundary |
| :--- | :--- | :--- | :--- |
| **C1. Stage A1 Engineering Feasibility & S30 Collapse Resolution** | Native streaming `SAM 2.1 Large` (`bfloat16`) with `O(N_t)` memory pruning eliminated the catastrophic S30 collapse on crowded `dancetrack0020` with zero non-finite events. | `aggregate_metrics.csv` (`stage_a1_dancetrack0020`, `seed=73`): `S0 = 48.589 HOTA` (`163` IDSW), `S1 = 51.717 HOTA` (`910` IDSW) vs S30 historical `val25 = 30.346 HOTA / 83,115 IDSW`; `diagnostics.json`: `non_finite_events = 0`, `dev8` peak VRAM `4.085–4.414 GiB` (`S0/S1`) and `8.269–8.282 GiB` (`S2/S3`). | Single sequence (`dancetrack0020`, `train40` member); S0/S1 Stage B configs later changed per `run_manifest.json` deviation (`clip(dot,0,1)`, `tau_det=0.65`, ghost suppression). |
| **C2. Stage B Gate Failure & Clean Protocol Stop** | The frozen Stage B gate (`motion_dev8 best >= 66.0 HOTA`) failed cleanly, triggering immediate stop before blind `val25` and `test35`. | `aggregate_metrics.csv`: best arm `S3_CA_BI_AMODAL = 57.066 HOTA` (`< 66.0`); all 5 `val25_blind` rows marked `SKIPPED`. | Confirms protocol discipline; provides zero evidence on unseen `val25` or `test35`. |
| **C3. M1 (`CA-Mem`) Strictly Online Delta vs `S0` (with Trade-off)** | On `motion_dev8`, adding competitor-aware memory quarantine and clean-anchor `LOST` Re-ID (`S1`) improved aggregate `HOTA`, `AssA`, and `IDF1` over `S0`, while increasing `IDSW` (`after_gap` bottleneck). | `aggregate_metrics.csv` & `diagnostics.json` (`motion_dev8`, `seed=73`): `S1` vs `S0` gives `+2.381 HOTA` (`49.841 -> 52.222`), `+3.161 AssA` (`35.866 -> 39.027`), `+2.953 IDF1` (`49.673 -> 52.626`), `6,875 / 75,934` (`9.054%`) quarantined writes, `340` LOST recoveries, births `511 -> 447`; however `IDSW` rose `627 -> 909` (`672 / 909 = 73.93%` `after_gap`), and `dancetrack0033` regressed `-10.103 HOTA` (`54.669 -> 44.566`). | Valid on `motion_dev8` (`train40` subset) at `seed=73` only; `FPS` slightly dropped `8.234 -> 7.942`. |
| **C4. M2 (`BI-Island`) Confirmed Null Intervention Effect** | On `motion_dev8`, `S2_CA_BI_ISLAND` committed zero island swaps, producing outputs identical to `S1` while adding compute and VRAM overhead. | `diagnostics.json`: `islands_opened = 875`, `islands_evaluated = 761`, `islands_swapped = 0`; `aggregate_metrics.csv` & `per_sequence_metrics.csv`: `S2` identical to `S1` on all metrics (`52.222 HOTA`, `39.027 AssA`, `909 IDSW`), while `mean_fps` dropped `7.942 -> 6.043` and `max_peak_vram_gib` rose `4.414 -> 8.269 GiB`. Same null result on `calibration5_train40_step8` (`64.861 HOTA` across `S2_C0/C1/C2 == S1_C2`). | Observed under current `S2` configuration (`locked_m2`, `alpha_f=0.25`); proves `M2` contributed `0.0` to `S2`/`S3` gains. |
| **C5. M3 (`AmodalRefinerMLP`) `DetA` & `HOTA` Gain over Modal `S2` and Analytic `S3_RULE_CTRL`** | A `12,292`-parameter residual MLP trained strictly on disjoint `motion_train32` substantially improved `DetA`, `MOTA`, and `HOTA` on `motion_dev8` over both modal `S2` and zero-param `S3_RULE_CTRL`, while exposing unresolved `IDSW`. | `aggregate_metrics.csv` & `per_sequence_metrics.csv` (`motion_dev8`, `seed=73`): `S3_CA_BI_AMODAL` (`57.066 HOTA`, `79.084 DetA`, `86.293 MOTA`) vs `S2` (`+4.844 HOTA`, `+8.666 DetA`, `+8.512 MOTA`) and vs `S3_RULE_CTRL` (`+4.158 HOTA`, `+7.045 DetA`, `+5.440 MOTA`; `FP 5,071 -> 2,751`, `FN 9,449 -> 7,129`). Outperforms `S2` and `S3_RULE_CTRL` on `8/8` sequences (`HOTA`, `DetA`, `AssA`, `MOTA`) and `S0` on `7/8` (`dt0033` exception). Collateral cost: `IDSW` increased `909 (S2) / 1,008 (Rule) -> 1,236` (`HighOvl 561 -> 822`) as recovered occluded detections exposed association switches. | Engineering gate (`motion_dev8` uses frozen S26 `train40` `YOLOX-X` caches); `S3` inherits `M2` `0`-swap compute overhead; `AssA = 41.334` remains far below `55+` needed for `66+` HOTA. |
| **C6. Resource & Data-Isolation Compliance** | Execution stayed within wall-clock, GPU-hour, VRAM, GPU-exclusion, and `gt_read=False` inference rules. | `run_manifest.json`: `wall_seconds = 7207.18` (`2.002h <= 8.0h`), `gpu_device_hours = 5.967 <= 36.0`, `peak_vram_mib = 8480.8` (`8.282 GiB <= 18.0 GiB`), physical GPUs `{1,2,3,4,6,7}` only (0/5 excluded), `gt_read=False`, M3 trained on `motion_train32` (`256,802` samples, `16` epochs). | Single seed (`seed=73`); `cpu_core_hours` not metered. |

---

## 2. Strictly Disallowed, Overclaimed, or Unverified Claims

| Disallowed Claim | Why Forbidden / Unverified |
| :--- | :--- |
| **Any performance claim on unseen `DanceTrack val25` or `test35`** | Stage C (`val25`) and Stage D (`test35`) were **SKIPPED** (`aggregate_metrics.csv` rows 18–22). No unseen-split evidence exists. |
| **Treating `motion_dev8` (`57.066 HOTA`) as unbiased validation or generalization proof** | `motion_dev8` is a subset of `train40` where the frozen S26 `YOLOX-X` detector was trained (`run_manifest.json` & protocol explicitly restrict it to an engineering dev gate). Moreover, `dancetrack0044` is in both `calibration5_train40_step8` and `motion_dev8`. |
| **Claiming `CA-BiSAM` achieved a Phase 2 breakthrough or beat prior baselines** | Even on `train40`-overlapping `motion_dev8`, `S3_CA_BI_AMODAL = 57.066` fails the `66.0` Stage B gate and trails Phase 1 calibrated `dev8` anchor `T2_TH040 = 57.572`. No comparison against `val25` anchors (`B2_PAFPN_RT 59.607`, `FDTA 64.919`) is valid. |
| **Claiming `M2` (`BI-Island`) improves tracking association or reduces swaps** | `M2` executed `0 / 761` swaps (`S2 == S1` identically) while reducing speed by `-23.9%` (`7.942 -> 6.043 FPS`) and nearly doubling VRAM (`4.414 -> 8.269 GiB`). |
| **Claiming multi-seed reproducibility or verified causal lookahead parity** | Only `seed=73` was run; Stage C `dancetrack0004` `200/250`-frame truncation parity and `<=45f` causal assertions were not executed in Stage B (`max_lookahead_verified = 45` in `diagnostics.json` reflects runtime telemetry only). |

---

## 3. Numeric Reconciliation Note

During independent review, minor text/note rounding discrepancies flagged in the initial draft (`README.md` `dt0053` `+9.50 -> +9.49`, `S0` peak VRAM `4.08 -> 4.09`, symlink-inclusive `0.431 -> 0.410 GiB` disk total; and `cases.jsonl` `notes` text for `dt0024` & `dt0020`) were reconciled directly in `scripts/s35_report.py` and re-exported with `0.0` error across all tables.

---

## 4. Next Decision Gates (Anti-Rabbit-Hole Governance)

1. **Immediate Research Decision (S35-rev2 vs Pivot, Max 1–2 Rounds):** Do **not** touch `val25` or launch `S36` until a revised task/protocol explicitly targets the **`AssA` (`39–41`) bottleneck** while preserving `M3` (`79.084 DetA`):
   - *(a)* Fix `M2` (`BI-Island`) by removing the unconditional $F_{ii}=1.0$ diagonal bias and extending island matching to `LOST` pre-island tracks $\leftrightarrow$ newborn/re-activated post-island tracks (targeting the `73.93%` after-gap IDSW share);
   - *(b)* Relax `S1` uniform-costume `tau_reid` / pause aggressiveness (`dt0033` regression) and test disabling `M2` unless `islands_swapped > 0` actually yields net `AssA`/`HOTA` gain over `S1 + M3`.
2. **Stage B Re-Entry Gate:** Revised protocol must pass **`motion_dev8 >= 66.0 HOTA`** (and strictly beat `T2_TH040 = 57.572` and `S1 + M3` control) within `<= 2` rounds before unlocking Stage C.
3. **Stage C (`val25`) & Stage D (`test35`) Gates:** Only after Stage B passes, evaluate on unseen `val25` (with `M3` retrained on full `train40`, causal prefix/lookahead checks verified) and require **`S1 >= 68.0` (`>= +1.5` vs `S0`)** or **`best near-online >= 70.0` (`>= +1.0` vs `S1`, `>= +2.5` vs `S0`)** before conditional `test35` packaging (`seed=13, 37, 73` confirmation if promoted).
