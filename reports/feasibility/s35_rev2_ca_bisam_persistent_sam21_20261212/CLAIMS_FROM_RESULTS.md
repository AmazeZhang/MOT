# S35-rev2 Independent Scientific Claims Audit (`CLAIMS_FROM_RESULTS.md`)

- **Experiment ID:** `s35_rev2_ca_bisam_persistent_sam21_20261212`
- **Status:** `STOPPED_AT_STAGE_A1_GATE` (`NEGATIVE_STAGE_A1_MODAL_HOTA_GATE_STOPPED_BEFORE_STAGE_B_AND_VAL25`)
- **Claims Verdict:** `PARTIALLY_SUPPORTED_STAGE_A1_GATE_NOT_MET`
- **Audit Scope:** Independent read-only reconciliation of `reports/feasibility/s35_rev2_ca_bisam_persistent_sam21_20261212/` against `docs/a2a/S35_REV2_CA_BISAM_PERSISTENT_SAM21_TASK.md`, `manifests/protocols/s35_rev2_ca_bisam_persistent_sam21_20261212.yaml`, and frozen S35 v1 artifacts.

---

## 1. Supported Claims (Strictly Scoped to Verified Evidence)

| Claim ID | Permitted Scientific / Engineering Claim | Quantitative Evidence & Provenance | Mandatory Scope Boundary |
| :--- | :--- | :--- | :--- |
| **C1. Stage A0 `t_pos` Numerical Parity (`PASS`)** | `_batched_propagate_tracks` matches official `sam.track_step` within `bfloat16`/FP32 numerical tolerance across `297` object-steps (`t=2..100` after `t=1` init) on GPU 1 for both `S0_fifo` and `M1_chronological`. | `diagnostics.json`: `checked_object_steps = 297` each; `max_pred_masks_abs_diff = 0.0`, `max_obj_ptr_abs_diff = 0.0`, `max_logit_abs_diff <= 9.09e-7`. | Unit-level forward parity only. |
| **C2. Fix 1 Persistent Propagation Gain (`S0` on `dt0020`)** | Separating propagation from emission for non-`TERMINATED` tracks raised `S0_SAM2_NATIVE_BASE` on crowded `dancetrack0020` relative to S35 v1 Stage A1. | `aggregate_metrics.csv` & `diagnostics.json`: `S0 = 52.025 HOTA / 61.645 DetA / 44.403 AssA / 58.648 IDF1 / 66.962 MOTA` (`194` IDSW, `2,544` FP, `3,927` FN), `+3.436 HOTA / +4.925 AssA` vs S35 v1 Stage A1 (`48.589 / 39.478`), `76` `persistent_sam2_recoveries`, `births 128 -> 83`. | Single sequence (`dt0020`, `train40` member), `seed=73` only; `IDSW` (`163 -> 194`) and `FP` (`1,984 -> 2,544`) rose alongside `FN` drop (`4,634 -> 3,927`). |
| **C3. Fix 2 Chronological Clean Memory + CoI Gain (`S1` on `dt0020`)** | Recent clean `RELIABLE` memory + `Union-IoU CoI` guard + Tier-1 recovery improved `S1_CA_MEM_ONLINE` on `dancetrack0020` over S35 v1 Stage A1 and over rev2 `S0` in `AssA/IDF1/HOTA`. | `aggregate_metrics.csv` & `diagnostics.json`: `S1 = 53.459 HOTA / 61.062 DetA / 47.318 AssA / 62.012 IDF1 / 65.049 MOTA` (`357` IDSW); vs S35 v1 Stage A1 `S1`: `+1.742 HOTA`, `+2.621 AssA`, `IDSW -553` (`910 -> 357`); `3,089 / 19,255` (`16.04%`) quarantined writes, `113` CoI suppressions, `131` persistent SAM2 + `134` LOST Re-ID recoveries. | Single sequence (`dt0020`), uncalibrated defaults (`tau_det=0.50, tau_reid=0.68`); vs rev2 `S0`, `S1` trades `-0.583 DetA`, `-1.913 MOTA`, `+163 IDSW` for `+1.433 HOTA / +2.915 AssA`. |
| **C4. Fix 3 Generalized M2 Non-Zero Interventions (`S2` on `dt0020`, `-0.125` Net HOTA Delta)** | Generalized contact islands broke S35 v1's `0`-swap deadlock, committing non-zero swap and stitch interventions on `dt0020` while cutting `IDSW` vs `S1`, without improving `HOTA/AssA/IDF1` on `dt0020`. | `diagnostics.json` & `cases.jsonl`: `129` opened, `89` evaluated, `1` swap + `2` stitches (`3` interventions). `IDSW 357 -> 317` (`-40`), `FP 2,887 -> 2,817`, `Frag 685 -> 635`, `FN 3,807 -> 3,927` (`+120`), `53.334 HOTA` (`-0.125` vs `S1`). | Single sequence (`dt0020`), uncalibrated thresholds and modal boxes only; non-zero trigger verified (`3/89`), not a net `HOTA` win over `S1`. |
| **C5. Stage A1 Gate Failure, Modal `DetA` Ceiling Diagnosis, & Clean Stop** | Stage A1 passed VRAM (`8.267 <= 18.0 GiB`), speed (`0.683 <= 1.5h/arm`), and `M2 > 0` checks, but failed `max(S0, S1) >= 56.0 HOTA` (`53.459 < 56.0`) because modal-only SAM 2.1 masks without M3 cap `DetA` at `60.8–61.6` on `dt0020`; execution stopped cleanly before Stage B/C/D. | `aggregate_metrics.csv`, `run_manifest.json`: best `S1 = 53.459 < 56.0`; `S0/S1/S2 DetA = 61.645 / 61.062 / 60.837` (vs S35 v1 `dt0020 DetA = 70.962` with M3). All `motion_dev8` (`6` rows) and `val25_blind` (`6` rows) marked `SKIPPED`; `val25` & `test35` untouched; `0.855h` wall, `0.789 GPUh`, physical GPU 1 only (`0/5` excluded), `gt_read=False`. | Stage B/C/D never ran; Fix 4 (`S1_M3_ONLINE`, `cal6`) and `S3_CA_BI_AMODAL` have zero rev2 measurements. |

---

## 2. Forbidden, Overclaimed, or Unverified Claims

| Disallowed / Overclaimed Statement | Why Forbidden or Unverified |
| :--- | :--- |
| **Claiming Fix 4 (`S1_M3_ONLINE` / `cal6`) was tested or that `S1 + M3` empirically hits `57.9+ HOTA`** | Stage B/C/D were `SKIPPED`. Any `~57.9` estimate combining v1 `M3` `DetA` (`70.96`) with rev2 `S1` `AssA` (`47.32`) is strictly an unexecuted geometric estimate, not an experimental measurement. |
| **Any performance claim on `motion_dev8`, unseen `DanceTrack val25`, or blind `test35`** | Zero Stage B, C, or D runs occurred (`aggregate_metrics.csv` rows marked `SKIPPED`). |
| **Claiming multi-seed reproducibility, causal truncation parity, or net `M2` `HOTA` gain** | Single sequence (`dt0020`, `train40` subset), single seed (`seed=73`), and `S2` yielded `-0.125 HOTA` vs `S1` despite `-40 IDSW`. |

---

## 3. Post-Audit Reconciliation Note

Minor prose discrepancies identified during review (`README.md` `72 -> 76` `persistent_sam2_recoveries`, `0.682 -> 0.683h` rounding, `cases.jsonl` `arm_a` `"Stage B -> Stage A1"` label, and specifying Fixes 1–3 only rather than all 4 fixes) were corrected directly in `scripts/s35r2_report.py` and re-exported with `0.0` numeric error across all tables.

---

## 4. Next Decision (`ROUND_2_OF_2` Anti-Rabbit-Hole Governance)

1. **Preserve the Stop:** Under `AGENTS.md` and `round_boundary: ROUND_2_OF_2_FINAL_SAM21_YOLOX_ROUTE`, no further GPU runs are authorized without explicit research-side instruction.
2. **Binary Research Decision:**
   - **Option A (Close `SAM 2.1 + YOLOX-X` Route Cleanly):** Accept Stage A1's modal `DetA` ceiling finding as the clean boundary of `Round 2 / 2` and pivot to a higher-ceiling paradigm (e.g., stronger Apache-2.0 detector / unified association) without opening Round 3 micro-tuning.
   - **Option B (Explicit Protocol Amendment `v2 -> v3` Only if Desired):** Evaluate `S1_M3_ONLINE` (reusing frozen `motion_train32` `M3`) inside Stage A1 (`>= 56.0` gate) to bypass the modal-only `DetA` bottleneck, while preserving `motion_dev8 >= 66.0` as the strict non-negotiable Stage B gate before `val25`.
