# S36 Claims Review (`CLAIMS_FROM_RESULTS.md`)

- **Experiment ID:** `s36_amodal_sam2_st_idc_mot_20261213`
- **Protocol:** [`manifests/protocols/s36_amodal_sam2_st_idc_mot_20261213.yaml`](../../../manifests/protocols/s36_amodal_sam2_st_idc_mot_20261213.yaml) (`v1`, sha256 `44653141c2df31e4b3c089d129bd5477941284503be6d00375c3f8f396b3783c`)
- **Task Document:** [`docs/a2a/S36_AMODAL_SAM2_ST_IDC_MOT_TASK.md`](../../../docs/a2a/S36_AMODAL_SAM2_ST_IDC_MOT_TASK.md)
- **Authoritative Sources Verified:**
  - `reports/feasibility/s36_amodal_sam2_st_idc_mot_20261213/` (`README.md`, `aggregate_metrics.csv`, `per_sequence_metrics.csv`, `learning_curves.csv`, `diagnostics.json`, `cases.jsonl`, `run_manifest.json`)
  - `/media/imc/data/mot-data/runs/s36_amodal_sam2_st_idc_mot_20261213/stage_a0_parity.json`
  - `/media/imc/data/mot-data/runs/s36_amodal_sam2_st_idc_mot_20261213/stage_a1.json`
  - `/media/imc/data/mot-data/runs/s36_amodal_sam2_st_idc_mot_20261213/stage_a1/official/metrics_summary.json`
- **Verdict:** **`PARTIALLY_SUPPORTED_STAGE_A1_GATE_NOT_MET`** (`STOPPED_AT_STAGE_A1_GATE` / `NEGATIVE_STAGE_A1_VAL25_ONLINE_GATE_NOT_MET`)
- **Recommended Next Action:** **`STOP_AND_REPORT_VAL25_ANCHOR`** (preserve `train40` & `val25` telemetry/`obj_ptr` caches and `m3_train32.pt`/`m3_train40.pt` checkpoints; await research-side decision on issuing `S36-rev2` to unlock Stage B → C `ST-IDC` evaluation without re-running `SAM 2.1`).

---

## 1. Stage A0 Evidence & Boundaries (Preflight, Parity & Unit Tests)

### Supported Claims
1. **Asset, License, Environment & GPU Safety Compliance:** Physical GPUs `{1, 2, 3, 4, 6, 7}` verified (`{0, 5}` excluded); `mot-det` immutable (`310` pkgs); `S21–S35` intact; open-access `sam2.1_hiera_large.pt` (`Apache-2.0`) + frozen `S26` `YOLOX-X` (`gt_read=False`); zero heuristic `DINOv2` or Meta-gated `SAM 3 / DINOv3`.
2. **`S0 t_pos` Batched-vs-Sequential Parity (`stage_a0_parity.json`):** Across `297` object-steps (`t = 2..100` on GPU 1), `max_pred_masks_abs_diff = 0.0`, `max_obj_ptr_abs_diff = 0.0`, `max_logit_abs_diff = 9.089708e-07` (`passed = true`).
3. **`STIDCNet` Parameter Budget & Synthetic Causality Unit Test (`stage_a0_parity.json`):** `STIDCNet` has **`478,338` trainable parameters** (`[250K, 700K]`) and achieved `prefix_200_diffs = 0`, `max_lookahead = 60` (`<= 60`) on a synthetic 2-tracklet `260f -> 200f` test (`passed = true`).

### Evidence Boundaries (Stage A0)
- Both Stage A0 checks are **synthetic unit tests** verifying implementation equivalence, parameter budget, and bounded lookahead logic — **not** empirical tracking accuracy on real video.

---

## 2. Stage A1 Evidence & Boundaries (Unseen `DanceTrack val25`, Strictly Online Arms `A0/A1/A2`)

### Scope, Leakage Hygiene & Resource Accounting
- **Evaluation Split:** Unseen `DanceTrack val25` (`25` sequences, `25,508` frames), official CPU TrackEval + CLEAR (`stage_a1/official/metrics_summary.json`), single seed `seed=73`.
- **Disjoint Training & Zero `val25` Tuning:** `train40 ∩ val25 = ∅`. `M3 AmodalRefinerMLP` (`12,292` params, `335,065` samples / `24,428` occluded) trained strictly on `train40` (`m3_train40.pt`); `gt_read=False` and zero `val25` tuning.
- **Resources:** `0.686h` wall-clock (`<= 8.0h`), `2.429 GPUh` (`<= 36.0 GPUh`), `0.281 GiB` disk (`<= 25.0 GiB`), max VRAM = **`5.862 GiB`** (`<= 18.0 GiB`).

### Supported Positive Findings (`seed=73`, `val25` Combined `25,508` Frames)

| Condition | Latency | HOTA | DetA | AssA | IDF1 | MOTA | IDSW (HighOvl / AfterGap) | FP | FN | Frag | `dt0004` FPS / VRAM | Causal `200f` Diff |
| :--- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: |
| `A0_S0_PERSISTENT_SAM2` | Online 0f | 64.057 | 75.321 | 54.694 | 67.921 | 83.645 | 1025 (640 / 794) | 14092 | 21705 | 3363 | 12.14 / 2.170 GiB | 0 (`792` rows) |
| `A1_S0_RULE_CTRL` | Online 0f | 64.310 | 75.763 | 54.797 | 68.105 | 84.417 | 1102 (705 / 805) | 13185 | 20798 | 3329 | 12.12 / 2.170 GiB | 0 (`792` rows) |
| **`A2_S0_M3_ONLINE`** | **Online 0f** | **66.972** | **79.447** | **56.616** | **68.863** | **87.504** | **1413 (937 / 821)** | **9554** | **17167** | **2704** | **11.93 / 2.170 GiB** | **0 (`792` rows)** |

1. **Consistent Unseen `val25` Online Gains (`A2 > A0` & `A2 > A1` on `25/25` sequences):**
   - `A2` vs `A0`: **`+2.914` HOTA**, **`+4.125` DetA**, **`+1.922` AssA**, **`+0.942` IDF1**, **`+3.859` MOTA**, `-4,538` FP, `-4,538` FN, `-659` Frag (`dancetrack0030` `+6.441` max; `dancetrack0063` `+0.740` min; AssA wins on `24/25`).
   - `A2` vs `A1`: **`+2.661` HOTA**, **`+3.683` DetA**, **`+1.819` AssA**, **`+3.087` MOTA** (`25/25` seq wins).
2. **Comparison vs Protocol-Pinned `val25` Baselines:**
   - `A2_S0_M3_ONLINE` (`66.972`) beats CVPR 2026 **`S33_FDTA_HUNGARIAN` (`64.919`) by `+2.053` HOTA** (`+2.334` vs `S33_FDTA_ORIG` `64.638`) and Phase 1 **`B2_PAFPN_RT_3seed_mean` (`59.607`) by `+7.365` HOTA** (`+6.726` vs `s73 = 60.246`, `+12.425` vs `B0 = 54.547`, `+36.626` vs `S30 = 30.346`).
   - Even modal `A0_S0_PERSISTENT_SAM2` (`64.057`) beats `B2_PAFPN_RT_3seed_mean` by `+4.450` HOTA.
3. **Runtime, VRAM & Real-Video Causality:** On `dancetrack0004` (`1,203` frames, GPU 1 `batch=1`), `A2` runs at **`11.93 FPS` / `2.170 GiB`** (`A0: 12.14 FPS`) with **`0` diffs** across `792` rows under `200f` physical truncation.
4. **IDSW & Residual Bottleneck Diagnostic:** `IDSW` rose `1,025 (A0) -> 1,413 (A2)` on `18/25` sequences as occluded box recovery exposed swaps during crowded crossings (`937` High-Overlap, **`821 / 1,413 = 58.1%` After-Gap**, non-exclusive tags).

---

## 3. Unmet Gate, Skipped Stages & Forbidden Claims

- **Unmet Gate:** `A2 = 66.972 < 68.0` (`-1.028` short, `stage_a1.json["passed"] = false`), triggering `on_fail: STOP_AND_REPORT_VAL25_ANCHOR`. Stages B (`ST-IDC` training & `dev8` calibration), C (`A3/A4/A5` `val25`), and D (`test35`) were **`SKIPPED`**.
- **Forbidden Claims:**
  - Do NOT claim S36 passed `68.0` or reached `70+`/`73+` HOTA on `val25`.
  - Do NOT claim `ST-IDC` (`A4/A5`) or `A3` results, IDSW reductions by `M3` (`IDSW` increased), multi-seed (`seed=73` only), cross-benchmark (`SportsMOT`/`MOT17`), or `test35` submissions.

---

## 4. Exact Next Action

- **`STOP_AND_REPORT_VAL25_ANCHOR`** — Freeze `val25` anchor (`66.972` online HOTA) and preserved zero-SAM2-recompute caches (`cache/train40/`, `cache/val25/`, `m3_train32.pt`, `m3_train40.pt`) for research-side decision on issuing **`S36-rev2`** (unlocking `ST-IDC` Stage B → C targeting `70+` on cached `A2` tracklets, noting `58.1%` of `A2` IDSW are `after-gap`).
