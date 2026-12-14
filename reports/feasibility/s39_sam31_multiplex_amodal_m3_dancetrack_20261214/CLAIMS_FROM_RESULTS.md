# `CLAIMS_FROM_RESULTS.md` — S39 (`s39_sam31_multiplex_amodal_m3_dancetrack_20261214`, Round 1 of 2)

- **Review Scope & Provenance**: Independent read-only claims review of S39 (`version: 1`, `Round 1 of 2`, status `STOPPED_AT_STAGE_A1_DIAGNOSTIC`).
- **Protocol & Lock**: `manifests/protocols/s39_sam31_multiplex_amodal_m3_dancetrack_20261214.yaml` (`sha256: e26fe5b6057b8e3d743bd128652347956b7e0ce849993d4923e44024912b83a1`), code commit `f09771c9b8dcdce1ae1d7c7edbfcc1829bde4252` (`dirty: true`, 13 `scripts/s39_*.py`), `sam3` commit `e5c4f025d249bee7882e25251e6c331f3830d101`, `sam3.1_multiplex.pt` (`3,502,755,717` bytes, `sha256: 0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`).
- **Compute Consumed**: `423.98 s` (`0.118 h` / `9.5 h` cap), `0.121 GPUh` (`45.0 GPUh` cap), `7.408 GiB` extra disk (`envs/sam31` `7.276 GiB` + `third_party/sam3` `0.128 GiB` + `RUN` `0.004 GiB`, well under `25.0 GiB` cap), physical GPU `[1]` only (GPUs `0` and `5` excluded; `mot-det` `310`, `sam2` `38`, `dfine` `59` unmodified).

---

## Executive Summary of Claim Verdicts

| Claim ID | Topic | Verdict Tag | Scope Supported |
| --- | --- | --- | --- |
| **Claim 1** | SAM 3.1 Object Multiplex 24 GiB RTX 4090 D feasibility, VRAM/throughput envelope, and 256d `obj_ptr` + 22-dim M3 telemetry extraction | **`SUPPORTED`** *(single-sequence envelope)* | `dancetrack0004` (1,203 frames, max 7 tracked objects/frame) on physical GPU 1 |
| **Claim 2** | Stage A1 smoke gate failure (`M31_A0 = 59.504 < 62.0`), strict stop adherence, and FP-driven `DetA` deficit vs S36-rev2 `A0` (`57.997`) | **`SUPPORTED`** | `dancetrack0004` (`4,854` predictions vs `4,586` GT; `FP = 528`) |
| **Claim 3a** | Cross-foundation-model zero-shot M3 plug-in (`SAM 2.1 -> SAM 3.1`) diagnostic gain on cached rollouts (`+1.775 HOTA`, `+3.737 DetA`) | **`PARTIALLY_SUPPORTED_SINGLE_SEQ_DIAGNOSTIC`** | Post-fail CPU-only diagnostic on 1 sequence (`dancetrack0004`); **NOT** a benchmark claim |
| **Claim 3b** | Full `train40` fitting, `val25` 7-arm 3-seed benchmark, `M31_A2_INDOMAIN`, `ST-IDC` (`M31_A3/A4/A5`), `test35` CodaBench, and downstream causality parity | **`NOT_RUN / NOT_CLAIMED`** | Stages B, C, and D were skipped per `on_fail: STOP_AFTER_A1_AND_EXPORT_DIAGNOSTIC_REPORT` |

---

## Claim 1 — Technical Feasibility & Runtime/VRAM Envelope on 24 GiB RTX 4090 D (`SUPPORTED`)

### Evidence Summary
- **Runtime Configuration (`scripts/s39_sam31_engine.py`, `runtime_lock.json`)**: Official Meta `Sam3MultiplexVideoPredictor` (`Sam3MultiplexTrackingWithInteractivity`) executed in `bfloat16` with `text_prompt="person"`, `max_num_objects=128`, `multiplex_count=16`, `use_rope_real=True`, `use_fa3=False` (Ada `sm89` fallback to PyTorch SDPA), and `batched_grounding_batch_size=4` / `postprocess_batch_size=4` (reduced from H100 default `16` to fit 24 GiB GPUs without changing per-frame model math).
- **Stage A0 Unit & API Lock (`stage_a0_unit_tests.json`)**: Passed on `a0_unit_g1_r3` (after 2 failed initialization attempts `a0_unit_g1_r1`/`r2` preserved in `run_manifest.json`). On 30 frames of `dancetrack0004`: `109` rows, `4.169 FPS`, `20.315 GiB` peak VRAM, `22`-dim features all finite, `109/109` real 256d `obj_ptr` extracted (`0` zero-padded), synthetic `ST-IDC` 2-cycle test passed (`max_lookahead_verified = 59`).
- **Stage A1 Full-Sequence Envelope (`stage_a1.json`)**: On full `dancetrack0004` (`1,203` frames, run `a1_smoke_dt0004_g1_r2` after `r1` failed):
  - **Peak VRAM**: **`21.622 GiB`** (`<= 22.0 GiB` gate **PASS**; `24,564 MiB` card total).
  - **Speed & 6-GPU Projection**: `279.541 s` elapsed -> **`4.303 FPS`** -> projected 6-GPU `train40 + val25` (`67,304` frames) runtime **`0.724 h`** (`<= 4.0 h` gate **PASS**).
  - **Feature & Pointer Telemetry**: `4,854` rows, `22`-dim M3 feature tensor `all_finite = true`, `non_finite_events = 0`, **`4,854/4,854` real 256d `obj_ptr` extracted** (`obj_ptr_zero_padded_count = 0`), `num_obj_dropped_total = 0`, `yolox_matched_fraction = 0.9256`, `nu_mean = 0.9858` (`nu_p10 = 0.9900`), `ell_mean = 8.5880`, `miou_mean = 0.0278`.

### Caveat / Boundary on Claim 1
- `dancetrack0004` reached `max_obj_tracked_frame = 7`, already consuming **`21.622 GiB`** out of the `22.0 GiB` protocol ceiling (`0.378 GiB` margin). Denser DanceTrack sequences (up to 15–30+ dancers) could approach or exceed `22.0 GiB` if activation memory scales with active multiplex buckets/objects; therefore, VRAM safety on dense `val25`/`train40` sequences is **not yet empirically verified**.

---

## Claim 2 — Stage A1 Smoke Gate Failure, Strict Gate Adherence, and FP Diagnosis (`SUPPORTED`)

### Gate Evaluation (`stage_a1.json`, `stage_a1/official/metrics_summary.json`)
- Stage A1 required all three conditions: `peak_vram_gib <= 22.0` (`21.622` PASS), `projected_6gpu_train40_val25_hours <= 4.0` (`0.724` PASS), and `dancetrack0004_M31_A0_HOTA >= 62.0` (**`59.504` FAIL**).
- **Strict Protocol Adherence**: Upon gate failure (`-2.496 HOTA` below `62.0`), the runner obeyed `on_fail: STOP_AFTER_A1_AND_EXPORT_DIAGNOSTIC_REPORT`. Stages B, C, and D were strictly `SKIPPED`, `val25_7arm_aggregate.csv` explicitly marks all 7 arms `SKIPPED`, and zero `test35` GT reads or CodaBench packages occurred.

### Comparison vs. S36-rev2 Historical Anchor on `dancetrack0004` (1,203 frames, `4,586` GT boxes)

| Condition | Source | Det Rows (vs 4,586 GT) | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | Frag |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S36 A0_S0_PERSISTENT_SAM2` | `s36_rev2` (`s73`) | 4,455 (-131) | 57.997 | 78.687 | 42.912 | 57.604 | 87.418 | 22 | 212 | 343 | 63 |
| `S39 M31_A0_NATIVE_SAM31` | `stage_a1` | 4,854 (+268) | **59.504** | 75.667 | **46.960** | **63.072** | 82.338 | 22 | 528 | 260 | 117 |
| *Delta (`M31_A0 - S36 A0`)* | — | *+399* | ***+1.507*** | *-3.019* | ***+4.048*** | ***+5.468*** | *-5.081* | *0* | *+316* | *-83* | *+54* |
| `S36 A2_S0_M3_ONLINE` | `s36_rev2` (`s73`) | 4,455 (-131) | 60.026 | **82.968** | 43.503 | 57.914 | **91.539** | 25 | 116 | 247 | 42 |

### Mechanism of Failure Below `62.0`
1. **Association Improved, Detection Precision Degraded**: Native SAM 3.1 outperforms SAM 2.1 `A0` on `dancetrack0004` by **`+4.048 AssA`**, **`+5.468 IDF1`**, **`-83 FN`**, and **`+1.507 HOTA`**, confirming stronger temporal identity propagation.
2. **Open-Vocabulary `"person"` Over-Detection (`FP = 528`)**: Using `text_prompt="person"` at `default_output_prob_thresh=0.5` produces **`4,854` predicted boxes vs `4,586` GT boxes** (`+268` net surplus predictions; `FP - FN = 528 - 260 = +268`), inflating `FP` from `212` (S36 YOLOX-X-prompted SAM 2.1) to `528` (`+316 FP`) and pulling `DetA` down by `-3.019` (`78.687 -> 75.667`) and `MOTA` down by `-5.081`. (Also note `yolox_matched_fraction = 0.9256`, leaving ~`7.44%` / ~361 SAM 3.1 boxes unmatched to YOLOX-X detections.)

---

## Claim 3 — Post-Fail CPU Cache Diagnostic & Unexecuted Scope

### 3a. Single-Sequence Zero-Shot M3 Feasibility Signal (`PARTIALLY_SUPPORTED_SINGLE_SEQ_DIAGNOSTIC`)
Reusing the cached `stage_a1/cache/dancetrack0004.npz` on CPU (`0` extra GPUh, `stage_a1/diag_official/metrics_summary.json`):

| Condition (`dancetrack0004`) | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | Frag | CLEAR `high_ov` / `after_gap` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M31_A0_NATIVE_SAM31` | 59.504 | 75.667 | 46.960 | 63.072 | 82.338 | 22 | 528 | 260 | 117 | 20 / 12 |
| `M31_A1_RULE_CTRL` | 59.754 | 76.100 | 47.067 | 63.220 | 82.861 | 30 | 512 | 244 | 111 | 25 / 16 |
| `M31_A2_M3_ZERO_SHOT_SAM2` | **61.279** | **79.404** | **47.369** | **64.513** | **87.048** | **22** | **420** | **152** | **65** | **17 / 12** |
| *Delta (`A2_ZS - A0`)* | ***+1.775*** | ***+3.737*** | *+0.410* | *+1.441* | ***+4.710*** | *0* | *-108* | *-108* | *-52* | *-3 / 0* |

- **What IS Strictly Supported**: On this single sequence (`dancetrack0004`), plugging the frozen SAM 2.1-trained 12K `M3` MLP (`m3_train40.pt`, zero SAM 3.1 retraining) onto SAM 3.1's modal boxes recovers **108 modal-box mismatches** (`FP: 528 -> 420`, `FN: 260 -> 152`, `Frag: 117 -> 65`, `DetA: +3.737`, `HOTA: +1.775`), clearly outperforming the analytic rule control `M31_A1_RULE_CTRL` (`+0.250 HOTA`, which also increased `IDSW` `22 -> 30`) and exceeding `S36 A2_S0_M3_ONLINE` (`60.026`) by `+1.254 HOTA` on `dancetrack0004`.
- **What Is NOT Supported by 3a**:
  - This is a **1-video (`N=1`) diagnostic feasibility signal**, **not** a dataset-level generalization or SOTA claim.
  - Even with `M3`, `FP = 420` remains high (`+304` above S36 `A2` `FP = 116`) because `M3` only refines box geometry of existing tracks (`4,854` rows preserved) and does not filter out open-vocabulary `"person"` background/extra false-positive masklets.

### 3b. Unexecuted Claims (`NOT_RUN / NOT_CLAIMED`)
The following protocol claims were **not executed** and carry **zero empirical evidence** in S39 Round 1:
- **Stage B**: Full `train40` (40 seqs, 41,796 frames) SAM 3.1 telemetry caching, `motion_train32 -> motion_dev8` calibration, and 3-seed (`{13, 37, 73}`) `train40` fitting of `M31_A2_M3_INDOMAIN` and `ST-IDC` (`M31_A4/A5`). (`learning_curves.csv` is header-only.)
- **Stage C**: Full 25-sequence unseen `val25` (25,508 frames) 7-arm × 3-seed evaluation (`val25_7arm_aggregate.csv` shows all 7 arms `SKIPPED`; `val25_7arm_per_sequence.csv` and `val25_7arm_seed_summary.csv` are header-only), Stage C promotion gate (`>= 72.00` HOTA & `>= +1.00` over `M31_A0`), and `dancetrack0004` `200f / 260f->200f` causality truncation check (`causality_checks.json` fields are `null`).
- **Stage D**: Blind `test35` (35 seqs, 38,551 frames) rollout and CodaBench ZIP packaging (`test35_packaging_verification.json` status `SKIPPED`, `auto_upload_executed: false`).

---

## Explicit Non-Claims & Mandatory Boundary Disclosures

1. **License Separation**: S39 uses `Meta_SAM_License_User_Approved_Gated_Weights` (`facebook/sam3.1`). It is strictly separated from Phase 1 (`B2_PAFPN_RT`) and Phase 2A (`SAM 2.1 + 12K M3 + ST-IDC`, 100% Apache 2.0, DanceTrack `73.5` / SportsMOT `78.63`).
2. **SAM 3.1 Native Streaming Causality (`hotstart_delay=15`)**: `runtime_lock.json` confirms SAM 3.1 Multiplex ran with `hotstart_delay = 15` and `masklet_confirmation_enable = true` (plus `recondition_every_nth_frame = 16`). Thus, native SAM 3.1 track confirmation uses up to a **15-frame lookahead buffer** and cannot be claimed as a 0-frame-lookahead strictly online tracker (even when downstream `M3` is 0-frame online).
3. **Diagnostic Non-Substitution**: The `M31_A2_M3_ZERO_SHOT_SAM2` (`61.279`) CPU cache score does **not** override or retroactively pass the Stage A1 `M31_A0 >= 62.0` gate (`59.504 < 62.0`).
4. **No Cross-Split / Cross-Method Overreach**: No claim is permitted regarding `val25`, `test35`, `80–84+` HOTA ceiling, multi-seed variance, or `ST-IDC` gains on SAM 3.1 from Round 1 outputs.

---

## Concrete Recommendation for S39 rev2 (`Round 2 of 2`)

Given the strict **1–2 round stop/pivot boundary** (`Round 1 of 2` complete; `0.121 GPUh` spent out of `45.0 GPUh`), proceed to **S39-rev2 (`Round 2 of 2`)** only after updating the versioned protocol (`manifests/protocols/...`) to address the two concrete root causes surfaced in Round 1:

1. **Fix the Open-Vocabulary FP Bottleneck Before Full `train40`/`val25` Rollout**:
   - Why `M31_A0` scored `59.504` (`FP=528`) on `dt0004` is now quantified: `text_prompt="person"` at `default_output_prob_thresh=0.5` generates `4,854` boxes vs `4,586` GT (`+268` surplus). Note also that `dancetrack0004` is an inherently lower-HOTA sequence (`S36 A0 = 57.997`, `S36 A2 = 60.026` — ~6–7 points below S36 `val25` mean `64.06`/`66.97`).
   - **Action for rev2 Stage A1**: Do **not** blindly lower the Stage A1 gate just to pass. Instead, test on `motion_dev8` or `dancetrack0004` (at `<= 0.5 GPUh` cost) either:
     - **(a)** calibrated SAM 3.1 `default_output_prob_thresh` / `masklet_confirmation` / YOLOX-X detection-prior gating on `motion_dev8` (or `dt0004` for A0 sanity + `dev8` for threshold calibration, with **zero `val25` peeking**) to eliminate the `+316` extra background FPs, **OR**
     - **(b)** replace the single-video `62.0` heuristic gate with a principled multi-sequence `motion_dev8` gate anchored directly against `S36 A0` (`M31_A0 >= S36_A0 + delta`) alongside a dense-sequence VRAM stress test (`max_obj_tracked >= 15–20`) to verify the `21.622 GiB` peak VRAM does not OOM on crowded `val25` sequences.
2. **Hard Pivot Criterion After Round 2**:
   - Execute `Round 2 of 2` strictly under the revised protocol; if calibrated `M31_A0` + `M31_A2_INDOMAIN` fails the `val25` promotion gate (`>= 72.00` and `>= M31_A0 + 1.00`) or hits a >22 GiB OOM wall in dense DanceTrack scenes, **terminate the SAM 3.1 route cleanly** and lock the 100% Apache 2.0 Phase 2A (`SAM 2.1 + M3 + ST-IDC`) system as the complete thesis method.
