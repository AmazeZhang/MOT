# Claims From Results: S39-rev2 (`s39_rev2_sam31_multiplex_val25_and_test35_20261214`)

**Verification Basis:** Direct read-only audit of `reports/feasibility/s39_rev2_sam31_multiplex_amodal_m3_val25_test35_20261214/{README.md, dev8_prob_thresh_calibration.csv, dev8_per_seq_calibration.csv, dense_vram_stress.json, metrics.json, run_manifest.json, runtime_lock.json}`, `manifests/protocols/s39_rev2_sam31_multiplex_val25_and_test35_20261214.yaml`, `scripts/s39r2_stage_a1.py`, `scripts/s39r2_sam31_engine.py`, and `/media/imc/data/mot-data/runs/s39_rev2_sam31_multiplex_val25_and_test35_20261214/{stage_a0.json, stage_a1.json}`.

- **Run Status:** `STOPPED_AT_STAGE_A1_DIAGNOSTIC` (`stage_a0`: `PASS`, `stage_a1`: `GATE_FAIL`, `stage_b`/`stage_c`/`stage_d`: `SKIPPED_STAGE_A1_GATE_FAIL`).
- **Provenance & Code State:** Protocol SHA-256 `6003a692657afa30340f44f7363982c78b3972582b2f3e6daa43920d6f2c56e8`; Git commit `f8b9a504b458a61513a31ac7fc5a339531ac31c2` (`dirty: true`, 12 `scripts/s39r2_*.py` files); `sam3.1_multiplex.pt` SHA-256 `0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6` (`3,502,755,717` bytes); `third_party/sam3` commit `e5c4f025d249bee7882e25251e6c331f3830d101`.
- **License & Causality Disclosure:** `Meta_SAM_License_User_Approved_Gated_Weights`. `SAM 3.1 Object Multiplex` natively uses `hotstart_delay=15` and `recondition_every_nth_frame=16` (a 15-frame streaming confirmation buffer). Downstream `12K M3` (`AmodalRefinerMLP`) is strictly `0`-frame online; `ST-IDC` (`<=60`-frame causal) was not executed on rollouts because Stages B–D were skipped.
- **Resources & Safety:** Wall time `9,995.31s` (`2.776h` / `9.5h` limit), GPU compute `5.490` GPU-hours (`/ 45.0h` limit), extra disk `0.215 GiB`, physical GPUs `[1, 2, 3, 4, 6, 7]` (GPUs `0` and `5` excluded); `gt_read: false` recorded on all rollout metadata.

---

## 1. Permitted Claims (Supported by Executed Stage A0 + A1 Runs)

### 1.1 Stage A0 Asset, Environment, and Threshold-Synchronization Verification (`PASS`)
- All four conda environments (`mot-det` 310 pkgs, `sam2` 38 pkgs, `dfine` 59 pkgs, `sam31` 70 pkgs), frozen checkpoints, and `100` `gt_read=false` YOLOX caches passed read-only integrity verification.
- Source inspection confirmed that upstream `Sam3MultiplexTracking.propagate_in_video` accepts `output_prob_thresh` without forwarding it to `super` or using it in the tracking body, where the effective gates are `predictor.model.score_threshold_detection` (upstream default `0.4`) and `predictor.model.new_det_thresh` (upstream default `0.65`). S39-rev2 explicitly synchronized `default_output_prob_thresh = th`, `score_threshold_detection = th`, and `new_det_thresh = max(0.65, th)` across `th in {0.50, 0.60, 0.70}`.
- Across both the stress test and `motion_dev8` rollouts, real 256-dim demuxed `obj_ptr` vectors were extracted with `obj_ptr_zero_padded_count = 0` and `non_finite_events = 0`.

### 1.2 Hardware & VRAM Feasibility of `SAM 3.1 Object Multiplex` with Lossless Old-Frame CPU State Offload
- With `batched_grounding_batch_size = 2`, `postprocess_batch_size = 2`, `offload_output_to_cpu_for_eval = True`, `offload_video_to_cpu = True`, and `_offload_old_frames` moving non-current-window (`frame_idx < fidx - 10`) memory/mask tensors (`maskmem_features`, `maskmem_pos_enc`, `pred_masks*`, `image_features`, `image_pos_enc`, `mask_inputs_per_obj`) to CPU, `SAM 3.1 Object Multiplex` (`max_num_objects = 128`, `multiplex_count = 16`, `text_prompt = "person"`) is hardware-feasible within a `22.0 GiB` single-GPU ceiling:
  - **Dense-Crowd Stress Test (`dancetrack0020`, `583` frames, `40` concurrent GT dancers, GPU 1, `bs=2`, `prob_thresh=0.50`):** Completed with `locked_safe_batch_size = 2`, peak VRAM = **`12.284556 GiB`** (`12.285 GiB`), `1.430683 FPS`, `max_obj_tracked_frame = 68`, `obj_ptr_found_count = 20,345`, `obj_ptr_zero_padded_count = 0`, `num_obj_dropped_total = 0`, `non_finite_events = 0`, and `0` OOM/fail attempts in the final stress summary.
  - **`motion_dev8` Peak VRAM (`7,565` frames × 3 thresholds, `bs=2`):** Maximum peak VRAM across all `motion_dev8` sequences was **`14.101250 GiB`** (`14.101 GiB`) at `prob_thresh = 0.60` (on `1,203`-frame `dancetrack0044`, where `max_obj_tracked_frame = 128` and `num_obj_dropped_total = 154`), `14.097883 GiB` (`14.098 GiB`) at `prob_thresh = 0.50` (also on `dancetrack0044`, `max_obj_tracked_frame = 128`, `num_obj_dropped_total = 61`), and `12.784698 GiB` (`12.785 GiB`) at `prob_thresh = 0.70` (`dancetrack0044`, `max_obj_tracked_frame = 107`, `num_obj_dropped_total = 0`).
  - **Projected 6-GPU Throughput:** Using winning `th_070` mean sequence throughput (`2.295765 FPS`), the conservative 6-GPU runtime projection for `train40 + val25` (`41,796 + 25,508 = 67,304` frames) is **`1.357249h`** (`1.357h`), satisfying the `<= 4.0h` gate.
  - **Execution Caveat:** Initial worker attempts (`a1_stress_bs2_0020_g1_r1`, `a1_stress_bs1_0020_g1_r1`, `a1_th_050_g4_r1`, `a1_th_060_g4_r1`) failed and were retried (`_r2`, `_r3`) before producing the clean completed rollouts recorded in `run_manifest.json` and `dense_vram_stress.json`.

### 1.3 Closed-Loop `motion_dev8` Calibration (`{0.50, 0.60, 0.70}`) and Stage A1 Promotion Gate Failure
Aggregate TrackEval + CLEAR metrics on `motion_dev8` (`8` sequences, `7,565` frames; `dev8_prob_thresh_calibration.csv`):

| `prob_thresh` (`tag`) | Arm | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | Frag | Peak VRAM (GiB) | Mean Seq FPS |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.50` (`th_050`) | `M31_A0_NATIVE_SAM31` | `31.870565` | `37.151134` | `27.864286` | `32.177960` | `-5.633855` | `2217` | `51838` | `31613` | `8163` | `14.097883` | `2.207424` |
| `0.50` (`th_050`) | `M31_A2_M3_ZERO_SHOT_SAM2` | `35.395747` | `43.415251` | `29.187709` | `35.831008` | `13.156759` | `4118` | `43268` | `23043` | `7197` | `14.097883` | `2.207424` |
| `0.60` (`th_060`) | `M31_A0_NATIVE_SAM31` | `30.715042` | `36.174470` | `26.674947` | `29.976328` | `-9.979161` | `2352` | `53990` | `32850` | `7951` | `14.101250` | `2.155746` |
| `0.60` (`th_060`) | `M31_A2_M3_ZERO_SHOT_SAM2` | `33.989361` | `42.214775` | `27.744117` | `33.254426` | `9.331804` | `4539` | `45066` | `23926` | `7203` | `14.101250` | `2.155746` |
| `0.70` (`th_070`) | `M31_A0_NATIVE_SAM31` | `31.992519` | `36.517760` | `28.483903` | `31.849522` | `1.495703` | `2043` | `43177` | `34666` | `6663` | `12.784698` | `2.295765` |
| `0.70` (`th_070`) | `M31_A2_M3_ZERO_SHOT_SAM2` | `35.061350` | `41.912785` | `29.634717` | `34.452782` | `16.281335` | `3784` | `36311` | `27800` | `5949` | `12.784698` | `2.295765` |

- **Winning Threshold Selection (`th = 0.70`):** Under the pre-registered selection rule (highest `M31_A0` HOTA, then AssA, then lowest FP), `prob_thresh = 0.70` won with `M31_A0` HOTA = **`31.992519`** (`31.993`) vs `31.870565` (`th_050`) and `30.715042` (`th_060`), while also achieving the highest `AssA` (`28.483903`), lowest `FP` (`43,177`), lowest `IDSW` (`2,043`), lowest `Frag` (`6,663`), and positive `MOTA` (`1.495703`), at the cost of higher `FN` (`34,666` vs `31,613` at `0.50` and `32,850` at `0.60`). Because `new_det_thresh = max(0.65, th)` held birth threshold at `0.65` for both `0.50` and `0.60`, raising `score_threshold_detection` alone from `0.50` to `0.60` did not curb FP (`51,838 -> 53,990`), whereas raising both `score_threshold_detection` and `new_det_thresh` to `0.70` reduced `FP` by `8,661` (`-16.7%`) relative to `th_050` and eliminated `max_num_objects=128` object drops on `dt0044`.
- **Stage A1 Gate Failure (`GATE_FAIL`):** Winning `M31_A0_NATIVE_SAM31` (`31.992519` HOTA) fell **`-24.834481`** (`-24.834`) below the `S36_A0_dev8` SAM 2.1 anchor (`56.827`) and **`-25.834481`** (`-25.834`) below the `57.827` Stage A1 promotion gate (`S36_A0_dev8 + 1.00`).
- **Severe Crowd FP/FN/Fragmentation Failure vs Clean Sparse Sequence (`dev8_per_seq_calibration.csv`):**

| Sequence | Frames | Arm (`th_070`) | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | Frag |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dancetrack0012` | 1203 | `M31_A0` | `35.515577` | `37.840617` | `33.880189` | `38.088762` | `0.652241` | `355` | `7234` | `5358` | `830` |
| `dancetrack0012` | 1203 | `M31_A2_ZS` | `38.811293` | `43.201301` | `35.286185` | `40.422334` | `15.699816` | `770` | `6046` | `4170` | `892` |
| `dancetrack0020` | 583 | `M31_A0` | `23.526412` | `20.474634` | `27.149671` | `27.159164` | `4.020026` | `190` | `4262` | `14911` | `877` |
| `dancetrack0020` | 583 | `M31_A2_ZS` | `26.613894` | `23.566037` | `30.132475` | `29.549816` | `9.665907` | `269` | `3653` | `14302` | `900` |
| `dancetrack0024` | 763 | `M31_A0` | `86.768675` | `86.401320` | `87.140656` | `95.807197` | `91.555851` | `2` | `221` | `158` | `116` |
| `dancetrack0024` | 763 | `M31_A2_ZS` | `91.419721` | `91.230410` | `91.610289` | `97.281831` | `94.481383` | `2` | `155` | `92` | `86` |
| `dancetrack0033` | 803 | `M31_A0` | `36.517087` | `50.099605` | `26.655665` | `44.588262` | `33.381433` | `186` | `2469` | `1500` | `596` |
| `dancetrack0033` | 803 | `M31_A2_ZS` | `40.237191` | `56.306672` | `28.784040` | `48.010117` | `46.400513` | `266` | `2023` | `1054` | `448` |
| `dancetrack0037` | 1203 | `M31_A0` | `30.155119` | `53.829813` | `16.934706` | `31.124959` | `31.679711` | `174` | `3592` | `1908` | `817` |
| `dancetrack0037` | 1203 | `M31_A2_ZS` | `32.872686` | `59.897095` | `18.075709` | `33.169345` | `46.237207` | `299` | `2925` | `1241` | `623` |
| `dancetrack0044` | 1203 | `M31_A0` | `21.259393` | `33.703989` | `13.693152` | `21.374095` | `-22.346703` | `570` | `10185` | `5626` | `1814` |
| `dancetrack0044` | 1203 | `M31_A2_ZS` | `24.668822` | `41.063592` | `14.937225` | `24.954527` | `3.069684` | `1017` | `8260` | `3701` | `1656` |
| `dancetrack0053` | 1204 | `M31_A0` | `18.465237` | `32.889664` | `10.447545` | `13.390447` | `-46.808868` | `299` | `6788` | `1654` | `592` |
| `dancetrack0053` | 1204 | `M31_A2_ZS` | `19.771783` | `36.726546` | `10.700060` | `14.188476` | `-29.929459` | `470` | `6200` | `1066` | `489` |
| `dancetrack0086` | 603 | `M31_A0` | `26.775777` | `32.485446` | `22.198901` | `26.346001` | `-28.938500` | `267` | `8426` | `3551` | `1021` |
| `dancetrack0086` | 603 | `M31_A2_ZS` | `30.510250` | `38.925582` | `23.991203` | `29.932543` | `-4.401853` | `691` | `7049` | `2174` | `855` |

- On uncrowded 6-dancer `dancetrack0024` (`max_obj_tracked_frame = 6` across all thresholds), `M31_A0` reached **`86.768675`** HOTA (`IDF1 = 95.807197`, `MOTA = 91.555851`, `IDSW = 2`, `FP = 221`, `FN = 158`) identically at `0.50`, `0.60`, and `0.70`, and `M31_A2_ZS` reached **`91.419721`** HOTA (`IDF1 = 97.281831`, `MOTA = 94.481383`).
- Conversely, on the 7 dense/occluded `motion_dev8` sequences at `th_070`, `M31_A0` ranged from `18.465237` (`dancetrack0053`, `FP = 6,788`, `MOTA = -46.808868`) to `36.517087` (`dancetrack0033`), with `dancetrack0044` generating `10,185` FPs (`1,814` Frags, `570` IDSW; `12,364` FPs at `th_050` and `12,416` FPs at `th_060`) and `dancetrack0020` suffering `14,911` FNs alongside `4,262` FPs (`11,100` FPs and `10,929` FNs at `th_050`).

### 1.4 Consistent Zero-Shot Transfer Gain of SAM2-Trained `12K M3` on `SAM 3.1`
- Plugging the frozen SAM 2.1-trained `12K M3` (`m3_train40.pt`, sha256 `804b3dd847cb893170ebfdcd266e30b962fb093e6249e999c332425e10ad3776`) zero-shot onto `SAM 3.1` rollouts (`M31_A2_M3_ZERO_SHOT_SAM2` vs `M31_A0_NATIVE_SAM31`) yielded positive gains at all three thresholds and on all `8/8` `motion_dev8` sequences (`24/24` threshold-sequence pairs positive in HOTA, DetA, AssA, IDF1, and MOTA):
  - `th_050`: **`+3.525183`** HOTA (`31.870565 -> 35.395747`), `+6.264117` DetA, `+1.323423` AssA, `+3.653048` IDF1, `+18.790614` MOTA (`-8,570` FP, `-8,570` FN, `-966` Frag, `+1,901` IDSW).
  - `th_060`: **`+3.274319`** HOTA (`30.715042 -> 33.989361`), `+6.040305` DetA, `+1.069170` AssA, `+3.278098` IDF1, `+19.310966` MOTA (`-8,924` FP, `-8,924` FN, `-748` Frag, `+2,187` IDSW).
  - `th_070`: **`+3.068832`** HOTA (`31.992519 -> 35.061350`), `+5.395025` DetA, `+1.150814` AssA, `+2.603261` IDF1, `+14.785632` MOTA (`-6,866` FP, `-6,866` FN, `-714` Frag, `+1,741` IDSW).
- **Mechanism & Collateral Trade-Off:** Because `M3` refines boxes without altering track count or identity linking, every FP reduction equals the FN reduction (`|ΔFP| = |ΔFN| = 8,570` at `0.50`, `8,924` at `0.60`, `6,866` at `0.70`), proving that amodal box refinement moves occluded modal boxes above the IoU matching threshold. However, matching more fragmented upstream tracklets also exposes upstream ID switches (`IDSW` rises from `2,043` to `3,784` at `th_070`), and absolute `M31_A2_ZS` (`35.061350` at `th_070`, `35.395747` at `th_050`) remains far below the `S36` SAM 2.1 anchors (`56.827` for `S36_A0`, `61.926651` for `S36_A2` on `motion_dev8`).

---

## 2. Explicitly Non-Permitted / Unexecuted Claims

Per `gates.stage_a1_dense_and_dev8_gate.on_fail: STOP_AFTER_A1_AND_EXPORT_DIAGNOSTIC_REPORT` in the frozen protocol and `metrics.json`:
- **Stage B (`SKIPPED_STAGE_A1_GATE_FAIL`):** No `motion_train32` caching, no `train40` 3-seed training of `M31_A2_M3_INDOMAIN` (`12K M3`), and no `478K ST-IDC` training or `dev8` calibration were executed.
- **Stage C (`SKIPPED_STAGE_A1_GATE_FAIL`):** Zero `DanceTrack val25` (`25` sequences, `25,508` frames) rollouts or evaluations exist for any of the 7 planned arms (`M31_A0`, `M31_A1_RULE_CTRL`, `M31_A2_M3_ZERO_SHOT_SAM2`, `M31_A2_M3_INDOMAIN`, `M31_A3_KIN_LINK_CTRL`, `M31_A4_ST_IDC_LINK`, `M31_A5_ST_IDC_SPLIT_LINK`), and no `200f` vs `260f->200f` causality truncation parity check or `dancetrack0004` `batch=1` latency benchmark was run.
- **Stage D (`SKIPPED_STAGE_A1_GATE_FAIL`, `auto_upload_executed: false`):** Zero `DanceTrack test35` rollouts or CodaBench submission ZIPs were generated.
- **Prohibited Inferences:**
  1. No claims may be made about `DanceTrack val25` or `test35` performance of `SAM 3.1`.
  2. No claims may be made about in-domain `M31_A2_M3_INDOMAIN`, `M31_A1_RULE_CTRL`, `M31_A3_KIN_LINK_CTRL`, or `M31_A4/A5` (`ST-IDC`) on `SAM 3.1`.
  3. `motion_dev8` (`M31_A0 = 31.993`) must not be extrapolated to claim that `SAM 3.1` fails under *box-conditioned / detector-prompted* initialization; S39-rev2 tested only open-vocabulary `text_prompt = "person"` multiplex propagation.

---

## 3. Concise Thesis & Research Next-Step Recommendation

1. **Terminate Open-Vocabulary Text-Prompted `SAM 3.1` Scaling Cleanly (`Round 2 of 2` Complete):** Per the protocol's two-round boundary (`ROUND_2_OF_2_FINAL_SAM31_FOUNDATION_SCALING_AND_AMODAL_M3_PLUGIN`), do not perform additional threshold or heuristic tuning on text-prompted `SAM 3.1` (`"person"`). The Stage A1 gate failure (`31.993` vs `57.827`, `-24.834` below `S36_A0_dev8`) is structural: open-vocabulary `"person"` grounding with periodic `recondition_every_nth_frame=16` cannot suppress duplicate/part-level births in dense crowds (`43,177`–`53,990` FP; `128`-object cap saturation on `dt0044`) while simultaneously suffering high missed-target rates under occlusion (`34,666` FN at `th_070`), unlike clean 6-dancer `dancetrack0024` (`86.769 -> 91.420` HOTA).
2. **Thesis Positioning:** Keep the frozen Apache-2.0 **Phase 1 (`B2_PAFPN_RT`, `61.80` test35) + Phase 2A (`SAM 2.1 + 12K M3 + 478K ST-IDC`, DanceTrack `test35 = 73.5`, SportsMOT `val45 = 78.63`)** pipeline as the primary thesis contribution. Present S39/S39-rev2 as a rigorous **Foundation-Model Scaling & Transfer Boundary** study proving three concrete points: (i) lossless old-frame CPU state offload renders `SAM 3.1 Object Multiplex` memory-feasible on 40-dancer crowds (`12.285 GiB`), (ii) replacing detector-coupled birth control with open-vocabulary text prompting degrades dense-crowd MOT by `-24.834` HOTA on `motion_dev8`, and (iii) the `12K M3` amodal refiner trained solely on `SAM 2.1` transfers zero-shot across foundation backbones (`+3.069` to `+3.525` HOTA on `SAM 3.1`).
3. **Only Viable Future `SAM 3.1` Direction (Post-Thesis or Optional Extension):** If `SAM 3.1` is ever revisited, replace free text-prompted `"person"` reconditioning with **detector-coupled / box-conditioned initialization and mask-IoU birth deduplication** (e.g., driving `SAM 3.1` masks from calibrated YOLOX-X / D-FINE person detections) rather than scanning text-prompt probability thresholds.
