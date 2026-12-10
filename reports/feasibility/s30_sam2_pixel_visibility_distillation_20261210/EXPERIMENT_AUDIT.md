# S30 实验完整性审阅 (`s30_sam2_pixel_visibility_distillation_20261210`)

Date: 2026-12-10. Auditor: fresh read-only `research` subagent review; `acceptance_status: provisional` (`independent_reproduction: NOT_RUN`).

## Audit Verdict: **PASS** (`STOPPED_PARTIAL` at Stage A1 `A1_TEACHER_MASK_GATE_NOT_MET`)

S30 cleanly halted fail-closed at the predeclared Stage A1 runtime projection gate (`projected_mask_stage_b_hours = 3.018869 > 3.000 h`), exported a truthful partial Stage E report (`STOPPED_PARTIAL`) with zero fabricated downstream MOT metrics, kept physical GPUs `0` and `5` strictly excluded, and preserved the base MOT environment unchanged.

| Check | Status | Verified Evidence |
| --- | --- | --- |
| A. GT provenance & leak boundary | **PASS** | `preflight.json` and `s30_prepare.py` enforce `train ∩ val = ∅` and `test35_gt_read: false`. Stage A0/A1 touched strictly the 5 `diagnostic_train` sequences (`2` DanceTrack + `3` SportsMOT); zero `val` or `test` masks or GTs were read. Two A1 sequences (`dancetrack0001`, `v_-6Os86HzwCs_c001`) include `train` calibration tails inside 150-frame propagation chunks, which is explicitly disclosed in `README.md`, `run_manifest.json`, and `s30_report.py` (`calibration` never ran in Stage C). |
| B. Units, pooling math, & gate arithmetic | **PASS** | `area_grid` (`s30_masks.py` L41–53) and all 4 `target_pooling_acceptance.json` identities verified. Direct recomputation from the 5 `a1_masks/*/*/summary.json` files matches `teacher_mask_audit.json` exactly: `unoccluded mean_coverage = 0.472165` (`n=10,023`, `[0.25, 0.90]` PASS), `high_occlusion mean_coverage = 0.310201` (`n=2,815`), `occluded_minus_unoccluded = -0.161964` (`<= -0.05` PASS), `mean_y2_l1_disagreement = 0.516375`, max VRAM `1.155794 GiB` (`<= 18 GiB` PASS), and 6-card LPT projection `max_load = 9450.37 s * 1.15 / 3600 = 3.018869 h` (`<= 3.0 h` **FAIL**). |
| C. Raw evidence, code locks, & GPU 0/5 safety | **PASS** | All 6 guarded runs (`s30_a0_smoke_v1` + 5 `s30_a1_*_v1`) bound strictly physical GPU `1` via UUID (`PCI_BUS_ID`), with GPUs `0` and `5` excluded. `repair1_install_prerequisites.json` preserved (`0` GPU attempts prior to repair). `base_mot_environment_before.json == base_mot_environment_after.json` across `310` packages. `aggregate_metrics.csv` (`56` rows) and `per_sequence_metrics.csv` (`795` rows) record `status = NOT_RUN` with `0` filled metric cells. Pre-review snapshot matches report & repo hashes cleanly (`s30_alignment.py` unexecuted Stage D edit accurately reflected in `dirty_source_record.json`). |
| D. Execution path & engineering caveats | **PASS** | Executed `A0` → `A1` → fail-closed stop (`pipeline_failure_v1.json`) → Stage E export (`execution_terminal.json`). Stages B–D did not run. Caveats disclosed: `SAM2_BUILD_CUDA=0` (`fill_hole_area=0`), `212 / 17,719` (`1.196%`) single-frame `SAM2ImagePredictor` fallbacks, untouched base env `torch 2.6.0+cu124` vs illustrative `2.2.2`, and `mask_gate` projection excluding SportsMOT PAFPN feature extraction. |
| E. Scope, freezing, & claims discipline | **PASS** | Execution stopped automatically on `projected_stage_b_le_3h = False` after `0.8489 h` wall / `0.7367 GPUh` (`11.30 GB` disk) without relaxing gates, starting Stage B, or touching GPUs `2,3,4,6,7,0,5`. No MOT/HOTA or Teacher-frontier claims are made. |

## Unexecuted Checks & Limitations

1. **No independent reproduction (`NOT_RUN`):** Verification was strictly read-only code, log, hash, and numerical audit; no SAM 2.1 extraction, student training, or TrackEval scoring was re-executed.
2. **Stage B–D GPU runtime paths untested at runtime:** `s30_features.py`, `s30_student.py` (GPU training), `s30_scoring.py`, `s30_teacher.py`, and `s30_test.py` never ran on GPU (`student_cpu_acceptance.json` checked 1 CPU forward/backward step only).
3. **Human pixel segmentation GT not evaluated:** `teacher_mask_audit.json` verifies box-coverage contrast and `y2` L1 disagreement only, not human pixel-mask accuracy.
