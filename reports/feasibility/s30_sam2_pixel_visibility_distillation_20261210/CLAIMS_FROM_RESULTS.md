# S30 结果与主张审阅 (`s30_sam2_pixel_visibility_distillation_20261210`)

Date: 2026-12-10. Reviewer: fresh read-only `research` subagent review; `acceptance_status: provisional` (`independent_reproduction: NOT_RUN`, `integrity_status: PASS`).

## Verdict: **`claim_supported: no`**

**None** of the three predeclared thesis promotion claims (`claim_1_sportsmot_cross_view_repair`, `claim_2_dancetrack_val25_confirmation`, `claim_3_visibility_mechanism`) nor the `TEACHER_YOLOX_SAM2_REF` Teacher-vs-Student frontier or conditional `test35` packaging is supported, because S30 stopped at the Stage A1 runtime gate (`A1_TEACHER_MASK_GATE_NOT_MET`, `0.8489 h` wall / `0.7367 GPUh`) and Stages B, C, and D were **`NOT_RUN`**.

### What Executed Outputs Actually Support

1. **Stage A0 isolated SAM 2.1 setup & GPU 1 smoke:** Isolated `sam2` environment (`/media/imc/data/mot-data/envs/sam2`, Python `3.11.15`, `torch 2.5.1+cu121`, `SAM-2 1.0` commit `2b90b9f5`, `sam2.1_hiera_small.pt`, `build_cuda=false`) completed a finite 10-frame smoke on `dancetrack0001` (`70` objects, `9.1049 s`, peak VRAM `0.7016 GiB`, `0` fallbacks), while keeping physical GPUs `0/5` excluded and the base MOT environment (`torch 2.6.0+cu124`) unchanged (`310` packages identical). CPU unit checks (`target_pooling_acceptance.json`, `student_cpu_acceptance.json`) verified exact `area_grid` pooling and 1 finite backward pass of the `356,482`-param student.
2. **Stage A1 5-video diagnostic training-set mask audit (`teacher_mask_audit.json`):** Across 5 diagnostic training sequences (`3,742` frames / `1,873` odd supervised frames / `17,719` GT object-frames / `212` single-frame image fallbacks; `2,615.87 s` total on GPU 1):
   - Unoccluded GT (`max_gt_IoU < 0.05`, `n=10,023`) mean pixel coverage: **`0.472165`** (within `[0.25, 0.90]`);
   - High-occlusion GT (`max_gt_IoU >= 0.30`, `n=2,815`) mean pixel coverage: **`0.310201`** -> contrast **`-0.161964`** (`<= -0.05`);
   - Finite masks across all frames, peak VRAM `1.1023–1.1558 GiB` (`<= 18 GiB`);
   - Object-weighted 7×7 L1 disagreement between SAM 2.1 exclusive masks and the `y2` box heuristic on GT boxes: **`0.516375`** (`0.4935–0.5368`).
   - Sole failing A1 gate: 6-card LPT mask extraction over `96` sequences (`dance=0.6799 s/f`, `sports=0.7190 s/f`) projected to `2.6251 h` unmargined × `1.15` = **`3.018869 h > 3.000 h`** (`+68 s`), triggering clean fail-closed shutdown before Stage B.

### What Results Do NOT Support

- Any closed-loop MOT / HOTA / AssA / IDF1 / MOTA / IDSW conclusion on SportsMOT (including Volleyball) or DanceTrack (`aggregate_metrics.csv` 56 rows & `per_sequence_metrics.csv` 795 rows are 100% `NOT_RUN`).
- Any speed/VRAM claim for `B2_PAFPN_RT_SAM2_DISTILL` (`efficiency_frontier.csv` contains only 3 reused historical S26 rows) or any `TEACHER_YOLOX_SAM2_REF` upper-bound claim.
- Human pixel-visibility accuracy (SAM 2.1 outputs are GT-prompted model pseudo-references, not human pixel GT) or causal proof that SAM 2.1 distillation improves validation tracking from A1 `0.5164` GT-box disagreement alone.

### Missing Evidence & Exact Next Action

- **Missing:** Stage B full 6-GPU SAM 2.1 mask + SportsMOT PAFPN feature extraction; Stage C 3-seed student training, train-tail calibration, and official TrackEval evaluations on SportsMOT `val45` and DanceTrack `val25`; Stage D1 11-sequence `val` alignment diagnostics and Stage D2 online zero-GT Teacher baseline; `independent_reproduction`.
- **Exact Next Action:** Record S30 `STOPPED_PARTIAL` with completed semantic reviews and present the Stage A1 wall-time projection finding (`3.0189 h > 3.000 h` mask cap, excluding SportsMOT PAFPN extraction) to the user/research lead to decide whether to close the route or authorize an explicitly revised `v2` protocol (e.g., `chunk` throughput optimization / revised Stage B cap). Do not launch Stage B under `v1` and do not auto-commit/push.
