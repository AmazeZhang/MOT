# S25 结果与主张边界 (`CLAIMS_FROM_RESULTS`)

- **Run ID**: `s25_deim_vda_motip_e2e_20261208`
- **Authoritative Status**: `DETECTOR_GATE_NOT_MET`（Stop at Stage B; `STOP_CURRENT_METHOD` for S25 DEIM E2E route as configured）
- **Ended At**: `2026-12-08T22:34:34.038747+08:00` (`failure: null`, `4.464609` wall h, `20.455978` GPU h)

## 1. 可成立的实证结论

1. **12-Epoch COCO-to-DanceTrack DEIM Fine-Tuning Converged Cleanly Without Engineering Failures**
   - `s25_stage_b_v1` completed `12` epochs across `6` ranks (`125,424` finite optimizer steps, `0` NaN/Inf events, fixed epoch-12 EMA weights) exclusively on `train40` (`41,796` frames).
   - Pure detection single-card speed on physical GPU `1` (`dancetrack0004`, `1,183` frames, `gt_read: false`) measured `22.665376 FPS` (`44.120160 ms/frame`, `peak_bytes = 245,648,896`).
2. **Primary Stage B Static Detector Gate Failed (`DetA = 78.582407 < 79.5`)**
   - Across all three prespecified `val25` thresholds (`25` sequences, `25,508` frames), best static `DetA` fell ~`0.92` points below the `79.5` hard-stop floor (and ~`1.92` points below the `80.5` target):
     - `@0.30`: `DetA 75.027110`, `DetRe 87.612149`, `DetPr 80.941557`, `LocA 90.230866` (`TP 214790 / FP 28913 / FN 10358`)
     - `@0.45`: `DetA 78.540298`, `DetRe 85.988375`, `DetPr 86.748174`, `LocA 90.431078` (`TP 210182 / FP 12994 / FN 14966`)
     - `@0.60`: `DetA 78.582407`, `DetRe 83.460494`, `DetPr 89.839708`, `LocA 90.894433` (`TP 203348 / FP 5813 / FN 21800`)
   - Diagnostic takeaway (`@0.60`): precision reached `89.84%` and `LocA 90.89%`, whereas recall dropped to `83.46%` (`21,800` FN vs `5,813` FP); even at `@0.45`, `DetA 78.540` did not clear `79.5`.
3. **Pure-Motion Control Diagnostic (`DEIM_OCSORT_BYTE` @ `0.60`) Confirms Stage B Stop Discipline**
   - On `val25 COMBINED_SEQ` (`25,508` frames), [aggregate_metrics.csv](aggregate_metrics.csv) records `HOTA = 52.294147`, `DetA = 73.446923`, `AssA = 37.396947`, `IDF1 = 52.647739`, `MOTA = 84.066037`, `IDSW = 2058`, `FP = 3139`, `FN = 30678`, `Frag = 4277`, `high_overlap_idsw = 1297`, `after_gap_idsw = 1738` (see [diagnostics.json](diagnostics.json)).
   - Per protocol, Stage C did not run because upstream detector recall/DetA from the `12`-epoch DEIM run was insufficient to justify spending association compute.

## 2. 不成立 / 禁止提出的主张

- **No Stage C / Association Claim**: `E2E_BASE` and `E2E_OUR` never trained or evaluated beyond Stage A `64.93s` wiring smoke (`E2E_BASE 17,970,240` vs `E2E_OUR 18,251,137` params). No claim may be made about E2E MOTIP, VDA temporal attention, or occlusion invariance in S25.
- **No `test35` / `SportsMOT` Claim**: Neither benchmark was evaluated in S25.
- **No Unconditional Out-of-Sample Claim for `0.60`**: `@0.60` was chosen from `{0.30, 0.45, 0.60}` on `val25` static `DetA` before running `DEIM_OCSORT_BYTE`.
- **Verification Scope Disclosure**: Audited deterministically against local artifacts and `verify_s25_report.py`; independent reproduction (`hands_off_independent_reproduction`) is `NOT_RUN` (see [EXPERIMENT_AUDIT.md](EXPERIMENT_AUDIT.md)).

## 3. Exact Next Action Routing

Per `DETECTOR_GATE_NOT_MET`, S25 terminates cleanly after Stage B + backups without modifying protocol thresholds post hoc. Any future E2E/DEIM follow-up must either pivot back to the verified frozen-YOLOX / strong-detector MOT track or explicitly freeze a new protocol addressing `12`-epoch DEIM detector recall (`FN = 21,800 @ 0.60`) before re-attempting Stage C.
