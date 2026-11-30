# S14 · Online identity recovery after crossings

**Status:** COMPLETED
**Decision:** **INCONCLUSIVE** for the task-specified mechanism. The executed strict-missing implementation made zero dev8 swaps and its measured promotion decision is **STOP_CURRENT_METHOD**, but it terminates episodes on one missing detection rather than only when the frozen physical track ends. Preserve this run as a negative result for the executed implementation; it is not a faithful falsification of the intended mechanism. No rerun is authorized after dev8 inspection without a revised protocol.

## Result

| condition | HOTA | AssA | IDF1 | IDSW | Frag | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| T2 | 57.571535 | 40.845335 | 60.117313 | 832 | 1385 | 1676 | 4642 |
| SINGLE@0.10 | 57.571535 | 40.845335 | 60.117313 | 832 | 1385 | 1676 | 4642 |
| ACCUM4@0.10 | 57.571535 | 40.845335 | 60.117313 | 832 | 1385 | 1676 | 4642 |

All three dev8 outputs are metric-identical because SINGLE and ACCUM4 each made `0/40` swap decisions at the separately calibrated threshold `0.10`. T2 reconstruction is byte-identical to the S11 authority over all 8 sequences and 78,133 rows.

## Frozen train32 calibration

| method | threshold | HOTA | AssA | IDF1 |
|---|---:|---:|---:|---:|
| SINGLE | 0.00 | 79.438728 | 70.808839 | 84.568463 |
| SINGLE | 0.05 | 80.890169 | 73.221801 | 85.968937 |
| SINGLE | 0.10 | 80.973738 | 73.373337 | 86.050919 |
| ACCUM4 | 0.00 | 79.643574 | 71.084249 | 84.632018 |
| ACCUM4 | 0.05 | 80.973738 | 73.373337 | 86.050919 |
| ACCUM4 | 0.10 | 81.107524 | 73.616982 | 86.208116 |

Both methods selected `0.10` by the frozen rule: official COMBINED AssA, then HOTA, then larger threshold. No dev8 result was used for threshold choice.

## Coverage and attribution

- dev8: `334` unique candidates; `40` reached the shared four-frame decision; `0` ACCUM4 swaps.
- Post-hoc GT labeling: `40/40` decided events labelable; `1480` jointly labeled observations.
- Wrong identity observations: SINGLE `18`, ACCUM4 `18`; strict collateral gate = `False`.
- The mechanism only covers two-person crossings where both frozen physical tracks survive and produce four valid separated observations; it misses unilateral replacements and long occlusions.
- **Material deviation:** `80/334` dev8 candidates terminated on `participant_missing`; in `79/80`, the same frozen track ID later reappeared. The task called for ending when the physical track terminates and resetting interrupted separated observations. This reduces coverage and forces the overall task-level conclusion to `INCONCLUSIVE`.

## Gate

Failed gates: `HOTA_at_least_59_1, AssA_at_least_42_85, HOTA_above_both, AssA_above_both, IDF1_above_both, HOTA_video_wins_vs_T2_at_least_5, HOTA_video_wins_vs_SINGLE_at_least_5, paired_wrong_identity_less_than_SINGLE`. Full-precision gate inputs are in `aggregate_metrics.csv`, `per_sequence_metrics.csv`, and `diagnostics.json`.

## Execution and integrity notes

- GPU: one train32 T2 replay on `CUDA_VISIBLE_DEVICES=1` (`cuda:0 -> physical GPU 1`), `0.478648` **tracking-loop GPU hours**, `847.13 MiB` peak allocated VRAM. Full gross allocation time (including initialization/model setup/evaluation) was not measured. GPU 0 was excluded by the runtime guard; the pre-launch allocation check was observed in the console but not persisted as an independently auditable artifact.
- One allowed technical repair: `train32_calibration_v1` failed after its first TrackEval result because TrackLab's offline logging flag was uninitialized. The preserved v1 was not inspected for selection; v2 only initializes the offline shim. See `technical_repair.json`.
- Tests: 5 causal wrapper tests passed; all TrackEval tables cover expected sequences; dev T2 byte equality passed; metric export/source comparison and hashes are recorded in `checks.json`. A fresh same-family integrity audit independently verified the numbers and returned `WARN` for the coverage deviation and handoff indexing gaps.
- No training, optimizer steps, or learning curves. GT was used only for train32 official threshold selection and post-hoc dev8 diagnostics.

## Exact next step

Do not rerun or micro-tune S14 on the already-inspected dev8. If the research side still wants the task-specified missing-observation behavior, it requires a newly authorized protocol that explicitly acknowledges prior dev8 inspection; otherwise design a Route C hypothesis around the observed evidence-margin bottleneck.
