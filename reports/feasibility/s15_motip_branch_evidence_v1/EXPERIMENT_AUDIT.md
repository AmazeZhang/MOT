# S15 Experiment Integrity Audit

**Date:** 2026-12-01  
**Auditor:** fresh Codex reviewer, same-family, read-only  
**Acceptance:** provisional (not cross-family)  
**Overall verdict:** **WARN**  
**Reason code:** `dirty_runtime_source_and_development_only_scope`

The stored metrics, trackers, caches, and event artifacts are real and internally reproducible. The reviewer found no fake ground truth, score self-normalization, phantom result, metric-unit fraud, or evidence of physical GPU0 use. The scientific decision is `STOP_CURRENT_METHOD`: both C and D gates fail.

The WARN is driven by provenance and scope rather than fabricated results: the executed wrapper was untracked and its exact content was not hashed contemporaneously in run metadata; task/protocol design files remain historical `NOT_RUN` snapshots; and the evidence is one fixed official checkpoint on reused DanceTrack-train development data with known training overlap.

## A. Ground-truth provenance — PASS

- Online trigger selection reads model ID scores and prior tracker history only (`scripts/s15_motip_core.py`, `select_trigger`).
- A/B progression, SELF/PREFIX scoring, and commit use causal tracker state and current detections only (`S15BranchTracker`).
- Official evaluation reads physical dataset `gt/gt.txt` files through TrackEval (`scripts/run_s15_motip.py`, `evaluate_trackers`).
- Offline mechanism matching loads GT only after tracking and is explicitly labeled diagnostic-only (`scripts/analyze_s15_results.py`; raw `s15_d_mechanism_v1/summary.json`).
- All 40 DanceTrack train GT files contain marked class-1 rows, so the mechanism loader's lack of mark/class filtering is inert for this dataset.
- No reference derived from tracker output is presented as GT, and no GT/future frame enters online decisions.

Evaluation classifications:

- Stage A native equivalence: engineering check.
- Stage A synthetic state machine: `simulation_only` engineering evidence.
- Stage B calibration TrackEval: `real_gt`, tuning scope with training overlap.
- Stage B enumeration: model-score/self-supervised diagnostic, not a performance metric.
- Stage C dev8 TrackEval: `real_gt`, limited development evidence.
- Stage D event labels: `real_gt` offline diagnostic.
- Timing: engineering performance check on one train clip.

## B. Score normalization — PASS

- Edge evidence is the mean of raw log probabilities with a fixed `1e-8` floor.
- Decoder output is the configured softmax probability; keep/swap uses selected raw edges.
- SELF/PREFIX deltas and MIX are accumulated without per-output normalization.
- Official ratios are only converted to 0–100 points.
- No metric is divided by a prediction maximum, mean, or other self-derived denominator.

## C. Result existence and numeric fidelity — WARN

The reviewer directly verified:

- All 41 detector caches: smoke 200 frames, train32 34,231, dev8 7,565; recorded hashes matched.
- All 192 calibration trackers and 32 dev trackers: existence, hashes, row/frame coverage, MOT format, and unique per-frame IDs.
- All enumeration/dev event files: hashes, stable keys, totals, deltas, choices, and commits.
- Enumeration: 47 events, 45 scored, 7 rule disagreements, cross-table `A/A/A=37`, `B/A/B=3`, `A/B/B=3`, `A/B/A=1`, `B/B/B=1`.
- Enumeration outputs were byte-identical to the selected Hungarian@0.3 parent on 32/32 videos.
- 198 calibration and 36 dev aggregate/per-video projections agreed with TrackEval outputs.
- An independent CPU TrackEval rerun reproduced all four dev conditions exactly.
- The initial import failure is preserved separately and was not overwritten.

Verified dev8 COMBINED values:

| Condition | HOTA | AssA | IDF1 |
|---|---:|---:|---:|
| NATIVE | 71.618688 | 60.535204 | 75.231450 |
| SELF | 72.106850 | 61.366814 | 75.606676 |
| PREFIX | 72.152436 | 61.393893 | 75.554738 |
| MIX | 72.152436 | 61.393893 | 75.554738 |

WARN items:

1. Stage C runtime metadata listed untracked filenames but did not contemporaneously store their contents/hashes. Current source snapshots improve handoff but do not prove exact pre-run content.
2. `scripts/run_s15_motip.py` gained post-dev analysis/timing/report code, so the current file postdates the dev artifact; timestamps are not source provenance.
3. The versioned task/protocol remain historical design snapshots marked `NOT_RUN`. Current status must be reconciled in the report and handoff without rewriting those snapshots.

## D. Implementation reachability — WARN

Positive findings:

- Metric projection, dev gate, event GT labeling, PREFIX actual-B-mapping logic, and persistence paths are reached.
- Pure-logic tests passed 7/7.
- PREFIX masks disputed suffix rows and decodes current observations afresh.
- MIX/PREFIX equality is honestly surfaced and 8/8 tracker files are byte-identical.

Latent limitations:

1. `active_pair_limit_frames` is initialized but never incremented; reported zeros do not measure blocked frames.
2. `_finish_event(winner="A", ...)` later replaces that argument from the condition's choice. A forced fallback could therefore commit B. This did not alter the executed result: the sole `no_legal_b_mapping` event had zero valid frames and chose A; no sequence-end/participant-recycle commit selected B.
3. A/B independently mutate ordered word queues rather than enforcing one shared allocation operation. No executed result corruption was established, but the invariant is implicit rather than asserted.
4. One synthetic assertion named `trigger_output_is_a` checks uniqueness rather than direct equality to A.
5. `active_pair_limit`, third-person/newborn lost-opportunity counts, 30-frame post-decision traces, and component call counts are incomplete. These omissions cap mechanism interpretation.

These are disclosed engineering limitations. Because C/D already fail, they do not authorize a post-dev corrective rerun.

## E. Scope and resources — WARN

- Calibration: six configurations, 32 DanceTrack-train videos, 34,231 frames.
- Development: four conditions, eight videos, 7,565 frames.
- One fixed official DanceTrack checkpoint, zero optimizer steps, inference/sampling seed13 only.
- The checkpoint may have trained on every train32/dev8 sequence; four dev videos were deliberately chosen difficult diagnostic anchors.
- No independent trained seeds, official DanceTrack val/test, SportsMOT, or second benchmark.
- All GPU stages enforce `CUDA_VISIBLE_DEVICES=1` and one visible device. Current machine mapping confirms the recorded UUID is physical GPU1; GPU0 carries desktop processes only. No process-termination logic exists.
- Summed successful GPU-stage wall time is about 1.853 hours and current storage about 591 MiB, within budget. This is a lower-bound resource figure because some model build/load occurs before individual timers start; it is not exact gross allocation time.

## F. Claim impact

- “Stored dev metrics are real official TrackEval results”: **supported provisionally**.
- “MIX descriptively improves over NATIVE on this selected dev8”: **supported only within scope** (`+0.533748` HOTA, `+0.858688` AssA, `+0.323288` IDF1; 2/8 HOTA wins).
- “MIX beats the strongest control”: **unsupported**. It is byte-identical to PREFIX and loses IDF1 to SELF by `0.051938`.
- “Common-history evidence adds recoveries over SELF/PREFIX”: **unsupported**. Net recovered-minus-harmed is zero against both.
- “C promotion gate passed”: **false**; all relative-margin gates fail, with 0/8 wins over PREFIX.
- “D mechanism gate passed”: **false**.
- “MIX remains below 1.5× end-to-end time”: **supported narrowly** at `1.314×` on one 200-frame train clip with zero triggers.
- Robustness, generalization, multi-seed stability, val/test performance, cross-dataset transfer, or thesis-level contribution: **unsupported**.

## Required actions

1. Stop this implementation; do not tune further on dev8 or escalate to multi-seed/full-val.
2. Report MIX/PREFIX byte identity, two opposite-but-output-inert internal commits, and zero mechanism recovery.
3. Preserve exact dirty source contents/hashes before future runs.
4. Before reusing this branch engine, fix/test forced-A fallback semantics, explicit common allocation ordering, and the dead active-pair counter.
5. Update current progress/index/LATEST with C/D/timing and explicit zero denominators.
6. Label summed GPU wall time as a lower bound, not exact gross allocation.

## Checks not executed

- No GPU inference/tracking/timing rerun by the auditor.
- No independent rerun of all six calibration TrackEval conditions; existing trackers and official detailed exports were cross-checked.
- No re-download/re-extraction against original DanceTrack archives.
- No independent reconstruction of the checkpoint's undocumented training recipe.
- No recovery of the exact pre-timing untracked runner file.
- No historical OS/process-log reconstruction for GPU0.
- No cross-family review; this audit remains provisional.
