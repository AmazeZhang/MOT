# S31 report field conventions

All HOTA/AssA/DetA/IDF1/MOTA values use official TrackEval ratios ×100; IDSW/FP/FN/Frag are counts. Aggregate COMBINED_SEQ and sports-stratum values come from official evaluator objects, never an average of video scores. Seed means and sample SD summarize three fixed seeds. Deterministic shared controls retain source seed0 once and are not independent seed repetitions.

`status` describes official result coverage. MOT17 PARTIAL means all plain rollout files exist but official scoring was not reached; FAILED means Hybrid calibration failed/cancelled. Missing metrics stay blank, never zero. `official_evaluation_status` and `rollout_status` distinguish these stages; num_frames is the planned scope denominator. `source_artifact_id` resolves through artifacts.json, while source_locator selects the exact official bundle object.

`coverage.json` includes optional Hybrid-OCC and hidden-test stages whose gates were not triggered. Curve wide/long tables contain only sampled recorded observations; no per-epoch validation observations are fabricated. Case files are post-result video-descriptive excerpts, not same-state association-event evidence. Original report is retained under the data-disk review snapshot.
