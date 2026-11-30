# S14 Experiment Integrity Audit

**Date:** 2026-11-30

**Auditor:** fresh GPT-6.1-Sol reviewer, ultra reasoning

**Review independence:** same-family

**Acceptance status:** provisional

**Overall verdict:** **WARN**

**Integrity status:** **warn**

The stored tracking results are real, accessible, and numerically faithful. The reviewer found no fake ground truth, prediction-derived benchmark normalization, fabricated results, or evidence of physical GPU 0 use.

A material implementation/task mismatch limits the scientific interpretation: the runner terminates an episode whenever a participant has no detection in one frame, whereas the task specifies termination when the frozen physical track ends and resetting interrupted separated observations. Of 80 dev8 episodes terminated as `participant_missing`, **79 participants later reappear with the same frozen track ID**. Therefore this run does not fully test the task-specified missing-observation behavior.

Recommended interpretation: preserve `STOP_CURRENT_METHOD` for the measured strict-missing implementation and its failed promotion gates; mark the intended S14 mechanism **INCONCLUSIVE due to execution deviation**. No corrective rerun is automatically authorized after dev8 results were inspected. A further execution requires a revised, explicitly authorized protocol acknowledging that inspection.

## A. Ground-truth provenance — PASS

- Official tracking metrics use DanceTrack dataset GT, exported separately from constructed predictions through TrackLab/TrackEval (`scripts/run_s09_camel.py`, `scripts/run_s14_recovery.py`).
- Post-hoc identity diagnostics load GT separately in `scripts/export_s14_report.py`; the online recovery wrapper never calls that exporter.
- The auditor compared all 40 cached GT files with the corresponding DanceTrack train `gt.txt`: byte-identical.
- The first six numeric fields of all 248 evaluator GT exports matched dataset annotations; all 248 evaluator prediction exports matched the corresponding condition MOT outputs in their first seven fields.
- The `DanceTrack-val` evaluator directory is an internal layout name for the project train32/dev8 partitions of official DanceTrack train, not an official-val claim.

Evaluation classification: official metrics are `real_gt`; event/observation attribution is a post-hoc real-GT local diagnostic, not official IDSW; unit tests are synthetic engineering checks.

## B. Score normalization — PASS

- HOTA/DetA/AssA/IDF1 are read directly from TrackEval and explicitly converted from ratios to 0–100 points.
- No benchmark metric is divided by a maximum, mean, or other prediction statistic.
- Appearance L2 normalization and the two-person cosine advantage divided by two are method definitions, not metric normalization.
- Independent selection from raw COMBINED rows chooses 0.10 for both methods, matching the frozen criterion.

## C. Result existence and numeric fidelity — PASS with reporting WARN

The auditor compared **2,580 numeric cells** in the report tables with all ten authoritative raw evaluator CSVs; every value matched exactly after the declared unit conversion.

- Authoritative completed coverage before audit remediation: 10 aggregate rows and 248 per-sequence rows (7×32 train32 + 3×8 dev8).
- dev8 COMBINED for T2/SINGLE/ACCUM4: HOTA `57.57153460591103`, AssA `40.845334724019246`, IDF1 `60.11731310289389`, IDSW `832`, FP/FN/Frag `1676/4642/1385`.
- Rebuilt diagnostics match: 334 events, 1,492 observation records, 1,480 unique jointly labeled observations, 18/18 wrong observations, zero improvements and harms.
- All three case files match rebuilt records and prescribed hash selection.
- All 26 pre-remediation indexed artifact hashes/sizes and locked asset/source hashes matched.

Reporting defects found and remediated after audit:

1. metric `source_artifact_id` values were unresolved in `artifacts.json`;
2. resolved configs and source snapshots were omitted from the index;
3. the failed calibration attempt's existing partial official output had no failed metric rows;
4. full gross GPU allocation time was mislabeled from a tracking-loop-only measurement.

The post-audit exporter now includes raw evaluator artifacts, configs/snapshots, and one failed-attempt aggregate plus 32 per-sequence rows; full gross GPU time is explicitly unavailable.

## D. Executed code and output policy — WARN

- CPU tests independently pass 5/5.
- Reconstructing dev8 from current runner and frozen inputs reproduces every saved output ID, event record, and online statistic.
- **2,082,322 output rows** across all ten authoritative conditions preserve frame, box, score, other MOT fields, row count/order, and per-frame ID uniqueness.
- dev8 T2 is byte-identical to the S11 authority; both methods make zero dev8 ID changes.
- The implementation is not dead: train32 SINGLE@0.10 changes 3,394 output rows and ACCUM4@0.10 changes 1,531, from three and one swap decisions respectively.
- Maximum dev8 decision scores are about 0.0412771 (SINGLE) and 0.0321747 (ACCUM4), below 0.10.

Limitations:

- the frozen `commands.sh` points to a deliberately disabled `export-report` subcommand; `executed_commands.sh` records the actual separate exporter;
- some exporter check statuses were hard-coded, though the auditor independently verified their factual outcomes;
- frame iteration only visits frames containing output rows and separated observations do not explicitly check consecutive frame numbers. No fully empty output-frame gaps occur in audited dev8;
- case evidence is reproducible but omits some requested compact coordinate/detection-key context.

## E. Scope, protocol fidelity, lineage, resources, GPU — WARN

### Material deviation

The task says an episode ends when a physical track terminates. The runner ends on any missing participant observation. Independent inspection found 80/334 dev8 candidates ended as `participant_missing`, and 79/80 have the same physical track ID later return. Example: dancetrack0012 event 5, pair `[3,8]`, closes at frame 129 and ID 3 returns at frame 130.

This changes coverage and the scientific mechanism tested. It is not the disclosed offline-logging repair. The task-level verdict is therefore `INCONCLUSIVE`.

### Runtime lock and lineage

- Locked protocol/input/snapshot hashes match; the failed attempt exists.
- Locked versus executed runner changes are limited to offline logging initialization and calibration v1→v2 retry routing, supporting the narrow repair disclosure.
- The separate post-hoc exporter is disclosed.
- Hashes/timestamps do not independently prove externally witnessed preregistration.
- The lock lacks exact third-party dependency/evaluator versions; full start/end/exit/CPU costs are incomplete.

### Resources and GPU safety

- The GPU guard rejects GPU 0 and records `CUDA_VISIBLE_DEVICES=1`, `cuda:0 → physical_gpu_1`, and peak allocated memory.
- CPU commands explicitly clear CUDA visibility.
- No evidence of physical GPU 0 use was found, but the pre-launch occupancy output was not persisted in the evidence bundle.
- `0.4786475891` hours times only `engine.track_dataset()`; it is tracking-loop GPU time, not full gross allocation time.
- Current S14 data directory size is 336,447,264 bytes, below 15 GiB.

## Claim impact and action items

Supported: the executed strict-missing implementation selects 0.10 on train32, makes zero dev8 swaps, preserves frozen outputs, reproduces T2, and fails all promotion gates. These are negative scientific results, not integrity failures.

Unsupported without qualification: that S14 followed the task exactly, that the intended recovery hypothesis was refuted, that all protocol checks passed, or that 0.478648 h was full gross GPU usage.

Required handling:

1. record the deviation and 79 returning-track cases;
2. distinguish implementation-level `STOP_CURRENT_METHOD` from task-level `INCONCLUSIVE`;
3. repair artifact/failed-attempt indexing and resource labels;
4. do not rerun after dev8 inspection unless a newly authorized protocol acknowledges prior results.

Not independently rerun: CUDA parent tracking, TrackEval, training-data overlap audit, historical allocation reconstruction, or external preregistration verification.
