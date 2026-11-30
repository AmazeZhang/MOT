# S14 Result-to-Claim Verdict

**Verdict:** `INCONCLUSIVE` for the task-specified mechanism

**Executed implementation verdict:** `NO / STOP_CURRENT_METHOD`

**Confidence:** high

**Integrity status:** warn

**Review independence:** same-family

**Acceptance status:** provisional

## What the results support

- The executed strict-missing implementation fails every frozen promotion gate.
- Both methods selected threshold 0.10 on train32 under the stated AssA→HOTA→larger-threshold rule.
- On dev8, both made zero swaps across 40 decisions from 334 candidates. T2, SINGLE, and ACCUM4 are identical: HOTA `57.57153460591103`, AssA `40.845334724019246`, IDF1 `60.11731310289389`.
- ACCUM4 wins `0/8` videos against either control. In 1,480 jointly labeled observations, SINGLE and ACCUM4 each have 18 wrong identities, with zero improvements and zero harms.
- On train32, calibrated ACCUM4 exceeds calibrated SINGLE by `0.13378641675518566` HOTA points but remains below T2 by `0.07343762327766967`; this is calibration-scope evidence, not independent validation.

## What the results do not support

- They do not support superior identity recovery, improved dev8 tracking, promotion, or multi-seed/full-val escalation.
- They do not adequately test the intended task mechanism: the runner terminates whenever a participant is absent in one frame, while the task requires physical-track termination and reset on interrupted observations.
- The 79/80 returning-ID finding prevents treating this run as a refutation of the intended missing-observation behavior.
- Zero action does not show that four-observation evidence is intrinsically uninformative; it shows that this implementation and calibration produced no dev8 action.
- This is reused motion_dev8 from DanceTrack train, not independent official full-val/test generalization.

## Missing evidence

- A task-compliant lifecycle policy distinguishing temporary missing observations from actual track termination, with explicit causal/consecutive-frame checks.
- Independent seeds and full-benchmark evidence remain deferred because this implementation failed promotion and the current run is deviated.
- Complete gross allocation/CPU costs and dependency/evaluator locks are unavailable or incomplete.

## Revised claim

On seed13 motion_dev8, the executed strict-missing S14 wrapper selected threshold 0.10 on train32, made no identity exchanges, and reproduced T2 exactly, failing all promotion gates. Its event termination behavior materially differed from the task, so the intended missing-observation recovery hypothesis remains inconclusive.

## Routing

- Preserve `STOP_CURRENT_METHOD` for the measured strict-missing implementation.
- Do not promote, tune more dev8 thresholds, or automatically run supplementary experiments.
- Prefer Route C new-hypothesis design under the declared stopping rule.
- A corrected S14 run is not currently authorized after dev8 inspection. It would require a revised, explicitly authorized protocol acknowledging prior results and freezing lifecycle semantics, controls, immutable attempts, and a bounded stop rule.

The deterministic `evidence_check.py` helper was unavailable. The separate integrity audit independently verified numerical fidelity; this does not remove the implementation deviation or upgrade the semantic verdict beyond provisional.
