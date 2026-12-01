# S15 Result-to-Claim Verdict

**Verdict:** `NOT SUPPORTED` for the proposed claim (`MIX` common-history + self-history branching improves association over `PREFIX`/`SELF`) — **`STOP_CURRENT_METHOD`**

**Confidence:** high (for gate failure and `STOP_CURRENT_METHOD` routing)

**Integrity status:** `WARN` (`dirty_runtime_source_and_development_only_scope`, see [EXPERIMENT_AUDIT.md](EXPERIMENT_AUDIT.md))

**Review independence:** same-family (`EXPERIMENT_AUDIT` by `gpt-5.6-sol` ultra; claim synthesis reconciled directly against raw S15 evaluator/mechanism/timing JSONs and audit)

**Acceptance status:** provisional

## What the results support

- With frozen official DanceTrack MOTIP weights (`0` optimizer steps, `0` new trainable parameters), calibration on `motion_train32` (`34,231` frames) selected `Hungarian@0.3` (`AssA = 83.151895`, `HOTA = 87.327576`) under the pre-specified AssA -> HOTA rule.
- On `motion_train32` native closed-loop enumeration (`32/32` byte-identical to `Hungarian@0.3`), `47` events triggered (`45` scored, `7` rule disagreements: `A/A/A=37`, `B/A/B=3`, `A/B/B=3`, `A/B/A=1`, `B/B/B=1`), passing Stage B's testability resource gate.
- On `motion_dev8` (`7,565` frames, `8` videos), `MIX` achieves `HOTA = 72.152436`, `AssA = 61.393893`, `IDF1 = 75.554738` (`+0.533748` HOTA, `+0.858688` AssA, `+0.323288` IDF1 vs `NATIVE` `71.618688 / 60.535204 / 75.231450`, winning `2/8` videos on HOTA with `6` ties: `dancetrack0037` `+4.377955` and `dancetrack0044` `+0.299942`).
- Synchronized 200-frame timing on `dancetrack0027` (`frames 1..200`, `0` triggers across 3 measured repetitions after warmup) gives a median `MIX / NATIVE` end-to-end ratio of `1.314x` (`14.175s` vs `10.787s`), passing `<= 1.5x`.

## What the results do not support

- **Strongest-control superiority (Gate C failed):** `MIX` is **byte-identical to `PREFIX` on all `8/8` `motion_dev8` tracker files** (`+0.0` HOTA, `+0.0` AssA, `0/8` HOTA wins vs `PREFIX`) and is `-0.051938` IDF1 below `SELF` (`75.554738` vs `75.606676`). All relative margin gates (`+0.5` HOTA, `+0.75` AssA, `+0.5` IDF1) and `>= 5/8` sequence-win gates fail (`metric_and_sequence_gate_pass = false`).
- **Common-history mechanism benefit (Gate D failed):** Across `26` `MIX` decision events on `dev8`, `15` lacked distinct stable pre-trigger GT anchors and `8` lacked both-visible decision frames, leaving only `6` fully GT-labelable events (`12` detections). On those `6` events, `A` and `B` produced identical final mappings, giving `net_recovered_minus_harmed = 0` (`12` unchanged / `12` labelable) relative to both `SELF` and `PREFIX` (`mechanism_gate_pass = false`).
- **Generalization, multi-seed robustness, or thesis contribution:** Evidence comes from one official checkpoint with potential DanceTrack `train` overlap, reused `motion_dev8` (`train` subset including 4 difficult anchor videos), and single inference seed `13`. It does not support claims on held-out DanceTrack `val`/`test`, SportsMOT, or multi-seed confirmation.
- **Causal claim from absolute HOTA vs CAMEL:** Reaching `~72` HOTA on `motion_dev8` reflects switching backbone/detector to frozen DanceTrack-trained MOTIP (Deformable DETR + official weights), not an incremental branch gain.

## Disclosed audit limitations & missing evidence

- Contemporaneous hashes/contents of untracked runner files were not stored before Stage C ran (`source_snapshot/` reflects export time), and task/protocol manifests remain historical `NOT_RUN` snapshots requiring handoff reconciliation.
- Code audit noted three latent implementation caveats (`active_pair_limit_frames` counter not incremented; `_finish_event(winner="A")` overridden by rule choice — did not affect the sole `no_legal_b_mapping` event which chose `A`; implicit shared A/B word queue order without explicit invariant assertion) and incomplete 30-frame/lost-opportunity breakdowns.
- Summed GPU wall time (`6670.81s`, `~1.853h`) is a lower bound because pre-timer model setup/loading is excluded.
- Independent cross-family reproduction (`evidence_check.py` unavailable) and `val`/`test`/multi-seed runs were not executed.

## Routing

- **`STOP_CURRENT_METHOD`:** Terminate this S15 finite-branching / `MIX` implementation now.
- Do not tune thresholds/weights on `motion_dev8` and do not launch seed `13/37/73`, full `val`/`test`, or SportsMOT runs for this implementation.
- Any future Route C work must formulate a distinct testable hypothesis rather than re-tuning `SELF`/`PREFIX`/`MIX` weights, and any reuse of `S15BranchTracker` must fix and unit-test `active_pair_limit_frames`, forced-`A` fallback semantics, and explicit A/B word allocation.
