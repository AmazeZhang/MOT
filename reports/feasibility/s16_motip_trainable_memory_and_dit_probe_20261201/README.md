# S16 MOTIP trainable-memory and interaction-DiT/FM probe (partial: A+B1)

This page preserves the A+B1 handoff. B2 subsequently completed and has a separate report. [B2 report](b2/README.md)

## One-page result

- Status at this handoff was **PARTIAL**. It covers the Stage A hardware probes and the B1 benchmark completed on 2026-12-02.
- GPU safety: physical GPUs 0 and 5 were excluded. Three six-GPU engineering attempts and two GPU1 B1 attempts all passed pre/post mapping checks with **0 new Xid/PCIe/modeset errors**.
- Official DanceTrack val (25 sequences, 25,508 frames):
  - `VAL_HUNGARIAN_030`: HOTA `64.520341157913`, DetA `75.529789924622`, AssA `55.372500419617`, IDF1 `69.753933841686`, MOTA `85.550837671221`, IDSW `2752`.
  - `VAL_OFFICIAL_OBJMAX_020`: HOTA `64.485025405884`, DetA `75.480413436890`, AssA `55.348539352417`, IDF1 `69.462958012587`, MOTA `85.554835041839`, IDSW `2795`.
- Exact CLEAR event replay for `VAL_HUNGARIAN_030`: `2752` IDSW = `1107` after unmatched gaps + `1645` consecutive-frame switches; `1752` switches have same-frame GT-neighbor IoU >= 0.30. There are `4256` total reacquisitions after unmatched gaps.
- Decision: **CONTINUE_TO_PREDECLARED_B2**. These are baseline/error-structure results, not evidence for the proposed S16 method.

## Design and evidence

The frozen protocol is [`protocol_snapshot.yaml`](protocol_snapshot.yaml). Full-precision official metrics are in [`aggregate_metrics.csv`](aggregate_metrics.csv) and [`per_sequence_metrics.csv`](per_sequence_metrics.csv). The complete B1 taxonomy and definitions are in [`diagnostics.json`](diagnostics.json); raw event census remains on the data disk and is hash-locked in the report.

Stage A locked Stage C to symmetric frozen-DETR one-epoch arms because 100-step projections for full fine-tuning and frozen DETR were `51.495h` and `49.527h` for two 10-epoch arms, both above budget. This preserves fairness but may leave both arms underfit; it cannot be used to dismiss a mechanism without that caveat.

## Validation, limitations, and next action

[`checks.json`](checks.json) records 2 aggregate rows, 50 per-sequence rows, official detailed-CSV cross-checks, exact CLEAR-IDSW event-count equality, shared-cache compatibility, and all GPU postflights. GPU5 is only application-quarantined, not physically isolated. Official weight training overlap is based on the upstream train recipe and lacks cryptographic dataset attestation.

Exact next action: implement and execute B2 on frozen train32/dev8 samples, comparing constant velocity, deterministic interaction DiT, and interaction flow matching with no GT sample selection.
