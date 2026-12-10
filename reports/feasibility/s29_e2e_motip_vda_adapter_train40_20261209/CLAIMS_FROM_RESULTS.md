# S29 结果与主张审阅

Date: 2026-12-10. Reviewer: gpt-5.6-sol ultra, fresh same-family agent; acceptance_status: provisional. No independent reproduction.

## S29 result-to-claim verdict

**claim_supported: no**

The intended gated thesis claim is not supported. S29 only supports a narrow descriptive statement: on seed 13 and the primary Hungarian policy, VDA produced a small positive aggregate delta over BASE.

- Primary: VDA `62.551039` vs BASE `62.253267` HOTA (`+0.297773`), AssA `+0.303870`, DetA `+0.255185`; VDA vs same-policy ZERO `+2.918619` HOTA.
- Failed required gates: HOTA `<65.5`, VDA−BASE HOTA `<+1.0`, and AssA `<+1.5`.
- Secondary reversal: VDA `62.042159` vs BASE `62.850833`, or `−0.808674` HOTA and `−1.512015` AssA under object-max.
- Primary identity collateral worsened: IDSW `2928→2993`, high-overlap IDSW `1854→1959`, after-gap IDSW `1248→1285`; results span `13/0/12` videos with worst HOTA delta `−14.501590`.
- Controls are matched for shared initialization, shared-parameter LR schedule, four epochs, 6,788 synchronized updates per rank, and 40,728 clip exposures including 12 DDP-padding exposures. They are not capacity/objective matched: VDA adds 478,785 trainable parameters at LR `2e-4` plus auxiliary losses.
- Native MOTIP supervision remains, but visibility is a GT-geometry proxy plus synthetic cut-paste; separation uses GT identities. Full end-to-end training also changes detector features/outputs, so independent-rollout cases cannot isolate an appearance/visibility mechanism.
- FPS does not support “faster than BASE”: VDA’s adapter costs `2.929 ms/frame`, while separate-run CPU preprocessing differs by `5.845 ms/frame`; decode is excluded and no repeated-profile uncertainty is available.
- The exact-field evidence fallback verified value presence only. Integrity audit remains pending; this judgment is same-family and provisional.

```json
{
  "claim_supported": "no",
  "what_results_support": [
    "A functional zero-initialized encoder-RoI residual bundle was trained and evaluated end-to-end with step-0 identity and finite gradients.",
    "At seed 13 on previously exposed DanceTrack val25 under hungarian@0.30 and det/newborn 0.50/0.50, VDA achieved 62.55103945732117 HOTA versus BASE 62.25326657295227, a descriptive +0.2977728843688965 HOTA and +0.30387043952941895 AssA.",
    "VDA exceeded same-policy ZERO_FT by +2.91861891746521 HOTA and satisfied the DetA non-regression gate."
  ],
  "what_results_dont_support": [
    "The predeclared thesis-level promotion claim: VDA missed the 65.5 absolute HOTA, +1.0 HOTA over BASE, and +1.5 AssA over BASE gates.",
    "Policy-robust improvement: object-max reversed to -0.8086740970611572 HOTA and -1.5120148658752441 AssA versus BASE.",
    "Reduced identity switching or the proposed occlusion mechanism: primary IDSW, high-overlap IDSW, and after-gap IDSW all increased.",
    "Generalization beyond one seed and repeatedly consulted val25, or causal attribution to the residual, visibility loss, or separation loss.",
    "A speed advantage over BASE because CPU preprocessing variance exceeds the measured adapter overhead."
  ],
  "missing_evidence": [
    "Pending independent integrity-audit verdict.",
    "No multi-seed, hidden-test, or second-benchmark evidence.",
    "No component ablation or same-detector/same-state counterfactual separating adapter, visibility, separation, and detector-training effects.",
    "No human-visibility validation of the geometric and synthetic proxy targets.",
    "No repeated profiling or uncertainty estimate; exact transformed-tensor equality between arms is not hashed, although clip schedules, seeds, updates, and exposures match."
  ],
  "suggested_claim_revision": "On seed 13 DanceTrack val25 at the frozen Hungarian operating point, the joint VDA bundle yielded a small descriptive +0.298 HOTA/+0.304 AssA over matched full fine-tuning and +2.919 HOTA over same-policy ZERO_FT, but failed the predeclared absolute and BASE-relative gates, reversed under object-max, and did not reduce identity-switch collateral. Treat S29 as a stopped negative/plateau route, not as evidence of a robust VDA improvement or mechanism.",
  "next_experiments_needed": "None are authorized under the S29 stop rule. Multi-seed/hidden-benchmark confirmation and causal ablations would be required for any future revival, but this verdict does not authorize them.",
  "confidence": "high",
  "exact_next_action": "Review and reconcile the pending integrity audit against the existing S29 artifacts, then record NO_PROMOTION/STOP; do not trigger S30, multi-seed, test35, SportsMOT, commit, or upload.",
  "review_independence": "same-family",
  "acceptance_status": "provisional",
  "integrity_status": "pending"
}
```

## 完整性审阅后补记

随后完成的[完整性审阅](EXPERIMENT_AUDIT.md)为`WARN`，同家族暂定。原回复中“integrity pending”描述的是结论审阅时的状态；现已附上完整性结果。主张判断仍为`no`，停止S29，不自动扩大实验。
