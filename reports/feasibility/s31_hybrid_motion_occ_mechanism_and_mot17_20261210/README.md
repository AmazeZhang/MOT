# S31 · partial execution, Stage E evidence handoff

Execution `PARTIAL / STOPPED_PARTIAL` at 2026-12-11 02:38 +08, and **formally archived (`NO_PROMOTION`) by user decision without rerunning MOT17**. Tracks1/2 completed; both prespecified primary gates failed. MOT17 stopped during Hybrid train-tail calibration on `Nonfinite Hybrid-OC Kalman prediction`; no official MOT17 score exists. No promotion or test35 package was triggered. Fresh read-only semantic reviews (`EXPERIMENT_AUDIT.md`: `WARN` — Tracks 1/2 verified, MOT17 incomplete/unscored; `CLAIMS_FROM_RESULTS.md`: `PARTIALLY_SUPPORTED_PRIMARY_GATES_FAILED / NO_PROMOTION`) are complete, preserving the earlier initial quota failure traces.

Original execution cost: **3.853813 h / 14.168567 GPUh / 14.537 GiB** reported additional data-disk usage. The3.853813h receipt is elapsed execution at the original stop. The original eight-hour wall window ran from2026-12-10 22:46:47 to2026-12-11 06:46:47 +08 and is expired; it is not eight additional hours available on continuation. Time after stop is not extra training compute. All55 archived CUDA launches use allowed physical1/2/3/4/6/7 UUIDs, excluding0/5. No detector retraining or SAM2 extraction occurred.

[Full-precision aggregates](aggregate_metrics.csv) · [Per-video metrics](per_sequence_metrics.csv) · [Seed summaries](seed_summary.csv) · [Coverage](coverage.json) · [Deterministic checks](post_execution_checks.json) · [Integrity review](EXPERIMENT_AUDIT.md) · [Claim review](CLAIMS_FROM_RESULTS.md)

| Scope / condition | HOTA mean ± sample SD | AssA | DetA | IDF1 | IDSW | FP | FN | ΔHOTA vs Y2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dance_val / B0_HYBRID_MOTION | 55.791080 (shared control) | 38.921914 | 80.300832 | 54.566938 | 2254.000 | 4149.000 | 16898.000 | -3.816247 |
| dance_val / B0_KALMAN_MATCHED | 54.269892 (shared control) | 37.227306 | 79.432160 | 54.171959 | 2558.000 | 4263.000 | 16827.000 | -5.337435 |
| dance_val / B0_OCSORT_USEBYTE | 54.546791 (shared control) | 37.665862 | 79.341197 | 54.349467 | 2068.000 | 6664.000 | 14354.000 | -5.060536 |
| dance_val / B1_HYBRID_PAFPN_RT | 58.697263 ± 0.149070 | 43.118891 | 80.213346 | 58.510022 | 2144.333 | 4447.000 | 16604.000 | -0.910064 |
| dance_val / B1_PAFPN_RT | 57.063538 ± 0.115009 | 40.758151 | 80.185588 | 56.880439 | 2319.000 | 4363.333 | 16679.000 | -2.543789 |
| dance_val / B2_HYBRID_PAFPN_RT | 60.270590 ± 0.722408 | 45.305418 | 80.489779 | 60.274493 | 2137.000 | 4262.333 | 16853.667 | +0.663263 |
| dance_val / B2_PAFPN_RT_SAM2_DISTILL | 59.120544 ± 0.141227 | 43.737015 | 80.231138 | 59.108900 | 2211.000 | 4273.667 | 16739.333 | -0.486783 |
| dance_val / B2_PAFPN_RT_SAM2_OCC_ONLY | 58.582030 ± 1.386983 | 42.995725 | 80.154568 | 58.807755 | 2153.333 | 4292.667 | 16722.667 | -1.025297 |
| dance_val / B2_PAFPN_RT_Y2 | 59.607327 ± 0.583293 | 44.344836 | 80.435441 | 59.715888 | 2104.667 | 4275.667 | 16722.000 | +0.000000 |
| sports_val / B0_HYBRID_MOTION | 41.380492 (shared control) | 50.788414 | 33.723557 | 37.495330 | 1818.000 | 416017.000 | 32935.000 | -18.194623 |
| sports_val / B0_KALMAN_MATCHED | 39.917436 (shared control) | 47.446764 | 33.593398 | 35.956962 | 2197.000 | 416380.000 | 33417.000 | -19.657678 |
| sports_val / B0_OCSORT_USEBYTE | 38.185519 (shared control) | 51.047981 | 28.569284 | 33.260525 | 1692.000 | 561425.000 | 27706.000 | -21.389596 |
| sports_val / B1_HYBRID_PAFPN_RT | 58.368603 ± 0.624663 | 51.452019 | 66.281309 | 59.233960 | 1776.000 | 62732.667 | 32670.667 | -1.206511 |
| sports_val / B1_PAFPN_RT | 58.171159 ± 0.444944 | 49.197717 | 68.852488 | 58.973652 | 1899.667 | 48361.333 | 32751.000 | -1.403956 |
| sports_val / B2_HYBRID_PAFPN_RT | 58.754385 ± 0.575670 | 52.884817 | 65.331058 | 59.334560 | 1662.000 | 68430.333 | 32777.000 | -0.820730 |
| sports_val / B2_PAFPN_RT_SAM2_DISTILL | 58.943510 ± 0.292880 | 48.800519 | 71.281280 | 58.902817 | 2080.333 | 36536.667 | 33643.333 | -0.631605 |
| sports_val / B2_PAFPN_RT_SAM2_OCC_ONLY | 59.112386 ± 0.394202 | 50.910991 | 68.704456 | 59.979129 | 1781.333 | 49992.000 | 32801.000 | -0.462729 |
| sports_val / B2_PAFPN_RT_Y2 | 59.575115 ± 0.500236 | 51.707512 | 68.705475 | 60.666739 | 1725.667 | 50017.000 | 32794.333 | +0.000000 |

All ratios are0–100 points; deltas are percentage points. These are official TrackEval aggregates, followed by seed means; video descriptive statistics never replace them. Historical B0/B1/Y2/silhouette rows are explicitly reused. All3 seeds13/37/73 and25/45 videos are present per applicable fresh condition. There are20 completed fresh condition-seed rollouts (700 video rows),22 reused baseline groups (770 video rows); sports strata add descriptive lookup rows without extra runs. MOT17 has0/26 officially scored groups:6 plain groups have all7 unscored trajectories,6 Hybrid groups failed/cancelled,14 later groups were never launched. Conditional Hybrid-OCC was not triggered in either domain.

| Frozen gate | Required | Observed | Decision |
|---|---|---|---|
| Track1 Dance mean HOTA | ≥60.40 | 60.27058959007263 | FAIL |
| Track1 Δ over S27 Y2 | ≥+0.80 | +0.6632626056671143 | FAIL |
| Track1 Δ over B1 Hybrid | ≥+1.50 and3/3 beat B0/B1 | +1.5733261903127058;3/3 | PASS |
| Track1 GPU1 decode-excluded FPS | ≥17.0 | 19.08146554558624 /19.154647353238865 /19.16939092570215 | PASS |
| Track2 OCC−silhouette HOTA/AssA on both domains | Both means positive | Dance −0.538514/−0.741290; Sports +0.168876/+2.110472 | FAIL |
| Track2 volleyball vs Y2 | ≥+0.50,3/3 wins | −0.338153;0/3 | FAIL |
| Track3 MOT17 B2 vs B1 | Positive official comparison | No official scores | INCOMPLETE |

Dance Hybrid−Y2 improves HOTA in2/3 seeds, with a seed73 loss of−0.808120; mean IDSW rises32.333 and FN131.667. Sports Hybrid−Y2 loses HOTA in3/3 seeds (mean−0.820730), despite AssA+1.177305; DetA−3.374418, IDF1−1.332179 and FP+18,413.333 show material collateral costs. The custom motion bundle is not a demonstrated cross-benchmark improvement. See [paired video directions, medians and worst cases](paired_video_diagnostics.json), and full sports strata in the CSV/seed tables.

OCC raises same-input, GT-free predicted quality relative to silhouette: Dance0.783404 vs0.339440 (Y2 0.661704), Sports0.954005 vs0.386824 (Y2 0.934976). These are outputs on identical detector proposals/ROI tensors; onlyOCC produced each new tracking trajectory. No extra SAM call or tracking rollout was run. Restoring this scale did not restore primary closed-loop gains, and cannot establish det_quality as the sole causal mediator. OCC−Y2 HOTA is−1.025297 Dance and−0.462729 Sports. [Same-input data](quality_same_inputs.json)

All6 OCC fits completed fixed epoch6 with356,482 declared trainable parameters: Dance40,710 steps/122,130 sampled frames per seed; Sports27,420 steps/82,254 samples. Every one of204,390 raw step records and final-checkpoint hashes was checked. B1 has356,353 parameters (+129 in B2); they are close-capacity, not exact equal-parameter controls. Final-only validation was observed once, with no per-epoch validation curve. [Recipe](training_recipe.json) · [Learning curves](learning_curves_long.csv) · [Checkpoint selection](checkpoint_selection.json)

MOT17 acquisition and strict CPU weight loading succeeded: official ablation SHA26cb8d2808664e5068a4c812d53becbc948b47fd6eacf2b45db049ab40c48b1a; authorized COCO fallback was not selected. Seven FRCNN sequences contain5316 source frames, split2657 first-half train/2659 second-half val;14 feature scopes completed. The first transfer wave stopped on a nonfinite Hybrid Kalman prediction after plain rollouts. Network failures and resumptive download attempts remain preserved; this is an engineering failure, not an unavailable-data skip or a negative MOT17 performance result. [Failure summary/excerpt](mot17_failure_summary.json)

Interpretation limits: PolicyTracker already used native OC-SORT ORU beforeS31; no new absent-baseline ORU component or duplicate ORU is established. OCM uses angular-normalized cosine0.20*(0.5−acos(cos)/π)*confidence. Hybrid is a custom bundle rather than an official Hybrid-SORT reproduction or global SOTA proof. OCC uses quantized28×28 SAM2 model pseudo-masks, not human/depth GT; other-object occupancy does not prove front-depth ordering. Independent fits and recalibration change more than one mediator. Reused validation exposure, S27 Dance seed13 historical calibration mismatch, teacher target/chunk calibration-tail exposure, Sports transferred-detector lineage, and inherited full-MOT17-pretrained Dance feature lineage remain disclosed in the manifest. MOT17 transfer is target-tail calibrated on402 frames, not zero-label or frame-attested exposure-free transfer. The legacy console message says640 train40 suffix frames, while archived candidate denominators and exact suffixes show402. Native OC-SORT uses its native output policy; B0_KALMAN_MATCHED is the closer strict-emission control.

Verification actually executed:14,175 source metric cells;540 seed-summary cells; exact seed/video coverage; all6 fit logs/final checkpoints;55 archived UUID/PCI launches;310 base package snapshots;90 Sports ROI digest receipts equalS30v2;7,373 initial indexed file sizes/SHA;93 archived source-snapshot hash entries. Sports anonymous RAM was released when the controller exited, so current digest receipts are not an independent raw-ROI recomputation. Neither deterministic format/evidence checks nor same-family semantic review is an independent experiment reproduction. The canonical ARIS evidence helper was unavailable; the transparent local existence check verified315 cited numeric values and does not accept semantic claims.

Four [video-descriptive cases](cases.jsonl) have compact coordinate/trajectory excerpts, with success/failure sign counts and absent unchanged cases in [case coverage](case_coverage.json). The exporter used post-result lexicographic sampling; this differs from the reporting default hash order. No same-state candidate-score or evaluator-mapped per-identity action attribution was archived, so these cases do not prove isolated association mechanisms.

A separate post-stop CPU-only unchanged failure replay used19.946446515037678sec and853 steps, with0 GPU workloads/optimizer steps/tracking scores. At MOT17-02-FRCNN source train frame298, cfg[0.55,0.35,0.30] produced filter area−896.1766892918922 with positive aspect; frame299 box conversion generated NaN. A detached candidate passed captured-state checks, including0 invalid tracks retained and bitwise valid prediction equality, but no repair was installed or GPU gate run. The earlier boolean-only receipt is preserved; candidate_acceptance_v2.json is authoritative for this limited check. This cost/scope is separate from original3.853813h/14.168567GPUh. [CPU evidence](poststop_cpu_forensics.json)

Next action: **用户决定本轮就此归档、不补跑 MOT17**；S31 正式以 **`STOPPED_PARTIAL / NO_PROMOTION`** 归档收口（无晋级、无 `test35` 新包，MOT17 `0/26` 未评分、脱离运行时的 v3 修复草案 `local/s31_mot17_runtime_repair_v3/proposal.yaml` 保持未执行状态，原始 8h 窗口已过期不续期）。后续仅作研究端复核与新方向转向，不在 S31 上追加微调或补跑。
