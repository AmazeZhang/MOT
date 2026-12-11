# Research findings

<!-- S31_FINDINGS -->
## 2026-12-11 · S31 fixed-route partial execution, primary gates not met

Dance Hybrid−Y2 is +0.6632626056671143 HOTA with paired deltas [+1.168585,+1.629323,−0.808120], below both frozen promotion thresholds; B2−B1 Hybrid is +1.5733261903127058 with3/3 wins. Sports Hybrid−Y2 is−0.8207301298777239 (3/3 losses), adding18,413.333 mean FP despite higher AssA. Thus the requested bundle does not clear its prespecified investment gate. OCC−silhouette HOTA/AssA is−0.538514/−0.741290 on Dance and+0.168876/+2.110472 on Sports; OCC−Y2 HOTA is−1.025297/−0.462729. Same-input predicted quality recovers relative to silhouette without the planned two-domain closed-loop recovery; this is not sole-mediator causal proof.

MOT17 remains unscored: all14 feature scopes and6 plain trajectories exist, but Hybrid train-tail calibration failed with a nonfinite Kalman prediction; in-domain fits and official scoring never ran. Current detector is approved ablation; inherited Dance feature lineage includes historic full-MOT17 pretraining and transfer uses target-tail calibration. Original execution stopped after3.853813h/14.168567GPUh; its8h wall budget is now expired.

Both initial same-family reviewer attempts produced only quota errors, retained as BLOCKED/REVIEW_UNAVAILABLE traces. Fresh independent read-only reviews are now complete: [`EXPERIMENT_AUDIT.md`](reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/EXPERIMENT_AUDIT.md) = **`WARN`** (Tracks 1/2 verified with disclosed caveats; MOT17 `0/26` unscored; `independent_reproduction: NOT_RUN`) and [`CLAIMS_FROM_RESULTS.md`](reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/CLAIMS_FROM_RESULTS.md) = **`PARTIALLY_SUPPORTED_PRIMARY_GATES_FAILED / NO_PROMOTION`**. Deterministic source/coverage/log reconciliation is not independent experiment reproduction. [Report](reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/README.md). Archival decision: **user declined MOT17 rerun (`本轮就此归档，不补跑 MOT17`)**; S31 is permanently archived as `STOPPED_PARTIAL / NO_PROMOTION` with no `test35` packaging, no runtime repair applied, and the expired 8h wall window closed.


## 2026-12-08 · S24 emission policy and cross-benchmark comparisons

- `STRICT_HIGH_EMIT` passed the frozen val25 selection rule. It reduced mean B2 high-overlap switches by 9.7 relative to S23 while adding 18 total switches. Native OC-SORT still had 177.3 fewer high-overlap switches. RECAL and STRICT had byte-identical association traces, supporting an emission-policy effect. [DanceTrack results](reports/feasibility/s24_recal_test35_and_sportsmot_20261208/phase1_policy_selection.json)
- With the shared transferred S21 detector, B2 gained 0.877 HOTA in DanceTrack weight transfer and 0.742 HOTA after SportsMOT retraining. All three overall pairs improved in both lanes. All three in-domain volleyball pairs regressed. The same-family claim verdict is provisional `partial`. Take the bounded findings and verified test35 ZIPs to research review before deciding on official submission. [Claim review](reports/feasibility/s24_recal_test35_and_sportsmot_20261208/CLAIMS_FROM_RESULTS.md)

## 2026-12-08 · S23 paired B2 confirmation and native-baseline trade-off

- B2 beat paired B1 on all three seeds on both scopes. Mean HOTA/AssA gains were +2.532/+3.056 on reused dev8 and +2.301/+3.136 on fixed-policy val25, with 18/25 holdout sequence wins by mean HOTA. B2 added 187 high-overlap switches relative to native B0 on val25, which failed the full all-comparator gate. Prior G1 and S16 evaluations used the same val split. [Results](reports/feasibility/s23_b2_confirm_and_scale_20261208/README.md)
- Single-seed dev8 disentanglement supports the spatial bundle. The mask-only arm gained 2.770 HOTA over B1 and had 91 fewer high-overlap switches. The quality-only arm lost 0.670 HOTA. Adding quality to the spatial bundle gained 0.398 HOTA and added 15 high-overlap switches. The LONG variant scored 46.341 HOTA below 48.741 and remained out of val25. The same-family provisional claim verdict is partial. Resolve the archived B0 continuity trade-off before a follow-up protocol. [Claim review](reports/feasibility/s23_b2_confirm_and_scale_20261208/CLAIMS_FROM_RESULTS.md)

## 2026-12-07 · S22b B2 passes the frozen development gate

- With the same S21 detections and ImageNet-1K ViT-B/16 tokens, B2 reached 47.741 HOTA, 31.087 AssA and 46.427 IDF1 on reused `motion_dev8` at seed 13. Relative to B1 it gained 3.168 HOTA, 3.885 AssA and 4.513 IDF1, won 7/8 sequences and produced 76 fewer high-overlap switches. Relative to S21 B0 it gained 4.572 HOTA and added 189 total switches and 119 high-overlap switches. [Official metrics](reports/feasibility/s22b_scheme_x_vit_vda_v2_20261207/aggregate_metrics.csv) · [Diagnostics](reports/feasibility/s22b_scheme_x_vit_vda_v2_20261207/diagnostics.json)
- B2 meets the local gate. Full X passes two of six clauses and trails B2 by 2.047 HOTA and 2.400 AssA. The claim review supports a seed-13 bundled-policy observation and leaves single-mechanism attribution and benchmark generalization open. Advance only B2 as a candidate to the research side for a separate S23 confirmation protocol with matched controls, a compatibility bridge to the historical thesis baseline and identity-switch harm gates. Stage E is closed, and S23 has not started. [Claim review](reports/feasibility/s22b_scheme_x_vit_vda_v2_20261207/CLAIMS_FROM_RESULTS.md)

## 2026-12-07 · S22 PAFPN fallback and Scheme X first-round gate

- On reused dev8 at seed 13, full X scored 40.962 HOTA and 22.849 AssA. The strongest static control scored 44.453 and 27.288. Full X also missed the required gains against capacity-matched B1, so the same-family provisional claim review rejected S23 promotion.
- The mask-and-memory package B2 gained 3.080 HOTA and 3.328 AssA over learned B1 and remained 1.172 HOTA below static B1a. X's geometric visibility proxy scores improved over B2 while its closed-loop results fell. Changes in training targets, motion geometry and initialization limit attribution. The review leaves S22 closed and routes candidate follow-up to a separately scoped design. [Report](reports/feasibility/s22_scheme_x_vit_vda_20261207/README.md) · [Claim review](reports/feasibility/s22_scheme_x_vit_vda_20261207/CLAIMS_FROM_RESULTS.md)

## 2026-12-07 · S21 clean YOLOX-X foundation and fixed OC-SORT comparisons

- Both detector recipes cleared the frozen 0.30 gate on reused dev8 at seed 13 and won 7 of 8 sequences against S17. The MOT17-initialized 16-epoch recipe also passed at 0.60. Its 76.493 overall and 69.974 crowd-three DetA at 0.30 determined the detector choice. All 32 train32 detection caches are archived.
- Native Byte@0.60 improved each detector's aggregate HOTA and increased ID switches. The COCO 24-epoch recipe with Byte@0.60 had the highest aggregate HOTA among the six observed rollouts. The same-family provisional claim verdict supports the bounded detector gate. A separate S22 task can use the selected MOT17 stream and the three fixed native policies as controls. [Report](reports/baselines/s21_clean_yolox_foundation_v2_20261207/README.md) · [Claim review](reports/baselines/s21_clean_yolox_foundation_v2_20261207/CLAIMS_FROM_RESULTS.md)

## 2026-12-07 · S20 clean YOLOX-X detection foundation

- On reused dev8 at seed 13, the train32 detector improved DetA at 0.60 from 61.936 to 72.509, with crowd-three DetA 55.040 to 64.448. It won 7/8 sequences against the historical S17 detector using the 0.30 cutoff. Both absolute marks missed the frozen minima, so the same-family provisional claim review found no support for promotion to S21.
- Fixed OC-SORT gained 2.947 HOTA points, with nearly unchanged AssA and 73 more ID switches. Crowd AssA fell 2.819 points. Among 1,070 switches on the clean stream, 755 had high overlap and 181 followed a gap into a newly seen track, with 96 shared. These observed event frequencies leave the recoverable fraction unknown. Archive the detector and inspect the existing evidence before separately scoping a new foundation attempt or tracker route. [Report](reports/baselines/s20_clean_yolox_foundation_20261207/README.md) · [Claim review](reports/baselines/s20_clean_yolox_foundation_20261207/CLAIMS_FROM_RESULTS.md)

## 2026-12-07 · S19 six-epoch warm-start MOTIP comparison

- The package gained 1.036 HOTA, 1.310 AssA, and 1.124 IDF1 points on reused dev8 at seed 13. Six sequence wins and a 30.04% reduction in crowd-three IDSW passed. The HOTA and AssA minima were missed, so the reviewer found no support for promotion. Sequence 0020 contributed 826 of the 892 fewer crowd ID switches and lost HOTA and AssA.
- The HOTA gap fell from 7.154 points in S18 to 1.036 in S19. The changed schedule and single final evaluation limit conclusions about training speed, convergence and the individual package components. The same-family provisional judgments archive a bounded positive observation and a failed promotion gate. Close this variant and leave any different hypothesis to a separately frozen task. [Report](reports/feasibility/s19_converged_warm_motip_20261205/README.md) · [Claim review](reports/feasibility/s19_converged_warm_motip_20261205/CLAIMS_FROM_RESULTS.md)

## 2026-12-05 · S18 clean warm-start MOTIP comparison

- The seed-13 three-part package gained 7.154 HOTA, 9.121 AssA, and 8.057 IDF1 points on reused dev8 with eight sequence wins. It reached all five within-run numerical thresholds.
- The warm native baseline scored 40.192 HOTA against S16 C v3's historical 41.553, and the treatment lost 1.504 AssA on crowded sequence 0020. The Route A precheck measures input variation only. The same-family provisional claim review is partial. Stage E retains a bounded package result and leaves any promotion for research-side review. [Report](reports/feasibility/s18_clean_warm_motip_memory_20261204/README.md) · [Claim review](reports/feasibility/s18_clean_warm_motip_memory_20261204/CLAIMS_FROM_RESULTS.md)

## 2026-12-04 · S17 train32 detector foundation

- The seed-13 detector improved paired dev8 DetA from 55.893 to 67.219 (+11.326 points, 8/8 sequences). The frozen absolute DetA minimum of 72.000 was missed by 4.781 points. Crowded sequences accounted for 10,361 of 12,200 remaining false negatives at IoU 0.50.
- Same-family claim review is provisional and partial. The result supports improvement over the COCO initialization in the fixed detector-only evaluation. The end-of-training checkpoint is archived as a candidate baseline; the foundation gate keeps S18 on hold. [Report](reports/baselines/s17_clean_detr_foundation_20261203/README.md) · [Claim review](reports/baselines/s17_clean_detr_foundation_20261203/CLAIMS_FROM_RESULTS.md)

## 2026-12-03 · S16 C v3 whole-package comparison

- On seed 13 and the reused dev8 split, the implemented Tier 1 package gained 1.984 HOTA, 2.674 AssA and 2.604 IDF1 points over the clean MOTIP arm. All five numerical criteria were met. HOTA fell on three sequences, including two of the three crowd sequences.
- The same-family provisional integrity review found GT-aligned training history slots and an underspecified query fusion step. Official evaluation used GT only after prediction. The implementation comparison is descriptive and promotion is on hold pending research-side protocol review. [Report](reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/README.md) · [Claim review](reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/CLAIMS_FROM_RESULTS.md)

## 2026-12-02 · S16 B2 offline flow matching

- Same-family provisional audit `WARN` and result-to-claim `partial` for candidate ranking on the registered offline setup. The frozen promotion gate failed and the stage stops the FM sampling branch. The DET model remains an offline control.
- FM-4 improves Top-1 by 1.2044 points and pooled candidate AUROC by 2.6389 points over DET. It reduces average paired margin and endpoint IoU, and uses about 28.5 times the batch prediction latency.
- GT-derived neighbor context and endpoint candidates, one seed, overlapping windows, and 4 natural gaps out of 9,216 limit transfer conclusions. Stage C is a separately specified comparison.

## 2026-11-11: D2 result-to-claim gate

- Verdict: **partial**, with medium confidence.
- Review status: fresh GPT-5.6-Sol reviewer; same-family and provisional. Independent integrity verdict is unavailable.
- Deterministic evidence precheck: project-specific file/hash/range checks passed; the canonical generic evidence checker could not be resolved, so semantic acceptance is not upgraded.
- Positive evidence: D2 recovers 22/53 selected identity-change failures at the first association round across four difficult train sequences.
- Boundary evidence: 30/53 remain unrecovered; every positive detection is owned by another track. The intervention harms 2/112 identity-preserving controls.
- Unsupported: learned uncertainty, Flow Matching, deployability, closed-loop recovery, and official tracking-metric gains.
- Route: supplementary diagnostics. Run frozen D1 and D3 plus competing-track cost/margin decomposition before implementing learned predictors.

The exact defensible wording and missing evidence are maintained in `CLAIMS_FROM_RESULTS.md`.

## 2026-11-11: D1 history diagnostics and integrity gate

- V1 is invalid as a history-pollution estimand: its latest-owner relabel labels 92/112 success controls as harmed without changing tracking state or pairs.
- V2 clean-gap history yields 0 newly positive assignments in 53 identity-change failures, 1 newly positive and 7 newly negative assignments in 112 controls, and 0/30 recovery among D2 non-recoveries.
- Exposure matters: only 12/53 failures and 9/30 D2 non-recoveries had an intended-track gap update to suppress. Zero recovery is evidence against this narrow intervention, not against history modelling in general.
- Fresh same-family integrity review verdict: `WARN`, provisional. All counts, hashes, parent-event derivations, replay rows, and event fields reproduced; no phantom or post-selected result was found.
- The missing v2 association total-score margins are closed by a separately frozen addendum. It shows that all 30 D2 non-recoveries remain below their best eligible competitor after D1, even though 9 target scores improve; this is descriptive competition evidence, not a causal Hungarian decomposition.
- Remaining obligations: preserve the one ambiguous anchor, retain the 9/30 nonzero-intervention qualifier, and run D3 before learned predictors.

## 2026-11-12: D3 and D1/D2/D3 result-to-claim postmortem

- D3 yields 14 newly positive first-round assignments among 53 selected failures, with 1 newly positive and 7 newly negative controls. It recovers 9/30 D2-oracle-negative failures.
- D2/D3 newly-positive sets overlap by 5; their separate-counterfactual union is 31/53. Twenty-one events remain first-round negative under both, while one additional neither-new event was already baseline-positive.
- Integrity verdict for D3 is provisional `WARN` solely for selected train-only scope and wording; intervention, numeric, score-matrix, replay and provenance checks pass.
- The motion/distribution-dominance claim fails the result-to-claim gate: `claim_supported: no`, medium confidence. The diagnostics show bounded position-related headroom but do not rank motion above observation error, candidate competition, detection absence or history contamination.
- Constraint for future work: do not start MDN or Flow Matching from oracle headroom alone. A deterministic interface must first demonstrate natural closed-loop selection and persistence gains on frozen video splits.
- Bounded route: first register direction-cost and truly combined D2+D3 controls on the 21 still-negative events; then establish B0/B1 equivalence and run one deterministic P1 pilot with cached detections, official tracking metrics, control harms, post-gap persistence and latency. Include a simple observation/association comparator because D3 has 9 unique newly-positive failures.
- Stop/pivot if position prediction improves only oracle/error metrics, if simple observation or association controls explain the gain, or if natural closed-loop identity stability does not improve.
- Only after P1 is credible may an equal-encoder Gaussian be considered. MDN requires residual decision-relevant multimodality; FM requires a credible matched MDN comparison and must be dropped if it does not beat MDN after latency/budget accounting.

## 2026-11-12: D4/D5 final diagnostic closure

- D4 global direction-term removal yields 0 newly positive failures and 3 newly negative controls. It does not rescue any of the 21 baseline/D2/D3-negative focus events.
- D5 actually executes the simultaneous D2+D3 coordinate construction and yields 52 newly positive failures plus one newly positive control, including all 21 focus events.
- D5's positive result is dominated by construction: both known pair boxes equal current GT, so intended IoU is exactly one. It is an assignment-consistency check, not evidence that two causal mechanisms are synergistic or that a deployable model can recover 52 events.
- Fresh same-family audit reproduces all cells/matrices/replays and permits the bounded final-diagnostic stage to close with provisional `WARN`.
- G2 is now complete. Next work is split freeze, B0/B1 equivalence and a deterministic P1 natural closed-loop pilot; Gaussian remains HOLD, MDN/FM remain NO-GO.

## 2026-11-13: P1 natural closed-loop negative result

- All six frozen methods completed on the same eight motion-dev sequences. The one-time aggregate is `NO_GO`; 8/16 required checks fail.
- Mean learned HOTA/AssA is `49.270966/30.541388`, below B0 (`50.059599/31.662792`) and constant velocity (`51.056654/32.623675`). No learned seed beats constant velocity on both primary metrics.
- Fixed-event persistence recoveries/harms are learned `19/21`, `17/20`, `17/19`, versus constant velocity `23/20`. Every learned seed has negative net recovery minus harm.
- Five of eight sequences show positive learned-vs-B0 HOTA direction, but official combined aggregation is negative; sequence win counts cannot replace the registered combined metric.
- The offline development success did not transfer to robust natural closed-loop association. This is the principal scientific result of P1, not a failed execution.
- Fresh same-family audit independently reproduces all 831 events, 4,986 method-event outcomes, six official TrackEval evaluations and all gates. Verdict remains provisional `WARN` for selected scope, only 17 long-gap events and mutable chronology.
- Constraint: retain constant velocity in every subsequent comparator set; do not advance directly to Gaussian/MDN/FM or official val.
- Route: a bounded prospective mechanism diagnosis on identical B0 states/candidates. At most one correction is allowed if the diagnosis identifies a specific discriminating failure mechanism; otherwise stop/pivot this learned-motion direction.

## 2026-11-13: P1 common-state diagnosis closes learned-motion branch

- The diagnostic evaluates 831 fixed event reappearance frames with identical B0 tracker state, natural history, detections, direction term, gate and assignment backend; alternatives never write back. Coverage is 4,986 unique method-event rows, with 829 common applicable events.
- Learned is substantially better than constant velocity on the registered aggregate one-step measurements: mean target IoU is about `0.6168` versus `0.5224`, mean center error about `0.01623` versus `0.02222`, mean gate count 771 versus 692, and mean immediate-positive count 558.7 versus 509.
- Consequently, all four registered learned-disadvantage checks are negative and zero stages trigger. The planned mechanism needed to justify one correction was not found.
- This does not rescue learned P1: actual natural closed loop still favors CV in HOTA/AssA and recovery/harm. The discrepancy is an inversion between common-state one-step scores and evolving closed-loop outcomes.
- The inversion is not causal evidence for history feedback. Immediate first-round matches differ from reconnect/persistence, and the method-specific outcome join uses different evolving histories.
- Full same-family audit reproduces all raw rows and state isolation with provisional `WARN` only for scope/chronology. Result-to-claim is `no`, route `pivot`, confidence high.
- Constraint: do not relax thresholds, mine subgroups post hoc, train a correction, add Gaussian/MDN/FM, or use official val for this branch. Current authorized correction count is zero.
- P1 learned-motion is closed as a development branch. Future feedback/history/lifecycle work would be a separately authorized idea with a new prospective protocol, not continuation evidence for P1.

## 2026-11-19: E0–E3 result-to-claim gate closes output-only identity-method claim

- Fresh same-family provisional result-to-claim verdict: `claim_supported=no` for the broad claim that mature-track re-emission and risk gates are a new method improving **internal** identity continuity; confidence high for this rejection. The canonical generic `evidence_check.py` was unavailable, so this is a semantic review over recorded experiment reports, raw summaries and provisional integrity audits.
- E0 found 424 previously mature tracks updated by a positive detection but not emitted, as well as 242 events without a positive update. E1 CV+U HOTA +0.477 but IDSW +91 and official FP +328; U cannot change internal association by construction. E2 score gate retained a modest HOTA gain with costs; E3 G failed the fit gate on HOTA +0.050 and FP +84, and its heldout set remains unused.
- Narrow support: output-only policies can improve visible continuity and modestly lift development HOTA; E is a strong simple baseline with measured costs. AssA/IDF1 changes under output-only policies do not prove internal matching was repaired. Novelty, safe identity improvement and generalization remain unsupported.
- Route: stop U/G as identity-method candidates. One bounded GT-privileged association headroom experiment may test whether correcting missed positive reappearance matches has downstream five-frame value. The oracle is diagnostic only; even a positive outcome does not establish deployability, new method performance or official TrackEval gains. Do not restart Gaussian/MDN/FM or tune output thresholds from these results.

## 2026-11-19: E4 privileged association headroom

- E4 retry3 completed 24 fit videos after three preserved engineering failures. From 1,903 GT/C-defined candidate gaps, 1,073 were hash-selected; 454 were mature, live and not correctly updated by the registered positive detection in normal CV+E. A single forced correct first-round pair yielded +1,426 target and +1,643 all-anchor correct-ID frames over overlapping five-frame windows; target harm 9/454, other-anchor harm 37/454. All five frozen headroom checks pass.
- Fresh same-family integrity audit is provisional `WARN`: source/event hashes and gate arithmetic pass, one event's oracle branch was independently replayed, but all full oracle trajectories were not archived; selected fit events and overlapping windows limit inference. Three prior runs failed engineering acceptance and contribute no research result.
- Fresh same-family result-to-claim judgment supports only the literal conditional privileged headroom claim (`yes`, medium confidence). It does not support an online decision rule, complete-video TrackEval gains, novelty, heldout generalization or FM/MDN training. The oracle is not a formal optimization upper bound.
- Next allowed experiment: one locked non-oracle information-source test against CV+E and matched-budget simple IoU/margin+score control, calibrated on fit then evaluated once on eight train-heldout videos. Stop if it cannot beat the simple control on net all-anchor benefit and harm; do not tune repeatedly on heldout.

## 2026-11-20: E5 fixed non-GT HSV selector fails fit gate

- From 1,515 GT-free observable gap episodes across 24 train-fit videos, the frozen hash chose 664 and 576 led to matched local one-pair actions. The HSV and geometry rules disagreed on 47 actions. Both branch trajectories were saved before dataset GT scoring.
- Five-frame all-anchor correct-output net against unchanged CV+E: geometry −1,317, HSV −1,323; HSV−geometry **−6**, versus frozen minimum +58. Other-anchor harm events 420 versus 422. The two benefit/harm gate clauses fail; 100-action and 20-disagreement exposure clauses pass. E5 train-heldout remains untouched.
- Fresh same-family experiment audit is provisional `WARN` for fit-only, overlapping local forks, while all 576 raw rows, source hashes and gate arithmetic independently rescore without discrepancy. Fresh result-to-claim is `no`, high confidence for this exact fit-gate decision.
- This is not evidence that appearance is generally useless or geometry always better. The shared trigger is appearance-confidence-conditioned, 529/576 targets have a prior GT anchor and only 233/576 have a GT-positive current detection; both forced rules harm the original baseline substantially.
- Constraint: stop the fixed HSV selector; do not tune it on the same fit, open its heldout, or train FM/MDN from E4 headroom. A new idea would need read-only error analysis, a materially different observable trigger/selection mechanism, and a new prospective protocol.

## 2026-11-20: E5 read-only failure mechanism breakdown

- All 576 E5 actions were joined to saved five-frame outputs, GT scores, and a new GT-free normal first-round replay. Source hashes, E3 C/E parent replay and exact event keys match; the fresh same-family integrity audit is provisional `WARN` for fit-only posthoc scope, with no numeric mismatch.
- The methods pick the same detection in 529 actions and produce byte-equivalent saved branch outputs there; 383 of those events harm other prior C-anchored identities under both methods. Among 47 disagreements, appearance−geometry net is −6 correct frames, from 14 positive events totaling +47, 13 negative totaling −53, and 20 zeros. Only five disagreements had the registered target-positive detection in the alternative pool; geometry picked it four times and HSV once.
- The 343 events without an assigned target-positive detection under the fixed one-to-one IoU≥0.5 label split into 47 without a historical target GT anchor, 107 with target GT absent at the current frame, 64 with no high detection reaching IoU 0.5, and 125 with an overlapping high detection assigned elsewhere by Hungarian matching. This is not a detector-miss count. Of 233 with an assigned positive, normal first round already paired it to target in 121, paired it to another track in 105, and left it unpaired in seven.
- Normal first round had already paired E5's selected detection to another track in 567/576 geometry and 566/576 HSV actions. In 414 events where both branches harmed other anchors, 400 per branch removed a pair consistent with that detection's GT owner and prior C anchor; 398 events did so in both branches. Pair displacement follows from the forced rule, but the five-frame harm may also involve second-round and later updates.
- Interpretation: this fixed action trigger often overrides existing associations without a registered target-positive alternative. HSV ranking changes too few decisions to offset the shared damage. No validated online signal for safe abstention emerges from these GT posthoc groups. Stop E5 and its heldout; future work needs a distinct prospectively registered observable trigger or abstention mechanism, with no threshold mining on this fit.

## 2026-11-21: S01 visual baseline claim gate

- S01 completed 24 reused DanceTrack train-fit videos at one fixed appearance operating point. Combined G/Z/L/M HOTA is 60.01/60.01/60.74/62.47; M improves combined AssA and IDF1 versus G but declines in six videos. The 132/138 L/M changed first-round frames compare each condition to its own no-appearance association, not to a shared G history.
- Fresh same-family GPT-6.1-Sol ultra result-to-claim verdict is `no` for the proposed competitive-contamination mechanism and immediate candidate A training, with high confidence that S01 does not measure that mechanism; integrity audit remains provisional `WARN` for reused development data and historical provenance. The generic deterministic evidence-check helper was unavailable, while S01's separate integrity audit independently matched the raw files and official TrackEval values.
- Constraint: do not train candidate A or claim contamination causality from S01's aggregate gain or M/L comparison. Perform a prelocked S02 GT-labelled, read-only census of natural wrong writes, positive-candidate availability, live competitor anchors and later wrong updates. A passing observational census only warrants a controlled memory-write test with clean-write suppression controls; it is not itself training evidence. External validation and pretraining-overlap resolution remain separate requirements.

## 2026-11-22: S03 single-write mechanism returns a scoped null

- On 24 reused train-fit videos, the strictly controlled retry2 tested all 86 S02 actionable M wrong-write events with 86 matched clean-write controls. Wrong/clean event-frame legal owner edges were 70/85. All 172 branches changed the target memory vector when a write was suppressed, and a real subsequent fused-score probe changed, but **0/172 future saved output trajectories changed** over the available up-to-30-frame windows; every local GT score delta was zero.
- The first control-selection run only excluded ±30 frames around the 86 actionable wrong events; 40 controls lay near other M first-onsets. The separate retry2 excludes all 278 M first-onsets and replaces 40 controls, after the first null was already known. Original and retry2 artifacts remain separate. All 86 wrong branches are unchanged apart from matched-control metadata.
- Fresh same-family integrity review is provisional `WARN`: 339 hash checks, full saved replay/factual comparisons and independent recomputation of 172 scores pass; warning covers posthoc control correction, overlapping/truncated windows, prior-output anchor scope, unproven matching balance and reused fit data. Fresh same-family result-to-claim is `no`, high confidence for rejecting the present major-causal-driver/training claim. Full decision: `docs/s03_claim_gate_20261122.md`.
- **Decision:** stop candidate A structured-rollout training under the single-write rationale. Do not repeatedly extend or tune the same 86 events to seek a positive result. The result does not rule out repeated wrong writes, longer horizons or wrong tracker-state effects. Future work requires a different observable mechanism with a new prelocked diagnostic and clean-update/collateral-cost gate before any training design.

## 2026-11-23: S04 bounded memory freeze returns a scoped local null

- A new protocol fixed before S04 extraction tested a different cumulative-memory intervention on eight DanceTrack train videos disjoint from S01/S03 fit but reused in R1. M yielded 15 qualifying GT-proxy wrong events in five videos and 15 unique clean controls. Factual, single-write-skip and event-plus-30-frame bounded-freeze arms retained identical outputs in **all 30** cases; every target/other/all-anchor correct-frame delta is zero. All cases suppressed multiple real target writes (wrong 10–31, clean 26–31), so the result is not an empty intervention.
- Independent integrity review is same-family provisional **WARN**. It matched 9,371 expected hashes over 9,014 files, replayed all eight videos / 8,903 frames and all 30 × 3 branches, and independently rescored all 30 cases. Actual memory and fused-LAP scores changed in all 30. Yet the stronger owner-positive competition where bounded differs from single covers **14/15 wrong cases across four videos**, 133 overlapping frame exposures; `dancetrack0069:615:9` had no such incremental opportunity. Changed scores do not prove assignments were near a flip boundary.
- Prewritten sparse-data gate passed, but the required wrong-group benefit is 0 per event and 0 positive videos; `NO_SIGNAL_STOP_CURRENT_RATIONALE` follows. Fresh same-family provisional result-to-claim is **no / stop**, high confidence for rejecting this training rationale, not for a universal null. See `docs/s04_claim_gate_20261123.md` and the S04 report/audit.
- Limits: GT privileged selection, reused train, 900 future exposures over only 604 unique frames, incomplete prior-output anchor coverage, unproven clean-control balance, and an intervention that freezes potentially correct writes while retaining wrong association and tracker/CV consequences. S03 and S04 are not independent replications of a general absence of memory effects.
- **Decision:** keep candidate A training closed under both single-write and bounded-freeze rationales. Do not tune the same windows or appearance thresholds to seek a positive result. If research continues, design a genuinely different, online-observable, falsifiable mechanism with prelocked owner/rival competition and assignment margins, clean-update costs, collateral harm, video-level gate and independent evidence. No additional S04 experiment is needed for this stop.

## 2026-11-23: S05 passes a narrow resource gate

- Reused development8 official TrackEval: M versus G is `+0.615954` HOTA, `+0.740692` AssA and `-35` IDSW in the combined aggregate. M wins only 5/8 videos and has a `-7.1388` worst-video HOTA delta, so this is pooled development stability rather than uniform improvement.
- Across all 25,328 frames of the reused fit24 M trajectories, the frozen same-state M/G/V generator finds 242 differing assignment components. Of 126 fully proxy-labelable components, 41 have a legal deduplicated alternative with `g-h>0`, spanning 17 videos; the frozen `40/4` resource gate passes by one component.
- `g>0` alone occurs in 46 components. Five also have `h=1`, which is why they do not count toward the net-profitable gate. The 69 reported involved video-track IDs are not 69 recovered identities; 43 unique video-track IDs receive a proxy-correct added pair.
- Candidate generation uses no GT; GT-derived stable-owner labels are applied offline. Reused train scopes, owner-proxy validity, unknown appearance-pretraining overlap and three fully labelable owner-collision components limit interpretation.
- Independent same-family audit reproduces all official metrics and all component/gate arithmetic with provisional `WARN` only for scope and proxy interpretation. Deterministic replay of `dancetrack0027` exactly matches the candidate trace and tracker output.
- Result-to-claim route is `implement_and_run_seed13_only`: freeze S06 separately, run seed 13 first, and leave seeds 37/73 blocked unless the exact seed-13 closed-loop gate passes. No learnability, metric-gain or novelty claim is currently supported.

## 2026-11-23: S06 seed 13 stops at the pre-training engineering gate

- The protocol was frozen before S06-specific extraction. Two immutable CPU-only instrumentation attempts both stopped on the first no-tracker frame; no completed feature trace, tracker equivalence result, training curve, checkpoint or TrackEval result exists.
- Attempt 1 exposed empty upstream arrays; the one permitted repair covered empty velocity shape but missed OC-SORT's one-dimensional empty `k_observations`. Attempt 2 failed at that remaining representation boundary, consuming the repair allowance.
- Read-only source inspection identified the exact constructor. The working-tree helper now has a regression test for both empty shapes, but this post-failure code was not run as a third attempt and is not experimental evidence.
- This is `FAILED_ENGINEERING / NO_SCIENTIFIC_DECISION`, not a negative result for Local, Context or risk-aware selection. Seed 13 and seeds 37/73 remain scientifically `NOT_RUN`. A retry needs a new versioned protocol and explicit authorization.

## 2026-11-24: S06 retry3 completes and fails the frozen seed-13 gate

- After two transparent engineering-stage retries, retry3 completed feature equivalence, 208-action seed-13 training, 12 checkpoint evaluations and the full seven-condition evaluation8 matrix. Local selected epoch 5; Context selected epoch 30 using internal-dev6 AssA→HOTA→earlier epoch without evaluation8 input.
- Frozen Context+risk versus M is `+0.094569 HOTA`, `+0.142736 AssA`, `+4 IDSW`, with positive HOTA in 1/8 videos. It trails fixed V by `−0.823486 HOTA / −1.328785 AssA`. Only 2/8 primary clauses pass; seeds 37/73 remain blocked.
- Context-risk changes only 3/77 observable components: two V choices in the harmed `dancetrack0049` trajectory and one G choice in the improved `dancetrack0074` trajectory. Local-risk changes 0/78 and is byte/metric-equivalent to M. Sparse intervention is a plausible failure hypothesis, not a causal diagnosis.
- The predefined Context-no-risk secondary condition changes 19 components and reports HOTA/AssA/IDSW `70.998795/55.768069/226`, beating M and V in pooled metrics. It improves HOTA in four videos, worsens two and ties two. This is a single-seed reused-development observation, not a replacement primary result or validated mechanism.
- Audit independently reproduces 693 official metric cells and 378 proxy action labels. WARN: batches are 128 action examples rather than frozen 128 components, the final 80-action batch remains divided by 128, and Local's equal total parameter count hides 8,192 structurally inactive context weights. Historical GPU allocation lacks an archived snapshot; environment/code records show training physical GPU1 and CPU-only replay/evaluation.
- Result-to-claim is `no`, confidence high. Stop S06, do not run seeds 37/73, and do not posthoc repair/rerun the same gate. Any future no-risk study must be a separately justified experiment with corrected batching, effective-capacity control and untouched evaluation.

## 2026-11-30: S14 strict-missing implementation is negative; intended mechanism remains inconclusive

- The executed frozen-trajectory S14 wrapper selected 0.10 for SINGLE and ACCUM4 on train32. On dev8, both made 0 swaps across 40 decisions from 334 candidates and exactly reproduced T2: HOTA 57.57153460591103, AssA 40.845334724019246, IDF1 60.11731310289389. ACCUM4 won 0/8 videos against either control; both methods had 18 wrong observations over 1,480 jointly labeled observations.
- Fresh same-family integrity audit is provisional `WARN`, not FAIL: official GT provenance, all 2,580 metric cells, cases, hashes and 2,082,322 output-policy comparisons are faithful. No fake GT, self-normalization, phantom result, or GPU0-use evidence was found.
- Material deviation: the runner ended an episode on any missing participant detection, while the task required physical-track termination and reset of interrupted separated observations. Of 80 such dev8 exits, 79 frozen track IDs later reappeared. This shrinks coverage and means the task-specified mechanism was not faithfully tested.
- Result-to-claim: `inconclusive` for the intended claim, high confidence; `no / STOP_CURRENT_METHOD` for the measured strict-missing implementation. Zero action is not evidence that four-frame appearance is intrinsically uninformative.
- Constraint: do not repair and rerun on already-inspected dev8, do not tune thresholds, and do not advance to seeds/full val. Any corrected S14 test needs a separately authorized protocol that discloses prior results. Prefer Route C new-hypothesis design under the existing stopping discipline.

## 2026-12-10: S29 joint VDA bundle fails its predeclared promotion gate

- Fresh same-family result-to-claim judgment is `no`, confidence high; integrity is provisional `WARN` for single-seed/reused-val scope, with no independent experiment reproduction.
- At the user-frozen det/newborn0.50/0.50 primary Hungarian policy, BASE62.253267 versus VDA62.551039 gives only +0.297773 HOTA/+0.303870 AssA. VDA improves same-policy ZERO59.632421 by +2.918619, but the absolute65.5 and BASE-relative+1.0/+1.5 gates fail.
- Object-max reverses to -0.808674 HOTA/-1.512015 AssA. Primary total/high-overlap/after-gap switches rise by65/105/37, with13/0/12 video directions and a -14.501590 worst-video loss. The bundle is not a demonstrated robust occlusion/identity gain.
- Shared initialization, sampling, update counts and shared-parameter LR match; VDA adds478,785 trainable parameters, a new-parameter LR and auxiliary losses. Detector outputs also change under joint training. Independent-rollout cases cannot isolate a component's causal effect.
- Decode-excluded profiles include CPU preprocessing; its5.845ms run-to-run difference exceeds the2.929ms adapter cost, so slightly higher observed VDA FPS is not evidence of faster computation.
- Stop S29 and do not auto-promote to S30, new seeds, test35 or SportsMOT. Next action is research-side review of the existing report and negative evidence, without rescue tuning or new diagnostic rounds.
