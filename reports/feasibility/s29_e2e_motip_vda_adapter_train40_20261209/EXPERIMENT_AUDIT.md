# S29 实验完整性审阅

Date: 2026-12-10. Auditor: gpt-5.6-sol ultra, fresh same-family agent; acceptance_status: provisional. No independent reproduction. File:line references below refer to the initially exported report; post-review handoff metadata may shift document lines.

## S29 integrity audit — **WARN**

No fake GT, self-normalization, phantom result, or dead official-metric path was found. The warning is about claim scope: one seed on repeatedly exposed DanceTrack `val25`, without hidden-test, second-benchmark, or multiseed confirmation. The report discloses this correctly, so this is not an integrity failure.

| Check | Status | Evidence |
|---|---|---|
| A. GT provenance | PASS | Inference constructs image-only datasets and does not load GT ([scripts/s29_eval.py:97](/home/imc/yzy/MOT/scripts/s29_eval.py:97), [scripts/s29_eval.py:106](/home/imc/yzy/MOT/scripts/s29_eval.py:106)); GT is hash-checked and introduced only for offline TrackEval/CLEAR ([scripts/s29_scoring.py:25](/home/imc/yzy/MOT/scripts/s29_scoring.py:25), [scripts/s29_scoring.py:39](/home/imc/yzy/MOT/scripts/s29_scoring.py:39)). Auxiliary visibility labels are explicitly GT-geometry proxies used during training ([scripts/s29_adapter.py:139](/home/imc/yzy/MOT/scripts/s29_adapter.py:139), [README.md:21](/home/imc/yzy/MOT/reports/feasibility/s29_e2e_motip_vda_adapter_train40_20261209/README.md:21)). |
| B. Units/normalization | PASS | HOTA/DetA/AssA are official threshold means converted once to 0–100 points; IDF1/MOTA likewise, while counts remain integers ([scripts/run_s15_motip.py:681](/home/imc/yzy/MOT/scripts/run_s15_motip.py:681)). Export uses TrackEval’s `COMBINED_SEQ`, not a per-video mean or model-output denominator ([scripts/run_s15_motip.py:728](/home/imc/yzy/MOT/scripts/run_s15_motip.py:728), [scripts/s29_report.py:36](/home/imc/yzy/MOT/scripts/s29_report.py:36)). No performance-score self-normalization found. |
| C. Raw evidence/agreement | PASS | Completion records six conditions ×25 sequences ([execution_complete.json:2](/media/imc/data/mot-data/runs/s29_e2e_motip_vda_adapter_train40_20261209/execution_complete.json:2)); final bundle contains official combined values and all six conditions ([bundle.json:3](/media/imc/data/mot-data/runs/s29_e2e_motip_vda_adapter_train40_20261209/official/final/bundle.json:3), [bundle.json:3844](/media/imc/data/mot-data/runs/s29_e2e_motip_vda_adapter_train40_20261209/official/final/bundle.json:3844)). Direct comparison found all 1,404 exported metric cells equal to the bundle; comparison against raw TrackEval detailed CSVs differed by at most `2.96e-6` points from CSV precision, with all count cells exact. Source hashes are frozen ([runtime_lock.json:3](/media/imc/data/mot-data/runs/s29_e2e_motip_vda_adapter_train40_20261209/runtime_lock.json:3)); final checkpoint paths and recorded hashes agree across fit records and the artifact index ([E2E_MOTIP_BASE_FT.json:4](/media/imc/data/mot-data/runs/s29_e2e_motip_vda_adapter_train40_20261209/full_fit/E2E_MOTIP_BASE_FT.json:4), [artifacts.json:643](/home/imc/yzy/MOT/reports/feasibility/s29_e2e_motip_vda_adapter_train40_20261209/artifacts.json:643)). |
| D. Metric execution | PASS | The scoring path calls official TrackEval, reconstructs CLEAR events, requires per-sequence event counts to equal official IDSW, and writes both outputs ([scripts/s29_scoring.py:39](/home/imc/yzy/MOT/scripts/s29_scoring.py:39), [scripts/s29_scoring.py:50](/home/imc/yzy/MOT/scripts/s29_scoring.py:50), [scripts/s29_scoring.py:67](/home/imc/yzy/MOT/scripts/s29_scoring.py:67)). The execution log records HOTA/CLEAR/Identity over four final trackers ×25 sequences ([s29_c_final_scoring.log:2](/media/imc/data/mot-data/runs/s29_e2e_motip_vda_adapter_train40_20261209/s29_c_final_scoring.log:2)). No declared S29 primary metric was found to be dead code. |
| E. Scope/freezing/claims | WARN | Gates, fixed protocols, final-checkpoint selection, and stop rule were predeclared ([protocol.yaml:160](/home/imc/yzy/MOT/manifests/protocols/s29_e2e_motip_vda_adapter_train40_20261209.yaml:160), [protocol.yaml:208](/home/imc/yzy/MOT/manifests/protocols/s29_e2e_motip_vda_adapter_train40_20261209.yaml:208)); the threshold amendment occurred before S29 benchmark/full-fit results ([protocol.yaml:235](/home/imc/yzy/MOT/manifests/protocols/s29_e2e_motip_vda_adapter_train40_20261209.yaml:235)). The numerical gate correctly failed ([decision.json:5](/home/imc/yzy/MOT/reports/feasibility/s29_e2e_motip_vda_adapter_train40_20261209/decision.json:5)). However, prior `val25` exposure, seed 13 only, and no test/second benchmark limit the result to a bounded within-run comparison ([protocol.yaml:69](/home/imc/yzy/MOT/manifests/protocols/s29_e2e_motip_vda_adapter_train40_20261209.yaml:69), [README.md:16](/home/imc/yzy/MOT/reports/feasibility/s29_e2e_motip_vda_adapter_train40_20261209/README.md:16), [README.md:21](/home/imc/yzy/MOT/reports/feasibility/s29_e2e_motip_vda_adapter_train40_20261209/README.md:21)). |
| F. Evaluation types | PASS | Official HOTA/AssA/IDF1/CLEAR and event diagnostics: `real_gt`, offline. Inference, prefix, and efficiency checks: `engineering_no_gt`. Visibility/cut-paste labels: `training_only_gt_geometry_and_synthetic_proxy`. No human, simulation-only, or self-supervised evaluation. |

Direct checks also found 150 tracker files, 81,456 rank-log updates, and all 466 indexed artifacts present with matching sizes. The completion verifier reports hashing all 150 trajectories and 466 artifacts ([s29_e_verification.log:1](/media/imc/data/mot-data/runs/s29_e2e_motip_vda_adapter_train40_20261209/s29_e_verification.log:1)). I did not independently rehash the large checkpoints or rerun training/inference/evaluation. Upstream checkpoint training-data provenance remains documentary rather than cryptographically attested ([preflight.json:10](/media/imc/data/mot-data/runs/s29_e2e_motip_vda_adapter_train40_20261209/preflight.json:10)).

```json
{
  "audit_skill": "experiment-audit",
  "verdict": "WARN",
  "reason_code": "bounded_single_seed_reused_val_scope",
  "review_independence": "same-family",
  "acceptance_status": "provisional",
  "scope": "completion handoff audit; no independent reproduction",
  "checks": {
    "A_gt_provenance": "PASS",
    "B_score_normalization_and_units": "PASS",
    "C_result_existence_and_agreement": "PASS",
    "D_metric_execution_and_dead_code": "PASS",
    "E_scope_freezing_selection_and_claims": "WARN",
    "F_evaluation_type": "PASS"
  },
  "evaluation_types": {
    "official_trackeval_and_clear": "real_gt",
    "case_diagnostics": "real_gt_offline_descriptive",
    "inference_prefix_and_profiles": "engineering_no_gt",
    "visibility_auxiliary_labels": "training_only_gt_geometry_and_synthetic_proxy"
  },
  "direct_checks": {
    "metric_cells_bundle_vs_report_exact": 1404,
    "raw_trackeval_cells_checked": 1404,
    "max_raw_csv_rounding_difference_points": 0.000002952041626258506,
    "tracker_files_present": 150,
    "artifact_records_present_with_matching_size": 466,
    "source_hashes_match_runtime_lock": true,
    "decision_deltas_recomputed_exactly": true
  },
  "limitations": [
    "Large checkpoint hashes were not independently recomputed; recorded hashes agree across fit records and artifact metadata.",
    "No training, inference, or evaluation was rerun.",
    "Initial upstream checkpoint dataset provenance lacks cryptographic attestation.",
    "Newly added CLAIMS_FROM_RESULTS files were outside this evidence audit and were handled by the separate claim reviewer."
  ]
}
```
