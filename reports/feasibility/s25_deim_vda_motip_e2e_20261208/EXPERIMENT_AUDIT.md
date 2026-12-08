# S25 完整性与工程审计 (`EXPERIMENT_AUDIT`)

- **Run ID**: `s25_deim_vda_motip_e2e_20261208`
- **Terminal Outcome**: `DETECTOR_GATE_NOT_MET`（Stage B hard stop；Stage C association training/eval not started）
- **Audit Mode & Status**: **WARN (Workspace / Deterministic Reconciliation)** — reconciled from machine receipts, logs, scripts, and `verify_s25_report.py`. `checks.json` records `hands_off_independent_reproduction: "NOT_RUN"`; no separate cross-family audit subagent or independent rerun was executed.
- **Git Anchor at Run Start**: `921fb1e0cbca34f52b979aeb3722aac2b39b0414` (`921fb1e`), paired with `runtime_lock.json` script/dependency locks.

## 1. 硬件、数据与隔离检查

| Audit Item | Verdict | Observed Evidence |
| --- | --- | --- |
| GPU safety (`0` / `5` exclusion) | PASS | Stage A/B ran on physical GPUs `1,2,3,4,6,7`; physical GPU `0` (desktop) and quarantined GPU `5` were excluded. Single-card checks ran on GPU `1`. |
| Stage A0 backup integrity | PASS | Verified in [backup_verification.json](backup_verification.json) against `SHA256SUMS.txt`: core `mot_core_thesis_bundle_20261208.tar.gz` (`719,021,890` B, `935` members, SHA256 `072e127d5244244e69c09c4dc76ce68baec34485433c173513d380273afb5832`) and aux `mot_optional_aux_weights_and_dets_20261208.tar.gz` (`2,395,488,703` B, `395` members, SHA256 `ebdbb63d035365c8228be1844922a7b255595c39fe3092bb00e50f6071919eaf`). |
| Weight & split isolation | PASS | Upstream DEIM commit `09d35d53d39ee3145a1e61e3a989b28b9468d1dd`, COCO D-FINE-L 640 weights `deim_dfine_hgnetv2_l_coco_50e.pth` (`126,125,711` B, SHA256 `a9ac1f9bf51a41a7ec02c373c85e0109f84908dde11d80759b43248dcb638baa`), class projection (`81->2` denoising embed, `80->1` score heads). Trained only on DanceTrack `train40` (`41,796` frames), disjoint from `val25` (`25,508` frames); `test35` and `SportsMOT` untouched. |
| GT boundary (smoke / profile) | PASS | `s25_stage_a_association_v1` (`220` engineering frames / `200`-frame physical truncation prefix, `704` rows) and `detector_gpu1_profile.json` (`dancetrack0004`, `1,183` frames) both record `gt_read: false`. |

## 2. 训练、评测与失败尝试记录

- **Preserved Failed Attempt (`WARN / Disclosed`)**: Initial detector smoke `s25_stage_a_detector100_v1` aborted and is preserved under `guards/`, excluded from all Stage B metrics.
- **Passing Stage A Checks**:
  - `s25_stage_a_detector100_v2`: 6 GPUs (`1,2,3,4,6,7`), `100` steps/rank, `elapsed 78.07s` (`468.40 gpu_seconds`).
  - `s25_stage_a_association_v1`: GPU `1`, `64.93s`, `E2E_BASE` `17,970,240` params vs `E2E_OUR` `18,251,137` params (`+1.563%`, within `<= ±5%` budget).
- **Stage B Detector Training (`s25_stage_b_v1`)**: `12` epochs, `bf16`, `SyncBatchNorm`, `seed=13`, EMA, fixed final epoch-12 checkpoint (verified CPU reload via `torch.equal`), `20,904` steps/rank across `6` ranks = `125,424` continuous finite optimizer steps (`0` non-finite steps), `exposure=83592`, wall `~11,916.8s`, rank 0 epoch 12 `mean_loss=18.5628`. See [learning_curves.csv](learning_curves.csv).
- **Total Run Compute (`terminal.json`)**: `4.464609` wall hours, `20.455978` GPU hours (within `14.0h` / `80.0 GPUh` hard cap), `ended_at = 2026-12-08T22:34:34.038747+08:00`, `failure = null`.

## 3. 必须披露的限制与未执行项

1. **No Independent Cross-Family Audit / Rerun**: `checks.json` sets `hands_off_independent_reproduction: "NOT_RUN"`. All numbers here reflect deterministic reconciliation via [checks.json](checks.json), [diagnostics.json](diagnostics.json), and `verify_s25_report.py`.
2. **Threshold Selection Scope on `val25`**: `Stage B` tested 3 prespecified score cutoffs (`0.30, 0.45, 0.60`) on `val25`; the pure-motion control `DEIM_OCSORT_BYTE` (`HOTA 52.294147`, `DetA 73.446923`, `AssA 37.396947`) uses the best `val25` cutoff (`0.60`), so it is a calibrated `val25` detector-gate diagnostic rather than an out-of-sample tracking claim.
3. **Runtime Compatibility Shims**: Recorded in `runtime_lock.json`, `s25_detector.py` maps PyTorch `ConvertBoxes/ConvertPILImage` (`_transform -> transform`) and disables `av` (`sys.modules['av'] = None`) without modifying upstream DEIM source behavior on disk.
4. **Stage C Unexecuted**: Because static `DetA` stopped at `78.582407 < 79.5`, Stage C (`E2E_BASE` vs `E2E_OUR`) did not run and produces no association claims.
