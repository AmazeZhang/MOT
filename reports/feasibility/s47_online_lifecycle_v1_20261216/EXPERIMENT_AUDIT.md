# S47 Independent Read-Only Experiment Audit (`s47_online_lifecycle_v1_20261216`)

- **Audit Verdict:** `PASS_WITH_CAVEATS`
- **Audit Mode:** Strict CPU-only (`CUDA_VISIBLE_DEVICES=""`) read-only inspection and independent hash/CSV/JSON/NPZ/source verification against [`docs/a2a/S47_ONLINE_LIFECYCLE_TASK.md`](../../../docs/a2a/S47_ONLINE_LIFECYCLE_TASK.md), [`manifests/protocols/s47_online_lifecycle_v1_20261216.yaml`](../../../manifests/protocols/s47_online_lifecycle_v1_20261216.yaml), and [`docs/experiment_reporting.md`](../../../docs/experiment_reporting.md). Zero GPUs were probed and zero files were modified.
- **Independent Reproduction:** `independent_reproduction: NOT_RUN` (verified persisted Stage A0/A1 artifacts, source scripts, repair snapshots/patch, logs, `S0_0020_full.npz` vs `S36` cache, lock checksums, and ran [`scripts/s47_recompute_from_table.py`](../../../scripts/s47_recompute_from_table.py) without re-executing Stage A1 GPU kernels).

---

## 1. Stage A0 CPU-Only Locks, Inputs, Fixtures & Historical 24-Hash Parity (`PASS`)

- **CPU-Only Execution & Budget (`evidence/stage_a0_summary.json`):** `scripts/s47_stage_a0.py` enforces `CUDA_VISIBLE_DEVICES=""` before imports; recorded `decision: "PASS_TO_A1"`, `passed: true`, `gpu_probed: false`, `gpu_hours: 0.0`, `gt_read: false`, `wall_seconds: 5.648` (`<= 14,400s`), `new_disk_gib: 5.6e-05` (`<= 1.0 GiB`), and `max_rss_mib: 1191.27` (`<= 65,536 MiB`).
- **28/28 Repository Locks (`evidence/runtime_lock.json` vs `RUN/stage_a0/stage_a0_lock.json`):** Independently re-verified all `28` protocol lock entries against `git show HEAD:<path>` and LF-normalized SHA-256 (`28/28` exact match). `24/28` match working-tree bytes directly; `4/28` (`reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/{aggregate_metrics,per_sequence_metrics}.csv` and `reports/diagnostics/s40_m3_output_controls_v1_20261215/{aggregate_metrics,per_sequence_metrics}.csv`) differ on disk solely due to CRLF line endings while matching `git HEAD` and LF-normalized SHA-256, as permitted by the protocol.
- **Weights, Detector, MIX & Evaluator Locks:** Independently verified:
  - SAM 2.1 Large weights (`sam2.1_hiera_large.pt`): `898,083,611` bytes, `sha256 = 2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318`.
  - YOLOX-X detector checkpoint (`final.pth`): `sha256 = 72e3803d345f4b5ecb192cbc1b7bdee41c58bdd7ae63bfaa9b3f24a0a99693b2`.
  - S40 `fit_summary.json`: `sha256 = 71a3abb16f711c4c1409f35ee25ee148a0aa1b056ba541cfac7eefcb8950fe0a`, `analytic.MIX.clamped_alpha = 0.9076528040395438`.
  - TrackEval parent Git commit: `ffc0e905ac196a603027eca8d18fb0dff48c8bcc`.
- **8/8 `motion_dev` Sequence Integrity (`7,565` Frames):** Verified all `8` sequences (`dancetrack0012, 0020, 0024, 0033, 0037, 0044, 0053, 0086`, totaling `7,565` frames) against `s44_exchange_credit_v1_20261215/evidence/stage_a_lock.json`, `seqinfo.ini`, `img1/*.jpg` counts + `RUN/stage_a0/source_images_manifest.json` (`listing_sha256` and sentinel image SHA-256s), S26 detector caches (`summary.json` with `gt_read: false`, `index.npz`, `boxes.bin`), and S36 `.npz` caches. Verified `evidence/coverage_plan.csv` contains `88` rows (`11` arms × `8` sequences = `83,215` expected frames).
- **Offline Fixtures & 24/24 Historical S42-004 Hashes:** Re-executed `run_all_lifecycle_fixtures()` (`manifests/fixtures/s47_lifecycle_v1.json`) and `verify_s42_004_historical_24_hashes()` on CPU:
  - Fixtures (`evidence/fixture_checks.json`): `passed: true` (`birth_rows_checked: 7`, `same_frame_checked: 5`, `memory_cases_checked: 3`, `overlap_cases_checked: 4`, `arbitration_cases_checked: 5`, `factorial_checked: true`).
  - Historical 24 hashes (`evidence/historical_24_hashes.json`): `passed: true`, `verified_hashes_count: 24` exact SHA-256 matches across all `8` sequences for `MIX`, `DET`, and `MK3` against `S42-004` (`stage_r2_prediction_lock.json`), plus `S0_RAW` hashes recorded.

---

## 2. Stage A1 Preflight, Compatibility Repair, Divergence Diagnosis & Stop (`PASS_WITH_CAVEATS`)

- **GPU Safety & Targeted Preflight (`evidence/preflight.json`, `RUN/stage_a1/hardware_preflight.json`):** Verified `allowed_order = [1, 2, 3, 4, 6, 7]`, `forbidden_never_probed = [0, 5]`, and `probed_by_uuid` contains ONLY keys `{1, 2, 3, 4, 6, 7}` matching `s33_vg_fsca_fast_slow_and_fdta_sota_20261211/hardware_preflight.json`. Physical GPUs `0` and `5` were never probed or used. Selected `selected_first_idle`: physical GPU `1` (`0000:35:00.0`, `GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e`) ONLY.
- **Attempt `r0` & Single Compatibility Repair (`repair_001`):**
  - `attempt_stage_a1_r0.json` (`stage_a1_parity_smoke`): `status: FAILED`, `wall_seconds: 38.6394`, `exit_code: 1`, `cuda_visible_devices: GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e`, `log_sha256: 1ffa9c6e711f71e7484c21020906d1db7ece472dc8426027e924693bdb3dceb7` (verified on disk; failed with PyTorch 2.5 `register_forward_hook(..., with_kwargs=True)` 4-argument `TypeError`).
  - `repair_001.json` & `repair_001.patch` (`patch_sha256: 9152c25e9b9e6adbb32d442aacfcdfb730c9025fb522276a8e4780bc0963f79d`): Independently verified pre-repair snapshots `RUN/repairs/s47_parity_r0.py` (`8c92f7de...`) and `RUN/repairs/s47_stage_a1_r0.py` (`a70a95c9...`) match `pre_hashes`, current `scripts/s47_parity.py` (`36384a5c...`) and `scripts/s47_stage_a1.py` (`a9ec828c...`) match `post_hashes`, and `diff -u` reproduces `repair_001.patch` (4-arg `_hook(_mod, args, kwargs, result)`, per-call `sdpa_kernel(SDPBackend.MATH)`, and `stage_a1_parity_smoke_r1` `supersedes` logging).
- **Attempt `r1` (`stage_a1_parity_smoke_r1`) & Early Exit at `s47_parity.py:348`:**
  - `RUN/stage_a1/attempt_stage_a1.json`: `status: FAILED`, `wall_seconds: 327.6973`, `exit_code: 1`, `supersedes: stage_a1_parity_smoke`, `log_sha256: 9c9d3018f4e05a8fb5b16191655b7ebf53bbdaf5e48c35952720d63ac1e59760` (verified on disk). Total Stage A1 budget consumed: `366.3367s`, `0.101760 GPUh` (`<= 0.60 GPUh`).
  - **Missing Intermediate Stage A1 Artifacts:** Confirmed that `RUN/stage_a1/parity_fp32_bf16.json`, `RUN/stage_a1/smoke_and_projection.json`, `RUN/stage_a1/stage_a1_summary.json`, `evidence/parity.csv`, `evidence/smoke.json`, and `evidence/projection.json` were **NOT written on disk** because `_worker_main` exited on `AssertionError` at `scripts/s47_parity.py:348` before reaching `scripts/s47_stage_a1.py:94-129`. Accordingly, `README.md`'s statement that `r1` passed S0 297-step parity, `K={1,2,4,6}` FP32+BF16 multi-anchor parity, and A1 edge tests is **inferred from sequential control flow** in `scripts/s47_stage_a1.py:67-77` reaching `run_a1_smoke_and_projection` (line 77), rather than backed by a persisted `parity_fp32_bf16.json` or `parity.csv` file (`fixture_checks.json` records `a1_edge_tests: null`).
- **Independent CPU Verification of `S0_0020` Divergence (`evidence/stage_a1_s0_0020_divergence.json`):**
  - Directly compared `RUN/stage_a1/smoke/S0_0020_full.npz` (`18,476` rows), `RUN/stage_a1/smoke/S0_0020_prefix200.npz`, and `S36` `dancetrack0020.npz` (`18,423` rows):
    - Frames `1..95`: bit-for-bit identical (`equal=True, max_diff=0.0`) across all `15` shared keys (`frames, tids, modal_boxes, det_boxes, has_det, det_conf, scores, nu, ell, miou, roll_wh, nbr_boxes, has_nbr, obj_ptrs, img_wh`).
    - Prefix invariance: `S0_0020_prefix200.npz` matches `S0_0020_full.npz` (`frames <= 200`) identically.
    - First divergence at `frame = 96`, `tid = 38`: `s47_ell = -0.392578125` (`<= 0.0`, `has_det = 1`, `det_conf = 0.6109739542007446`) vs `s36_ell = 19.625`; `s47_modal_box = [963.7163696289062, 457.083740234375, 1026.614501953125, 658.2241821289062]` vs `s36_modal_box = [967.5, 464.0625, 1020.0, 645.46875]`.
    - Rendering `S0_0020_full.npz` reproduces `RAW` SHA-256 `62e6a77a70b3abb26e608104819c53e4db96ca3c089fbfdb4a3c00d25e1742d8`, matching `attempts/stage_a1_parity_smoke_r1.log`.
    - Confirmed source root cause: `scripts/s47_engine.py:880-920` omitted the `scripts/s36_engine.py:782-808` block that re-prompts active high-confidence (`>= tau_det`) matched tracks with `sam.track_step(..., is_init_cond_frame=True)` when `not has_mask` (`cur_ell <= 0.0`), instead falling directly into the `elif tr.matched_det_box is not None:` detection-box fallback (`scripts/s47_engine.py:907-915`).
  - Per protocol `compatibility_repairs: 1`, stopping after `r1` without a second code retry and recording `INCONCLUSIVE` is compliant.

---

## 3. Stages B & C Strictly `NOT_RUN`, Recompute Script & Manifest Integrity (`PASS`)

- **Stages B & C Absent:** Confirmed `/media/imc/data/mot-data/runs/s47_online_lifecycle_v1_20261216/stage_b` and `stage_c` do **not** exist, `attempts.json` contains only `[stage_a0, stage_a1_parity_smoke, stage_a1_parity_smoke_r1]`, and `checks.json` records `stage_b_executed: false`, `stage_c_executed: false`, `dev8_gt_read: false`.
- **Metric Table Coverage & Missingness (`aggregate_metrics.csv`, `per_sequence_metrics.csv`):**
  - `aggregate_metrics.csv`: `34` rows (`11 × 3 + REF_MK3`), `0` duplicate keys, all `status = NOT_RUN`, all `9` metric cells blank, `missing_reason = NOT_RUN_STOPPED_AT_STAGE_A1_INCONCLUSIVE`.
  - `per_sequence_metrics.csv`: `272` rows (`34 × 8`), `0` duplicate keys, all `status = NOT_RUN`, all `9` metric cells blank, `missing_reason = NOT_RUN_STOPPED_AT_STAGE_A1_INCONCLUSIVE`.
- **Read-Only Recompute Entrypoint:** Executed `CUDA_VISIBLE_DEVICES="" /media/imc/data/mot-data/envs/s01-motip/bin/python /home/imc/yzy/MOT/scripts/s47_recompute_from_table.py`, returning exit code `0` with `{"status": "PASS", "mode": "INCONCLUSIVE_STOP_AT_A1", "decision": "INCONCLUSIVE", "artifacts_verified": 24, "agg_not_run_rows": 34, "seq_not_run_rows": 272}`.
- **Manifest & Source Hashes:**
  - `artifacts.json`: `24/24` Git report files verified for exact byte size and SHA-256 (`missing_artifacts: []`, `0` unlisted files).
  - `evidence/source_hashes.json`: `11/11` `scripts/s47_*.py` files match exact disk SHA-256.

---

## 4. Caveats & Disclosures

1. **`independent_reproduction: NOT_RUN`:** Audit relies on persisted outputs, logs, NPZs, locks, and CPU read-only verification rather than re-running Stage A1 on GPU.
2. **Unpersisted Stage A1 Parity & Telemetry Details:** Because `stage_a1_parity_smoke_r1` aborted at `scripts/s47_parity.py:348`, `parity_fp32_bf16.json`, `smoke_and_projection.json`, `stage_a1_summary.json`, `evidence/parity.csv`, `evidence/smoke.json`, and `evidence/projection.json` were not written; thus `S0` 297-step parity, `K={1,2,4,6}` FP32/BF16 numerical deltas, and A1 edge-test execution are inferred only from control flow reaching `scripts/s47_stage_a1.py:77`, and Stage A1 `peak_vram_gib` / `max_rss_mib` are recorded as `NOT_RECORDED_FAILED_BEFORE_SUMMARY`.
3. **Working-Tree CRLF & Untracked Scripts:** `4/28` S40/S42 CSV locks match via LF-normalization + `git HEAD` SHA-256 (`exact_disk_match: false`) due to CRLF line endings; `evidence/git_dirty.diff` is `0` bytes because all `11` `scripts/s47_*.py` scripts are untracked relative to `code_commit = 09da7602f33ac681ae5e305d5cafd37b2a542e58` (all `11` are SHA-256-locked in `evidence/source_hashes.json`, with pre-repair snapshots in `RUN/repairs/`).
4. **Minor Schema / Handoff Divergences vs `docs/experiment_reporting.md`:** `checks.json` uses flat boolean flags rather than per-check `{name, status, command, evidence, scope}` entries; `artifacts.json` indexes only the `24` Git bundle files (server artifact paths/hashes are split across `attempts.json`, `repair_001.json`, and `runtime_lock.json`); `run_manifest.json` records `status: "STOPPED"` (with `decision: "INCONCLUSIVE"`); `CLAIMS_FROM_RESULTS.md`, `EXPERIMENT_AUDIT.md`, and global handoff updates (`reports/README.md`, `docs/progress_log.md`, `docs/a2a/LATEST.md`) remain to be finalized.
