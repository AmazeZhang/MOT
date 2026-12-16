# S47 Round 1 Claims & Evidence Boundary (`s47_online_lifecycle_v1_20261216`)

**Verification Basis:** Direct read-only inspection of `manifests/protocols/s47_online_lifecycle_v1_20261216.yaml`, `docs/a2a/S47_ONLINE_LIFECYCLE_TASK.md`, `scripts/s47_stage_a0.py`, `scripts/s47_stage_a1.py`, `scripts/s47_parity.py`, `scripts/s47_engine.py`, `scripts/s36_engine.py` (lines `782–808`), `scripts/s47_export.py`, and `reports/feasibility/s47_online_lifecycle_v1_20261216/{README.md,findings.json,diagnostics.json,checks.json,omissions.json,run_manifest.json,aggregate_metrics.csv,per_sequence_metrics.csv,evidence/{stage_a0_summary.json,stage_a1_s0_0020_divergence.json,repair_001.json,repair_001.patch,attempts.json,resources.csv,fixture_checks.json,preflight.json,historical_24_hashes.json,stage_a1_parity_smoke.log,stage_a1_parity_smoke_r1.log}}`.

- **Authoritative Run:** `s47_online_lifecycle_v1_20261216` (`code_commit`: `09da7602f33ac681ae5e305d5cafd37b2a542e58`; `protocol_sha256`: `5e5a59d2abbaa629d173558f6ae008d4d667d411955e2cf7f0ff5982c70e5e4b`; `deviations`: `[]`).
- **Execution Status & Decision:** `status = STOPPED` | `final_stage = A1` | **`decision = INCONCLUSIVE`** (Stage A0 `PASS_TO_A1`; Stage A1 stopped at `r1` after exhausting `compatibility_repairs: 1`; Stages B and C `NOT_RUN`; `dev8_gt_read = false`).
- **Aggregate / Per-Sequence Coverage:** `0 / 34` aggregate conditions and `0 / 272` per-sequence evaluations executed; all `34` rows in `aggregate_metrics.csv` and all `272` rows in `per_sequence_metrics.csv` remain `status = NOT_RUN` with `missing_reason = NOT_RUN_STOPPED_AT_STAGE_A1_INCONCLUSIVE`.

---

## 1. Permitted Engineering Findings (Strictly Grounded in Persisted Evidence)

### 1.1 Stage A0 Verification (`PASS_TO_A1`, CPU-Only)
- **Attempt & Runtime Integrity:** `stage_a0` (`2026-12-16T22:11:50.590818+08:00` to `2026-12-16T22:11:56.238846+08:00`) completed with `exit_code = 0`, `passed = true`, `gpu_probed = false`, `gpu_hours = 0.0`, and `gt_read = false` (`evidence/stage_a0_summary.json`).
- **Locks, Inputs, and Historical Hashes:** Verified `28 / 28` protocol repository locks, locked `8` `motion_dev8` sequences totaling `7,565` frames (`dancetrack0012`: `1203`, `dancetrack0020`: `583`, `dancetrack0024`: `763`, `dancetrack0033`: `803`, `dancetrack0037`: `1203`, `dancetrack0044`: `1203`, `dancetrack0053`: `1204`, `dancetrack0086`: `603`) against `S44` `stage_a_lock.sequences_40`, `S26` detection integrity (`gt_read = false`), and `S36` caches, and matched `24 / 24` historical `S42-004` `MIX/DET/MK3` file hashes (`evidence/historical_24_hashes.json`).
- **Offline Lifecycle Fixtures:** All offline checks in `manifests/fixtures/s47_lifecycle_v1.json` passed (`birth_rows_checked = 7`, `same_frame_checked = 5`, `memory_cases_checked = 3`, `overlap_cases_checked = 4`, `arbitration_cases_checked = 5`, `factorial_checked = true`), and the `88`-rollout coverage plan was locked (`planned_rollouts = 88`).

### 1.2 Exact Resource Accounting & GPU Safety Across `A0` + `A1 (r0)` + `A1 (r1)`
| Stage / Attempt | Status (`exit_code`) | Window (`+08:00`) | Device Selection | Wall (`s`) | GPU (`GPUh`) | New Disk (`GiB`) | Max RSS (`MiB`) / Peak VRAM (`GiB`) |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| `A0` (`stage_a0`) | `COMPLETED` (`0`) | `22:11:50.590818` – `22:11:56.238846` | `CPU_ONLY` | `5.648` | `0.0` | `0.000056` | `1191.27` / `0.0` |
| `A1 r0` (`stage_a1_parity_smoke`) | `FAILED` (`1`) | `22:12:09.196893` – `22:12:47.836278` | `phys:1` (`GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e`) | `38.6394` | `0.010733` | (included in A1) | `NOT_RECORDED_FAILED_BEFORE_SUMMARY` |
| `A1 r1` (`stage_a1_parity_smoke_r1`) | `FAILED` (`1`) | `22:13:27.268387` – `22:18:54.965758` | `phys:1` (`GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e`) | `327.6973` | `0.091027` (`327.6973/3600`) | (included in A1) | `NOT_RECORDED_FAILED_BEFORE_SUMMARY` |
| **Stage A1 Subtotal** | `FAILED` | `22:12:09.196893` – `22:18:54.965758` | `phys:1(GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e)` | **`366.3367`** | **`0.10176`** (`<= 0.60`) | **`0.010484`** | `NOT_RECORDED_FAILED_BEFORE_SUMMARY` |
| **Executed Total (`A0 + A1`)** | `STOPPED` | `22:11:50.590818` – `22:18:54.965758` | `CPU_ONLY` + `phys:1` | **`371.9847`** (`0.1033h <= 10h`) | **`0.10176`** (`<= 6.00`) | **`0.010540`** (`<= 25`) | — |

- **GPU Allowlist & Quarantine Compliance:** Targeted UUID preflight (`evidence/preflight.json`) probed only the allowed set `[1, 2, 3, 4, 6, 7]` (`forbidden_never_probed: [0, 5]`), found all 6 idle, and executed both A1 workers strictly on physical GPU `1` (`0000:35:00.0`, `GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e`) via `CUDA_VISIBLE_DEVICES`.
- **Stage A1 `r0` Failure & `repair_001` Consumption:** `stage_a1_parity_smoke` (`r0`) failed with `TypeError: run_multi_anchor_parity.<locals>._hook() takes 3 positional arguments but 4 were given` (`evidence/stage_a1_parity_smoke.log`), because PyTorch 2.5 `register_forward_hook(..., with_kwargs=True)` invokes `(module, args, kwargs, result)`. This consumed the single permitted compatibility repair (`repair_001_api_hook_and_sdpa_ctx`, `patch_sha256`: `9152c25e9b9e6adbb32d442aacfcdfb730c9025fb522276a8e4780bc0963f79d`), updating `_hook(_mod, args, kwargs, result)` and per-call `sdpa_kernel(SDPBackend.MATH)` in `scripts/s47_parity.py`, plus superseded retry naming (`_r1`) in `scripts/s47_stage_a1.py`.

### 1.3 Stage A1 `r1` Failure & CPU Root-Cause Diagnosis (`S0_0020_full.npz` vs `S36`)
- **Smoke Assertion Failure (`r1`):** `stage_a1_parity_smoke_r1` aborted at `scripts/s47_parity.py:348` with `AssertionError: S0 0020 smoke RAW sha mismatch: 62e6a77a70b3abb26e608104819c53e4db96ca3c089fbfdb4a3c00d25e1742d8 vs f2a9dc76a1234f6439edc467f06be3f7be03b7842595df2b74829152452e20cb` (`evidence/stage_a1_parity_smoke_r1.log`).
- **Frame `1..95` Parity & Frame `96` Divergence (`evidence/stage_a1_s0_0020_divergence.json`, `findings.json`, `diagnostics.json`):**
  - Within `S47`, the independent 200-frame prefix cache (`S0_0020_prefix200.npz`) matches frames `<= 200` of `S0_0020_full.npz` identically (`prefix200_exact_match_within_s47 = true`).
  - Comparing `S0_0020_full.npz` (`18,476` rows) against the locked `S36` `dancetrack0020.npz` cache (`18,423` rows) shows exact frame/tid/box parity across frames `1..95` (`exact_parity_frames = "1..95"`).
  - The first divergence occurs at **`frame = 96`, `tid = 38`** (`s47_has_det = 1`, `s36_has_det = 1`):
    - **`S47`:** `ell = -0.392578125`, `modal_box = [963.7163696289062, 457.083740234375, 1026.614501953125, 658.2241821289062]`
    - **`S36`:** `ell = 19.625`, `modal_box = [967.5, 464.0625, 1020.0, 645.46875]`
- **Verified Source Root Cause (`scripts/s47_engine.py` vs `scripts/s36_engine.py:782-808`):**
  - In `scripts/s36_engine.py:782-808`, when an active (non-`recovered_lost_tids`) track has a high-confidence matched detection (`tr.matched_det_box is not None and tr.matched_det_conf >= cfg.tau_det`) and `not has_mask` (defined at `s36_engine.py:780` as `tr.last_modal_box is not None and tr.cur_ell > 0.0`), `S36` re-prompts SAM (`sam.track_step(..., is_init_cond_frame=True, point_inputs=pt, ...)`), updating `prop_outs[tid]`, `raw_masks[tid]`, `tr.cur_ell`, `tr.cur_obj_ptr`, and `tr.last_modal_box`.
  - In `scripts/s47_engine.py:879-920`, this re-prompt block is omitted: at frame `96`, `tid = 38` propagated with `cur_ell = -0.392578125 <= 0.0` (`has_mask = False`), so `S36` re-prompted (`ell -> 19.625`) whereas `S47` skipped re-prompting and fell through to the `elif tr.matched_det_box is not None` fallback (`s47_engine.py:907-915`), causing subsequent trajectory divergence (`18,476` vs `18,423` total rows).

### 1.4 Protocol Compliance of Stopping as `INCONCLUSIVE`
- `manifests/protocols/s47_online_lifecycle_v1_20261216.yaml` enforces `resources.total.compatibility_repairs: 1`, `resources.fail` ("Stop and preserve on ... engineering failure"), and `evaluation.decision` ("Missing integrity, essential evidence, or budget => INCONCLUSIVE").
- Because `repair_001` had already been consumed by `r0` and fixing the omitted `s36_engine.py:782-808` re-prompt logic would require modifying `scripts/s47_engine.py` (a second code edit and an engine-logic fix, not a compatibility shim), halting immediately at Stage A1 with `status = STOPPED`, `final_stage = A1`, `decision = INCONCLUSIVE`, and `NOT_RUN` metrics strictly obeys the frozen protocol.

### 1.5 Persisted Artifacts vs. Unpersisted Control-Flow Inferences
- **Persisted and directly auditable:** `stage_a0` JSON/CSV artifacts, `evidence/preflight.json`, `evidence/repair_001.{json,patch}`, `evidence/attempts.json`, `evidence/resources.csv`, `evidence/stage_a1_parity_smoke.log`, `evidence/stage_a1_parity_smoke_r1.log`, `evidence/stage_a1_s0_0020_divergence.json`, and run-disk `stage_a1/smoke/{S0_0020_full.npz,S0_0020_prefix200.npz,S0_0020_full_ledger.json.gz}`.
- **NOT persisted (`omissions.json`):** `parity_fp32_bf16.json`, `parity.csv`, `smoke.json`, `projection.json`, `stage_a1_summary.json`, `S7_0020_full.npz`, and `S7_0020_prefix200.npz` were **never written** because `scripts/s47_stage_a1.py` only exports those files at lines `94–129` after `run_a1_smoke_and_projection` returns, whereas `r1` exited at `scripts/s47_parity.py:348` (`fixture_checks.json` accordingly records `"a1_edge_tests": null`).
- **Boundary on Stage A1 sub-tests:** From the sequential control flow of `scripts/s47_stage_a1.py:67-77` and `scripts/s47_parity.py:324-348`, reaching the `AssertionError` at `s47_parity.py:348` implies only that `run_s0_parity_suite` (`line 68`), `run_multi_anchor_parity(..., "fp32")` (`line 71`), `run_multi_anchor_parity(..., "bf16")`, `run_a1_edge_tests()` (`line 75`), and the `S0` `prefix200` assertion (`line 342`) did not raise prior to line `348`. **Zero** numerical `fp32_max_diffs`, `bf16_max_diffs`, `parity.csv` per-case deltas, `S7` smoke counters/FPS, or Stage B resource projections exist as persisted evidence and **none** may be reported as measured values.

---

## 2. Strictly Prohibited Claims

The following claims are **completely unsupported and strictly prohibited** based on `s47_online_lifecycle_v1_20261216`:

1. **Zero `C`, `A`, or `M` Scientific Efficacy or Refutation Claims (没有工程证据的分支不作科学否定):**
   - Do **not** claim that causal birth (`C`), adaptive context memory (`A`), motion-guided collision arbitration (`M`), any `S1–S7` combination, any `CTI_*` control (`CTI_RELAX_ONLY`, `CTI_DYNAMIC_ONLY`, `CTI_NO_NEGATIVE`), or `REF_MK3` helps, hurts, interacts, or fails.
   - **没有工程证据的分支不作科学否定：** Stopping at Stage A1 due to an `S0` baseline engineering parity omission (`s36_engine.py:782-808`) produces **`INCONCLUSIVE`** and **NEVER** refutes the `C`, `A`, or `M` scientific hypotheses (Stages B and C were never executed).
2. **Zero Tracking Metric Claims:**
   - Do **not** quote, imply, or compare any `HOTA`, `DetA`, `AssA`, `IDF1`, `MOTA`, `IDSW`, `FP`, `FN`, or `Frag` values for any S47 arm or comparator (`dev8_gt_read = false`; Stage B `88` rollouts, Stage C `272` predictions, and TrackEval scoring were `NOT_RUN`).
3. **Zero Benchmark or Split Claims (`motion_dev8`, `val25`, `test35`, `SportsMOT`, `MOT17`):**
   - Do **not** make any performance, ranking, generalization, or expectation claim on `motion_dev8`, DanceTrack `val25`, DanceTrack `test35`, `SportsMOT`, or `MOT17`.
4. **Zero Unpersisted Stage A1 Parity / Projection Claims:**
   - Do **not** cite unpersisted `parity_fp32_bf16.json`, `parity.csv`, `smoke.json`, or `projection.json` figures (e.g., exact FP32/BF16 tensor error magnitudes, `S7` `0020` counters, FPS, peak VRAM, or Stage B projected GPUh/disk) as verified measurements; only the sequential non-failure prior to `s47_parity.py:348` and the persisted `r0`/`r1` logs and `S0_0020` NPZs/ledger are auditable.

---

## 3. Authoritative Next Action

1. **Close Round 1 as `INCONCLUSIVE`:** Preserve `s47_online_lifecycle_v1_20261216` as `STOPPED` at Stage A1 with zero scientific verdict on `C/A/M` and zero automatic retries or Stage B/C execution.
2. **Preconditions for Any Future Round (Only Upon Explicit User Dispatch):** A new versioned run/protocol ID is required, restoring the omitted active high-confidence re-prompt block (`scripts/s36_engine.py:782-808`) in `scripts/s47_engine.py` (and persisting `parity_fp32_bf16.json` immediately after `run_a1_edge_tests()` before smoke assertions) before re-running `A0 -> A1`.
