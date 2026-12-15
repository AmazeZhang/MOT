# s42_association_value_v1_20261215

> **Status:** `STOPPED` · **Decision:** `STOPPED_STAGE_B_REPAIR_BUDGET_EXHAUSTED` · **Split:** `motion_dev8` (`8` seqs, `7565` frames) · **Compute:** CPU-only (`0 GPUh`, `383.3s` Stage A + partial Stage B prior to stop).

## 1. Stage A Provenance, Anchor Parity & Unit Gates

- `clamped_alpha` (S40 MIX exact): `0.9076528040395438`
- S40 MIX key/box/score parity: `78549` rows exact.
- 5-anchor TrackEval parity (`M3, MIX, K3, K4, K5`): `max_abs_diff = 0.000e+00` (`<= 1e-5`, exact integer counts).
- Unit & prefix-truncation gates: `all_checks_passed = True`, `exhaustive_payoff_sum_max_diff = 6.661e-16`, Stage A `dancetrack0012` truncation parity (`81` blocks x `7` decoders) = `PASS`.


## 2. Stage B Execution Stoppage Record

- **Status:** `STOPPED_STAGE_B_REPAIR_BUDGET_EXHAUSTED` (Stage B halted BEFORE `dev8` prediction lock, BEFORE TrackEval scoring, and with ZERO `dev8` GT access in Stage B).
- **Completed prior to stoppage:** `DET`, `MK3`, `MK4`, `MK5` trajectories written; `train32` teacher dataset (`197,375` candidate edges) built and `E/S/V` models (`3,713` params each, `12` epochs, `4,632` optimizer steps) fitted (see [evidence/training_curves.csv](evidence/training_curves.csv)).
- **Exact failure point:** `scripts/s42_run.py:402` during `NEW` decoder row-geometry assertion (`abs(r[5] - max(1.0, float(bx[3] - bx[1]))) <= 1e-6`). `_rows_from_arrays` uses Python `float64(bx[3]) - float64(bx[1])` whereas line 402 evaluated float32 `bx[3] - bx[1]` (`max diff = 3.051758e-5` at `dancetrack0012` frame `855`).
- **Why stopped:** Protocol `compatibility_retry_total = 1` was already used in Stage A (`attempt_001_failed_stage_a` synthetic zero-norm pointer test fix -> `attempt_002_stage_a_repair` PASS). No 2nd repair executed without explicit approval.
- **Recommended next step:** Approve fixing lines 401–402 of `scripts/s42_run.py` to `float(bx[2]) - float(bx[0])` and `float(bx[3]) - float(bx[1])` and resuming Stage B cleanly under an immutable attempt ID.
