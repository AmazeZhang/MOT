# s42_stage_b_resume_004_v1_1_20261215

> **Attempt:** `attempt_004_stage_b_resume` · **Status:** `COMPLETED` · **Decision:** `FAIL_CLOSE_S42_NO_RETUNE` · **Split:** `motion_dev8` (`8` seqs, `7565` frames) · **Compute:** CPU-only (`0 GPUh`, `369.3s` resume wall).

## 1. Read-Only Reuse & Precision Regression (`R0 -> R1 -> R2`)

- Reused immutable Stage A (`/media/imc/data/mot-data/runs/s42_association_value_v1_20261215/stage_a`), `DET/MK3/MK4/MK5`, `E/S/V` last checkpoints (`0` new optimizer steps, `0` new training exposures), and `scaler_stats.npz`.
- `R1` float32 precision check (`256 + 2^-15 .. 800`, width & height): `old_err = 3.052e-05`, `new_err = 0.0`, `+1e-4` perturbation rejected on both axes; all `78,549` `dev8` MIX rows & archived `dancetrack0012` frame `855` passed (`0.0` new error).
- `R2` trained-weight causal prefix truncation on `dancetrack0012`: `7 x 81` blocks = `PASS`; all `128` prediction files (`40` reused A + `32` reused B4 + `56` new) locked before TrackEval scoring.

## 2. Deployable Aggregate Results (`motion_dev8`, TrackEval `COMBINED_SEQ`)

| Condition | Group | Rows | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | Frag |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M3` | `system_baseline` | 78549 | 61.926651 | 79.838884 | 48.253384 | 61.140760 | 87.952996 | 814 | 3203 | 5753 | 1538 |
| `MIX` | `system_baseline` | 78549 | 63.122654 | 82.406479 | 48.508042 | 61.422630 | 89.705175 | 925 | 2437 | 4987 | 1300 |
| `DET` | `system_baseline` | 78549 | 63.172019 | 82.577509 | 48.465800 | 61.398827 | 89.615162 | 978 | 2447 | 4997 | 1325 |
| `K3` | `system_baseline` | 78527 | 62.349308 | 79.617769 | 49.038672 | 62.709082 | 87.969026 | 789 | 3198 | 5770 | 1540 |
| `K4` | `system_baseline` | 78525 | 62.328631 | 79.532629 | 49.058732 | 62.942916 | 87.978890 | 783 | 3196 | 5770 | 1535 |
| `K5` | `system_baseline` | 78525 | 62.370634 | 79.592627 | 49.090186 | 62.993034 | 87.965326 | 790 | 3198 | 5772 | 1536 |
| `MK3` | `system_baseline` | 78531 | 63.527089 | 82.151139 | 49.275419 | 62.956838 | 89.716273 | 904 | 2434 | 5002 | 1305 |
| `MK4` | `system_baseline` | 78523 | 63.147366 | 81.954885 | 48.806763 | 63.189285 | 89.721205 | 896 | 2432 | 5008 | 1302 |
| `MK5` | `system_baseline` | 78520 | 63.329375 | 82.126510 | 48.986459 | 63.295723 | 89.719972 | 898 | 2430 | 5009 | 1301 |
| `NEW` | `block_control` | 78549 | 12.170406 | 83.576947 | 1.781220 | 2.010673 | 83.316687 | 6080 | 2450 | 5000 | 1318 |
| `CONST` | `block_control` | 78549 | 46.160647 | 80.446678 | 26.653674 | 44.608138 | 88.430190 | 1955 | 2439 | 4989 | 1307 |
| `KEEP` | `block_control` | 78549 | 63.122654 | 82.406479 | 48.508042 | 61.422630 | 89.705175 | 925 | 2437 | 4987 | 1300 |
| `EDGE` | `block_control` | 78549 | 61.794734 | 82.556421 | 46.416453 | 58.179244 | 89.604064 | 1005 | 2438 | 4988 | 1302 |
| `LENGTH` | `block_control` | 78549 | 62.232322 | 82.490987 | 47.111365 | 58.904590 | 89.601598 | 1007 | 2438 | 4988 | 1302 |
| `SIGN` | `block_control` | 78549 | 62.316579 | 82.444233 | 47.263792 | 59.130086 | 89.615162 | 998 | 2437 | 4987 | 1301 |
| `VALUE` | `primary_block` | 78549 | 62.086964 | 82.259083 | 47.023714 | 59.722640 | 89.575704 | 1030 | 2437 | 4987 | 1301 |

## 3. Eight-Part Joint Gate Check (`VALUE` vs `C`, `L`, `R`)

- Strongest System Baseline `C = MK3` (`HOTA=63.527089`)
- Strongest Block Control `L = KEEP` (`HOTA=63.122654`)
- Overall Reference `R = MK3` (`HOTA=63.527089`)

| Criterion | Required | Observed | Pass |
|---|---|---|---|
| `VALUE_minus_C_HOTA_ge_1_50` | `>= +1.50` | `-1.440126` | `FAIL` |
| `VALUE_minus_C_AssA_ge_2_50` | `>= +2.50` | `-2.251706` | `FAIL` |
| `VALUE_minus_C_IDF1_ge_1_00` | `>= +1.00` | `-3.234198` | `FAIL` |
| `VALUE_minus_L_HOTA_ge_0_50` | `>= +0.50` | `-1.035690` | `FAIL` |
| `VALUE_minus_L_AssA_ge_0_50` | `>= +0.50` | `-1.484329` | `FAIL` |
| `VALUE_vs_R_strict_wins_ge_5` | `>= 5/8` | `2` | `FAIL` |
| `VALUE_minus_R_DetA_ge_minus_0_30` | `>= -0.30` | `0.107944` | `PASS` |
| `VALUE_minus_R_IDSW_le_0` | `<= 0` | `126` | `FAIL` |

## 4. Offline `ORACLE` (Post-Lock GT Diagnostic Only — Not Deployable)

- `ORACLE` (`dev8`, GT `U` greedy on own histories): `HOTA=80.247450`, `DetA=82.784957`, `AssA=77.863050`, `IDF1=87.327120`, `IDSW=1052`.

## 5. Evidence Index

- [aggregate_metrics.csv](aggregate_metrics.csv) / [per_sequence_metrics.csv](per_sequence_metrics.csv)
- [evidence/oracle_metrics.csv](evidence/oracle_metrics.csv)
- [evidence/training_curves.csv](evidence/training_curves.csv) (reused Stage B train32)
- [evidence/counterfactual_strata.csv](evidence/counterfactual_strata.csv) / [evidence/counterfactual_cases.json](evidence/counterfactual_cases.json)
- [evidence/stage_r0_lock.json](evidence/stage_r0_lock.json) / [evidence/stage_r1_regression.json](evidence/stage_r1_regression.json) / [evidence/stage_r2_prediction_lock.json](evidence/stage_r2_prediction_lock.json)
