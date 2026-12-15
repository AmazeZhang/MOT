# S40 诊断报告：固定 `S0` 轨迹下 `M3` 与简单坐标对照验证 (`s40_m3_output_controls_v1_20261215`)

规范：[experiment_reporting.md](../../../docs/experiment_reporting.md) · 协议：[s40_m3_output_controls_v1_20261215.yaml](../../../manifests/protocols/s40_m3_output_controls_v1_20261215.yaml) · 任务书：[S40_M3_OUTPUT_CONTROLS_TASK.md](../../../docs/a2a/S40_M3_OUTPUT_CONTROLS_TASK.md)

## 一页结论

- **Experiment / Eval ID**：`s40_m3_output_controls_v1_20261215` / `s40_dev8_official_7arms`（执行时间 `2026-12-15T11:39:46.791640+08:00` -> `2026-12-15T11:46:26.068223+08:00`，`+08:00`）。
- **研究问题与最强简单对照**：在完全冻结 `S36` 原生 `SAM 2.1 (S0)` 轨迹 ID 与置信度下，比较 `M3 (12,292 参数)` 相对最强的简单坐标修正 `C in {A0, A1, SCALE, MIX, LIN22}` 的必要性，并通过 `NO_CONTEXT`（置零 `roll_wh=(0,0)`、`nbr_box=None`）评估显式时序尺度与邻框上下文的净贡献。
- **执行与覆盖**：`STATUS = COMPLETED` | 计划 7 臂 × 8 序列（`7,565` 帧）已全部完成（`7/7` 汇总行、`56/56` 逐段行，0 失败，0 GPUh，总墙钟 `319.40s` / `5.32m <= 240m`，新增磁盘 `0.0262 GiB <= 5.0`）。
- **核心实际结果**：最强简单对照 **`C = MIX`**（`HOTA = 63.122654`, `AssA = 48.508042`, `IDF1 = 61.422630`, `IDSW = 925`） vs **`M3`**（`HOTA = 61.926651`, `AssA = 48.253384`, `IDF1 = 61.140760`, `IDSW = 814`） vs **`NO_CONTEXT`**（`HOTA = 61.987484`, `IDSW = 816`）；详见 [`aggregate_metrics.csv`](aggregate_metrics.csv) 与 [`per_sequence_metrics.csv`](per_sequence_metrics.csv)。
- **冻结门槛判定**：**`STOP_MECHANISM_ROUTE_NO_RETUNING`**（`gate_passed = False`）。

| 冻结门槛（对比对象：`motion_dev8`） | 实测 | 判定 | 证据链接 |
| --- | --- | --- | --- |
| `M3 - C` (`MIX`) `HOTA >= +0.50` | `-1.196003` | `FAIL` | [`aggregate_metrics.csv`](aggregate_metrics.csv) |
| `M3 - C` `AssA >= 0.0` | `-0.254658` | `FAIL` | [`aggregate_metrics.csv`](aggregate_metrics.csv) |
| `M3 - C` `IDF1 >= 0.0` | `-0.281870` | `FAIL` | [`aggregate_metrics.csv`](aggregate_metrics.csv) |
| `M3 > C` 严格胜出序列数 `>= 6 / 8` | `0 / 8` | `FAIL` | [`per_sequence_metrics.csv`](per_sequence_metrics.csv) |
| `M3 - NO_CONTEXT` `HOTA >= +0.20` | `-0.060833` | `FAIL` | [`aggregate_metrics.csv`](aggregate_metrics.csv) |

## 结果总表（`motion_dev8`, `COMBINED_SEQ`, `7,565` 帧）

| Arm | Seed | Params | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | Frag |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A0` | `NA` | 0 | 56.827003 | 71.098536 | 45.848048 | 59.430748 | 78.783955 | 630 | 7013 | 9563 | 2085 |
| `A1` | `NA` | 0 | 57.514518 | 72.500193 | 46.008769 | 59.905542 | 81.354887 | 681 | 5945 | 8495 | 1987 |
| `SCALE` | `NA` | 2 | 57.234681 | 71.746564 | 46.067926 | 59.566045 | 79.436245 | 637 | 6745 | 9295 | 2022 |
| `MIX` | `NA` | 1 | 63.122654 | 82.406479 | 48.508042 | 61.422630 | 89.705175 | 925 | 2437 | 4987 | 1300 |
| `LIN22` | `73` | 92 | 60.792071 | 77.796882 | 47.801259 | 60.893967 | 87.081222 | 943 | 3492 | 6042 | 1689 |
| `NO_CONTEXT` | `73` | 12292 | 61.987484 | 79.963434 | 48.264560 | 61.140760 | 87.980123 | 816 | 3191 | 5741 | 1534 |
| `M3` | `73` | 12292 | 61.926651 | 79.838884 | 48.253384 | 61.140760 | 87.952996 | 814 | 3203 | 5753 | 1538 |

## 解析与学习训练摘要
- **`SCALE`**：`raw_median_w = 1.027957` (clamped `1.027957`), `raw_median_h = 1.002385` (clamped `1.002385`), `N = 259811`。
- **`MIX`**：`raw_alpha = 0.907653` (clamped `0.907653`), `has_det pairs = 258786`。
- **`LIN22`**：`92` 标称参数 / `92` 实际梯度更新参数，`step0_giou=0.119954 -> final_giou=0.076195` (`8,128` 步 / `4,156,976` 样本暴露)。
- **`NO_CONTEXT`**：`12,292` 标称参数 / `11812` 实际梯度更新参数，常量输入列 `['mw_over_rw', 'mh_over_rh', 'has_nbr', 'nbr_dx_rw', 'nbr_dy_rh', 'nbr_w_rw', 'nbr_h_rh']`，`step0_giou=0.119954 -> final_giou=0.064731` (`8,128` 步 / `4,156,976` 样本暴露)。

## 逐 GT 逐帧 CLEAR 事件对账摘要

| 对比组 | GT 帧总分母 | 双方均匹配 | 仅基线匹配 | 仅 M3 匹配 | 双方未匹配 | 新增 IDSW | 消失 IDSW | 共有 IDSW | 净差 `new - rem` | 官方 `ΔIDSW` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M3 vs A0` | 81099 | 71114 | 422 | 4232 | 5331 | 390 | 206 | 424 | +184 | +184 |
| `M3 vs C (MIX)` | 81099 | 75070 | 1042 | 276 | 4711 | 120 | 231 | 694 | -111 | -111 |

## 验证和交接
- 完整检查结果见 [`checks.json`](checks.json)，清单见 [`run_manifest.json`](run_manifest.json)，案例见 [`cases.jsonl`](cases.jsonl)，哈希账本见 [`artifacts.json`](artifacts.json)。
- 本轮仅 CPU 执行，未自动扩展至第二轮、三种子、`val25`、`test35` 或 GPU。
