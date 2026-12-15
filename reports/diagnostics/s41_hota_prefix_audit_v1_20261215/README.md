# S41-B 离线诊断报告：固定前半段下后半段改框对 HOTA 前段配对的影响 (`s41_hota_prefix_audit_v1_20261215`)

规范：[experiment_reporting.md](../../../docs/experiment_reporting.md) · 协议：[s41_hota_prefix_audit_v1_20261215.yaml](../../../manifests/protocols/s41_hota_prefix_audit_v1_20261215.yaml) · 任务书：[S41_HOTA_PREFIX_AUDIT_TASK.md](../../../docs/a2a/S41_HOTA_PREFIX_AUDIT_TASK.md) · 研究设计：[s41_icml_evaluation_novelty_20261215.md](../../../docs/research/s41_icml_evaluation_novelty_20261215.md)

## 一页结论

- **Experiment / Eval ID**：`s41_hota_prefix_audit_v1_20261215` / `s41b_dev8_official_4conds`（执行 `2026-12-15T15:54:23.950761+08:00` → `2026-12-15T16:00:23.112684+08:00`，`+08:00`）。
- **核心问题与固定约束**：在 `motion_dev8`（8 段 / `7,565` 帧）固定前半段 `1..floor(T/2)` 的全部框坐标、全片原始预测 ID、分数、行序与 TrackEval 预处理的前提下，仅将后半段 `floor(T/2)+1..T` 第 3–6 列从 `A0` 改为 `MIX`（主比较 `R0` vs `X0`）或从 `M3` 改为 `MIX`（次比较 `R3` vs `X3`），检验全片 HOTA 全局对齐是否会在前段发生严格换配并改变前段关联诊断。
- **执行与工程合规**：`STATUS = COMPLETED` | 纯 CPU（`CUDA_VISIBLE_DEVICES=''`, `gpu_probed=False`, `0.0 GPUh`, 墙钟 `210.25s` / `3.50m <= 240m`, 最高进程峰值 RAM `1.0529 GiB <= 16.0`, 新增磁盘 `0.0155 GiB <= 3.0`）；全部 `4` 组汇总、`32` 逐段、`684` 阈值校验、4 项负对照、2 帧正对照与稳定性证书检查均已记录。
- **最终冻结判定**：**`STOP_PREFIX_CLAIM_NO_RETUNING`**。
- **主比较 `R0 vs X0`（`α = 0.50` 前段）**：严格换配 **`0 / 36154`**（**`0.000000 / 1000`**，平分/非严格 `0`，退出 `1`，进入 `4`），存在严格换配序列数 **`0 / 8`**，前段诊断 `AssA` 变化 `R0=67.195605 -> X0=67.190937`（`Δ = -0.004668` 百分点）。
- **次比较 `R3 vs X3`（`α = 0.50` 前段）**：严格换配 **`0 / 37897`**（**`0.000000 / 1000`**，平分 `0`，退出 `2`，进入 `4`），序列数 **`0 / 8`**，前段诊断 `AssA` `R3=68.606872 -> X3=68.600778`（`Δ = -0.006094`）。

| 冻结门槛（主比较 `R0 vs X0`, `α=0.50`） | 实测 | 判定 | 证据链接 |
| --- | ---: | --- | --- |
| 严格换配率 `>= 1.0 / 1000` 共同匹配 | `0.000000` (`0/36154`) | `FAIL` | [`prefix_pairs.csv`](prefix_pairs.csv) |
| 存在严格换配序列数 `>= 4 / 8` | `0 / 8` | `FAIL` | [`prefix_pairs.csv`](prefix_pairs.csv) |
| 前段诊断 `|Δ AssA| >= 0.10` 百分点 | `0.004668` (`-0.004668`) | `FAIL` | [`prefix_pairs.csv`](prefix_pairs.csv) |
| 工程/一致性硬门（684 阈值 + 4 负对照 + 0 证书违反） | `684/684`, `4/4`, `viol=0+0` | `PASS` | [`checks.json`](checks.json) |

## 官方全片 TrackEval 结果（`motion_dev8`, `COMBINED_SEQ`, `7,565` 帧）

| Condition | Prefix / Suffix | Seed | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | Frag |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `R0` | `A0 / A0` | `NA` | 56.827003 | 71.098536 | 45.848048 | 59.430748 | 78.783955 | 630 | 7013 | 9563 | 2085 |
| `X0` | `A0 / MIX` | `NA` | 59.767801 | 76.386428 | 47.017369 | 60.431700 | 84.458501 | 792 | 4631 | 7181 | 1712 |
| `R3` | `M3 / M3` | `73` | 61.926651 | 79.838884 | 48.253384 | 61.140760 | 87.952996 | 814 | 3203 | 5753 | 1538 |
| `X3` | `M3 / MIX` | `73` | 62.482983 | 81.074464 | 48.345229 | 61.247244 | 88.835867 | 876 | 2814 | 5364 | 1419 |

## 前段稳定性证书摘要（`α = 0.50`, 后段仅用共现计数 `K`）

| 配对 | 前段参照边 | 已认证总计（比率） | 单局部候选 `=1`（认证 / 变化 / 违反） | 多局部候选 `>=2`（认证 / 变化 / 违反） | 耗时 (s) |
| --- | ---: | --- | --- | --- | ---: |
| `R0_vs_X0` | 36155 | 20825 (`57.60%`) | 33240 (`19855 / 0 / 0`) | 2915 (`970 / 1 / 0`) | 1.0563 |
| `R3_vs_X3` | 37899 | 21468 (`56.65%`) | 34131 (`20240 / 1 / 0`) | 3768 (`1228 / 1 / 0`) | 1.0655 |

## 验证、遗漏与交接

- 机器可读交付：[`aggregate_metrics.csv`](aggregate_metrics.csv)、[`per_sequence_metrics.csv`](per_sequence_metrics.csv)、[`threshold_parity.csv`](threshold_parity.csv)（684 行）、[`prefix_pairs.csv`](prefix_pairs.csv)（342 行）、[`certificates.csv`](certificates.csv)（18 行）、[`leave_one_out.csv`](leave_one_out.csv)（16 行）、[`controls.json`](controls.json)、[`cases.jsonl`](cases.jsonl)、[`checks.json`](checks.json)、[`diagnostics.json`](diagnostics.json)、[`run_manifest.json`](run_manifest.json)、[`artifacts.json`](artifacts.json)。
- 无条件停机：按协议导出后立即停止，未执行 Round 2、`val25`、`test35` 或任何 GPU 任务，亦未自动提交推送。
