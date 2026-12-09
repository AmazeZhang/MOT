# S27 实证主张范围与适用边界 (`CLAIMS_FROM_RESULTS`)

- **Run ID**: `s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209`
- **Terminal Status**: `COMPLETED` at Stage E (`part1_status: COMPLETED`, `part1_confirmation_gate: true`, `part2_status: STOPPED_AT_SANITY_GATE`)
- **Audit Reference**: [EXPERIMENT_AUDIT.md](EXPERIMENT_AUDIT.md) · [decision.json](decision.json) · [diagnostics.json](diagnostics.json)

## 1. 可严格成立的主张

1. **Part 1：`B2_PAFPN_RT` 在相同冻结检测底座上通过 `DanceTrack val25` 三种子数值确认门**
   - Across `seeds {13 (S26 reused), 37, 73}` on `val25 COMBINED_SEQ` (`25,508` frames, [aggregate_metrics.csv](aggregate_metrics.csv)):
     - `B1_PAFPN_RT` 均值 ± 样本标准差：`HOTA 57.063538 ± 0.115009`，`AssA 40.758151 ± 0.278808`，`DetA 80.185588 ± 0.241465`，`IDF1 56.880439 ± 0.345948`，`IDSW 2,319.0 ± 38.97`。
     - `B2_PAFPN_RT` 均值 ± 样本标准差：**`HOTA 59.607327 ± 0.583293`**（越过 `59.5` 目标），**`AssA 44.344836 ± 0.900626`**，`DetA 80.435441 ± 0.160661`，`IDF1 59.715888 ± 1.029425`，`IDSW 2,104.7 ± 30.73`。
     - **逐种子配对净增量 (`B2 − B1`)**：`3/3` 种子全部为正，均值 **`+2.543789` HOTA**（`[+2.535099, +1.940584, +3.155684]`）、**`+3.586686` AssA**（`[+3.555617, +2.599505, +4.604936]`）、`+2.835449` IDF1、`−214.3` IDSW（`[-290, -153, -200]`）、`−130.7` 高交叠 IDSW（`[-186, -90, -116]`）。
   - **纯运动控制对照显著被超越**：在完全同检测缓存下，`B2_PAFPN_RT`（`59.607`）超过同框架零外观 `B0_KALMAN_MATCHED`（`54.269892 HOTA / 37.227306 AssA`）**`+5.337` HOTA / `+7.118` AssA**，且超过原生 `B0_OCSORT_USEBYTE`（`54.546791 HOTA / 37.665862 AssA`）**`+5.061` HOTA / `+6.679` AssA**。
2. **复用 `seed 13` 标定代理差异不改变 Part 1 主结论**
   - `seed 13` 沿用 S26 非严格代理标定（`+2.535 HOTA / +3.556 AssA`）；仅统计 S27 同口径 `STRICT_HIGH_EMIT` 标定并独立训练的新增 **`seed 37 / 73`**，`B2 − B1` 仍为 **`+1.941 / +3.156` HOTA**（均值 `+2.548`）与 **`+2.600 / +4.605` AssA**（均值 `+3.602`），与 `seed 13` 高度一致。
3. **`test35` 提交包工程就绪**
   - 7 份官方格式 ZIP（`B0_OCSORT_USEBYTE` + `B1/B2_PAFPN_RT × 3 seeds`）均完成 `35/35` 段、`38,551` 帧校验及 `dancetrack0003` `200` 帧前缀验证（[test35_submissions.json](test35_submissions.json)，状态 `READY_NOT_SUBMITTED`）。

## 2. 主张适用边界与不可夸大的反例

1. **逐视频增益高度不均衡，存在稳定退步子集（`17/0/8` 胜/平/负）**
   - 虽然全序列组合指标 `COMBINED_SEQ` 与中位逐视频差（`+1.152397`）明显为正，且最重度交叉片段取得大幅提升（`dancetrack0007 +19.821`、`0065 +13.600`、`0025 +9.622`、`0058 +8.756`、`0097 +7.033`），但 `25` 段中仍有 **`8` 段 3 种子平均退步**：
     - 连续 3 种子一致退步：`dancetrack0014` 均值 **`−4.097`**（`[-5.809, -3.614, -2.869]`）、`dancetrack0035` 均值 **`−3.923`**（`[-2.011, -1.989, -7.768]`）、`dancetrack0030` 均值 **`−1.888`**（`[-0.009, -4.668, -0.986]`）、`dancetrack0077` 均值 **`−1.258`**（`[-1.114, -1.785, -0.874]`）；其余退步段为 `0041` (`-1.738`)、`0026` (`-0.495`)、`0034` (`-0.345`)、`0018` (`-0.222`)。
   - 因此，**不得声称 `B2_PAFPN_RT` 在所有视频场景普遍优于 `B1_PAFPN_RT`**；尤其 `0014/0035/0030/0077` 存在跨种子稳定负差。
2. **总 `IDSW` 未超越原生 ByteTrack+OC-SORT 组合**
   - `B2_PAFPN_RT` 三种子均值 `IDSW = 2,104.7`、`high_overlap = 1,393.3`、`FN = 16,722.0`；原生 `B0_OCSORT_USEBYTE` 为 `IDSW = 2,068`、`high_overlap = 1,379`、`FN = 14,354`。`B2_PAFPN_RT` 的 HOTA/AssA 优势（`+5.061 / +6.679`）来自明显更长的轨迹连贯性（`IDF1 59.716 vs 54.349`），而非更低的总 `IDSW` 或更高的检测召回。
3. **不外推至未评测基准与未执行分支**
   - **禁止将 `val25` 3 种子重复视为新数据集泛化**（`val25` 已有 S16–S26 历史暴露）。
   - **无 `test35` 线上结论 / 无 `SportsMOT` 结论**：7 份 `test35` ZIP 尚未上传评测，`SportsMOT` 未运行。
   - **Part 2（`MOTIP v2`）无结论性消融或长训否定**：仅记录 100 步身份 CE（`3.975 / 3.973` vs 首 20 步 `4.919 / 4.982`）未过预置 `< 1.20` 冒烟门而按规则终止；不能证明 16 轮长训必定失败，也不能归因至单一架构改动。
   - **非同状态因果证明**：[cases.jsonl](cases.jsonl) 中 `18` 个切换样本反映独立闭环轨迹对比，不构成单步同状态反事实因果验证。
