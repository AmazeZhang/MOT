# S32 · `MOT17` 纯 `B1/B2` 三基准收口与 `TripleJoy/SAM2MOT` 快慢协同（阶段报告）

状态：**`PARTIAL_PART1_COMPLETED_PART2_BLOCKED`**（Part 1 `MOT17-val-half` 全部 `14` 组纯 `PolicyTracker STRICT_HIGH_EMIT` 评测已完成官方 TrackEval 评分；Part 2 在 Stage A2 检出官方 `TripleJoy/SAM2MOT` 仓库 `7bdae12c1ba27f5cb2d2ea069dda2d53a2d0247f` 尚未发布跟踪源码而按协议干净阻断：`BLOCKED_UNAVAILABLE_SAM2MOT_CODE`）。物理 GPU `0/5` 与原 MOT 主环境（`310` 包）全程零变更，无自动 `commit/push` 或 CodaBench 上传。

## Part 1 · `MOT17-val-half` 3 种子结果（7 段 FRCNN / `2,659` 帧 · 官方 TrackEval `COMBINED_SEQ`）

| 组别 | 路径 | HOTA mean±std | AssA mean±std | DetA mean±std | IDF1 mean±std | MOTA mean±std | IDSW mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0_OCSORT_USEBYTE | shared_control | 61.798 ± 0.000 | 64.815 ± 0.000 | 59.662 ± 0.000 | 71.731 ± 0.000 | 63.051 ± 0.000 | 268.0 |
| B0_KALMAN_MATCHED | shared_control | 61.688 ± 0.000 | 64.047 ± 0.000 | 60.053 ± 0.000 | 71.934 ± 0.000 | 65.575 ± 0.000 | 301.0 |
| B1_PAFPN_RT_TRANSFER | transfer | 62.497 ± 0.331 | 65.591 ± 0.624 | 60.208 ± 0.085 | 72.567 ± 0.556 | 65.795 ± 0.076 | 267.3 |
| B2_PAFPN_RT_TRANSFER | transfer | 62.683 ± 0.559 | 65.875 ± 1.234 | 60.283 ± 0.046 | 72.793 ± 0.921 | 65.748 ± 0.096 | 274.7 |
| B1_PAFPN_RT_INDOMAIN | indomain | 62.322 ± 0.065 | 65.194 ± 0.099 | 60.228 ± 0.023 | 72.246 ± 0.170 | 65.819 ± 0.011 | 243.7 |
| B2_PAFPN_RT_INDOMAIN | indomain | 62.713 ± 0.143 | 65.929 ± 0.262 | 60.283 ± 0.034 | 72.740 ± 0.254 | 65.814 ± 0.042 | 245.0 |

- **Transfer 3 种子均值差 (`B2 - B1`)**：HOTA **`+0.185`**，AssA `+0.284`，IDF1 `+0.225`，IDSW `+7.3`（per-seed HOTA `[0.671, -0.455, 0.34]`，gate `mean > 0` = `True`）。
- **In-Domain 3 种子均值差 (`B2 - B1`)**：HOTA **`+0.391`**，AssA `+0.735`，IDF1 `+0.494`，IDSW `+1.3`（per-seed HOTA `[0.438, 0.273, 0.464]`，gate `mean > 0` = `True`）。

## Part 2 · `TripleJoy/SAM2MOT` 上游源码状态（`BLOCKED_UNAVAILABLE_SAM2MOT_CODE`）

- 已成功克隆 `https://github.com/TripleJoy/SAM2MOT` 至 `/media/imc/data/mot-data/third_party/SAM2MOT`（commit `7bdae12c1ba27f5cb2d2ea069dda2d53a2d0247f`）并下载官方 `898083611` 字节 `sam2.1_hiera_large.pt`（SHA-256 `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318`）。
- 上游仓库目前仅含 `['.gitignore', 'LICENSE', 'README.md', 'assets/demo-image.png', 'assets/framework.png']`（**`0` 个 Python 文件**，`README.md` 标注 `Incoming: We will release our code soon. Stay tuned.`）。遵循 `graceful_sam2mot_blocker_policy` 与反造假契约，严禁以自写脚本冒充官方 `SAM2MOT_OFFICIAL_YOLOX`；Stage A2 / C / D1 / D2 / D3 全部明确记为 **`BLOCKED_NOT_RUN`**，`test35` 未打包/未上传。

[总体指标](aggregate_metrics.csv) · [逐视频](per_sequence_metrics.csv) · [种子汇总](seed_summary.csv) · [三基准汇总](three_benchmark_summary.csv) · [曲线](learning_curves.csv) · [检查](checks.json) · [工件](artifacts.json) · [实验审计](EXPERIMENT_AUDIT.md) · [主张边界](CLAIMS_FROM_RESULTS.md)

独立只读审阅已完成：[`EXPERIMENT_AUDIT.md`](EXPERIMENT_AUDIT.md) = **`WARN`**（**Part 1 `MOT17-val-half` `14/14` 组纯 `PolicyTracker` 全数通过并核验**，`1,008` 单元格零误差、`14` 次受保护 GPU 启动排除 `0/5`、`0.266h / 1.028 GPUh / 1.731 GiB`、`310` 包原 MOT 环境不变；**Part 2 `BLOCKED_UNAVAILABLE_SAM2MOT_CODE`**，`independent_reproduction: NOT_RUN`）；[`CLAIMS_FROM_RESULTS.md`](CLAIMS_FROM_RESULTS.md) 确证第 3 章 `DanceTrack + SportsMOT + MOT17` 三基准一致正增益闭环成立（`MOT17` 域内 `3/3` 种子 `+0.391 HOTA / +0.735 AssA`、标定迁移 `+0.185`，并诚实披露收益随行人线性运动复杂度下降的梯度与 `IDSW` 持平边界）。

限制：Part 1 仅在 `MOT17-val-half`（7 段 FRCNN `2,659` 帧）评测，使用公开 `bytetrack_ablation.pth.tar`（文档声明 `MOT17-train-half + CrowdHuman`，零 `val-half` 重叠，禁用 `bytetrack_x_mot17.pth.tar`）；Transfer 组使用 `402` 帧 `MOT17-train-half` 尾段标定（非零样本标定）且源 Dance 权重含 S26 历史 MOT17 上游预训练特征；In-domain 组仅使用干净 `bytetrack_ablation` 特征；Part 2 全部 5 组条件明确标 `BLOCKED_NOT_RUN`（空白指标），`independent_reproduction: NOT_RUN`。数据盘原始产物 `/media/imc/data/mot-data/runs/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211`。
