# 阶段性里程碑：DanceTrack 官方 `test35` CodaBench 盲测与实时共享特征 `B2_PAFPN_RT` 成果汇总

- **记录日期**：2026-12-09
- **来源批次**：[S28 权威报告](../../reports/feasibility/s28_yolox_vda_motip_v2_aligned_20261209/README.md) · [S27 权威报告](../../reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/README.md) · [S27 提交包清单](../../reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/test35_submissions.json) · [S26 权威报告](../../reports/feasibility/s26_yolox_train40_realtime_and_motip_20261209/README.md)
- **检测底座**：S26 冻结 `train40 YOLOX-X 800×1440`（`MOT17+CrowdHuman` 初始化，仅在官方 `DanceTrack train40` 40 段 / 41,796 帧精调，**零 `val25` / `test35` 重叠**；`val25` 静态 `DetA = 82.595 @ 0.45`，GPU 1 纯检测 `22.51 FPS`）
- **评测平台与溯源披露**：以下 `DanceTrack test35`（`35` 段 / `38,551` 帧，零 GT 盲测）HOTA 分数由用户在官方 CodaBench 评测入口（`https://www.codabench.org/competitions/14885/`）上传 S27 校验 ZIP 后于 2026-12-09 回报；当前已归档 **HOTA 主指标**，`DetA / AssA / MOTA / IDF1` 分项及 `s13 / s37` 在线提交回执标记为 **`PENDING_USER_DETAILS`**，不作推测补填。S27 原始报告包文件保持不可变（不改写历史 SHA-256）。

---

## 1. 同冻结检测底座三方对照：`val25` 与官方盲测 `test35` 全览

> 所有对比组共享完全相同的冻结 `train40 YOLOX-X 800×1440` 检测输入；`B1_PAFPN_RT` 与 `B2_PAFPN_RT` 为近等容量配对（可训练参数 `356,353` vs `356,482`，差 `+0.036%`；零外挂 ViT/ReID，仅单次前向 `PAFPN 7×7×256 RoIAlign`），在训练尾帧标定。S34 复核 s13 统一标定后结果不变，val25 已多轮用于开发。

| 方法（同冻结 `train40 YOLOX-X`） | 关联可训练参数 | `val25` 3-seed HOTA | `val25` (`s73`) HOTA | **官方 `test35` HOTA (`s73`)** | `test35` 相对 `B0` | `test35` 相对 `B1` | GPU 1 FPS | 峰值显存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_OCSORT_USEBYTE`（原生运动基线） | 0 | 54.547 *(单次)* | 54.547 | **56.60** | — | — | 22.11 | 0.716 GiB |
| `B0_KALMAN_MATCHED`（同管道纯运动） | 0 | 54.270 *(单次)* | 54.270 | *未提交* | — | — | 21.67 | 0.723 GiB |
| `B1_PAFPN_RT`（共享特征·无掩码对照） | 356,353 | 57.064 ± 0.115 | 57.091 | **60.00** | `+3.40` | — | 19.64 | 0.755 GiB |
| `YOLOX_MOTIP_BASE_V2`（S28，18.6M 6层 MOTIP） | 18,628,672 | 58.969 *(s13)* | — | *未提交* | — | — | 16.95 | 0.824 GiB |
| `B2_VIT_T40`（S26，86M 外挂 ViT-B/16 + VDA） | 423,042 *(+86M ViT)* | 59.371 *(s13)* | — | *未提交* | — | — | 16.62 | 1.064 GiB |
| **`B2_PAFPN_RT`（共享特征·邻域可见性掩码）** | **356,482** | **59.607 ± 0.583** | **60.246** | **61.80** | **`+5.20`** | **`+1.80`** | **19.40** | **0.755 GiB** |

### 2026-12-15 复核意见

1. B2 盲测 HOTA 比 B0 高 5.20、比 B1 高 1.80。不同切分上绝对分数的差异不能检验过拟合。只有 s73 回报，不能估计测试集训练方差。
2. 验证集 B2 相对 B1 的三种子平均增量为 +2.544 HOTA、+3.587 AssA，IDSW 减少 214.3。对照同时改变邻域输入、池化、时序质量和监督，129 仅为新增参数数目。
3. 本地 B2 参考测速 19.40 FPS，对外挂 ViT 的 16.62 FPS。9.1 倍仅描述特征提取环节。该比较不能证明全平台实时或领先全部同类方法。

---

## 2. 已提交 / 待提交 S27 `test35` 工件溯源清单

所有提交包均位于服务器 `/media/imc/data/mot-data/submissions/s27/`，均已通过 S27 `35/35` 序列、`38,551` 帧、零 GT、`dancetrack0003` `1..200` 帧物理截断前缀校验：

| 提交包文件名 | 字节数 | SHA-256 | CodaBench 状态 | 官方 `test35` HOTA | 分项 (`DetA/AssA/MOTA/IDF1`) |
| --- | ---: | --- | --- | ---: | --- |
| `B0_OCSORT_USEBYTE.zip` | 7,752,606 | `ee59638cb2af294c98025ae0811054e4b4e4bb81d142d330938f0d8fb3243213` | `SUBMITTED_USER_REPORTED` | **56.60** | `PENDING_USER_DETAILS` |
| `B1_PAFPN_RT_s73.zip` | 6,540,520 | `19661f03cb6d6026c1f1dab91d93f1db21de262dd5d4c2366ea1cd4e03ea01bc` | `SUBMITTED_USER_REPORTED` | **60.00** | `PENDING_USER_DETAILS` |
| `B2_PAFPN_RT_s73.zip` | 6,541,723 | `39230445e37d71f8e8534c994b73f15935058e317d7cb6debfc05343c9ab1987` | `SUBMITTED_USER_REPORTED` | **61.80** | `PENDING_USER_DETAILS` |
| `B1_PAFPN_RT_s13.zip` | 6,541,980 | `dc5f77f0ade025793aa7dac2ad798a16af3d91b0d485740a4b70c87598e9cdeb` | `READY_NOT_SUBMITTED` | — | — |
| `B2_PAFPN_RT_s13.zip` | 6,539,888 | `ad3de34e331607362034e95c8c853b500066e405773ca8afa2feb85f9047bf81` | `READY_NOT_SUBMITTED` | — | — |
| `B1_PAFPN_RT_s37.zip` | 6,543,367 | `4dbb3f772eff4f0507f3c3ff042375aa03f2601e9c1ec3efad41ea1e02400bcd` | `READY_NOT_SUBMITTED` | — | — |
| `B2_PAFPN_RT_s37.zip` | 6,540,093 | `3a792499835dbc5af9e257025e1edf73418169f5d766272525b213c12edb989f` | `READY_NOT_SUBMITTED` | — | — |

---

## 3. 配套支撑证据（已归档闭环）

- [S34 最终架构消融](../../reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/ablation_2x2_and_k.csv)在 val25、s73 的质量分支为 +0.393，空间分支为 +2.037，完整方法为 +3.156 HOTA。S23 的 ViT 开发集结果另列。
- **跨数据集泛化（S24，`SportsMOT val45` 3 种子）**：零样本迁移 `B2 - B1 = +0.877 HOTA / +2.126 AssA`（`3/3` 正）；域内复训 `B2 = 64.289` vs `B1 = 63.547`（`+0.742 HOTA / +1.108 AssA`，`3/3` 正，篮球 `+2.048 HOTA / +3.187 AssA`，排球 `-1.145`）。[S24 报告](../../reports/feasibility/s24_recal_test35_and_sportsmot_20261208/README.md)
- **冻结检测底座上的四范式对比结论（S26–S28）**：在同一冻结 `train40 YOLOX-X` 上，S28 实证 18.6M 参数的 6 层 `MOTIP` 解码器（`YOLOX_MOTIP_BASE_V2 = 58.969 HOTA / 3,264 IDSW @ 16.95 FPS`；`OUR_V2 = 56.106`）在 10 轮后即达 `99.5%–100%` 训练拟合而泛化受限，均弱于 `52×` 更轻的 `B2_PAFPN_RT`（`59.607 ± 0.583 HOTA / 2,105 IDSW @ 19.40 FPS`），已按协议止损关闭冻结 `PAFPN + MOTIP` 支线。[S28 报告](../../reports/feasibility/s28_yolox_vda_motip_v2_aligned_20261209/README.md)
- 分项可从原回执补录，缺失项保留空白。本记录不要求追加提交。
