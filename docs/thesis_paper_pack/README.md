# 硕士论文与小论文核心成果收敛汇总包（`docs/thesis_paper_pack/`）

- **收敛日期**：2026-12-12（覆盖 S21–S33 全部已审计实验）
- **定位目标**：在跳转下一轮“跳出思维冲刺 75+ SOTA”探索前，将当前已经完整闭环、零数据泄漏、可复现的全部科研成果、核心数学公式、主实验/消融/跨范式/机理指标表、图表蓝图与仓库缺口清单一次性冻结收拢，确保**硕士学位论文 + 一篇高把握英文/中文小论文**随时可以直接动笔成稿。
- **数据诚实承诺**：本目录所有数字均直接核对自仓库已归档原始 CSV / 官方 TrackEval 报告包，**零推测补填、零事后调参、所有边界与限制条件透明披露**。

---

## 一、目录导航

| 文件 | 核心内容 | 写作/执行用途 |
|---|---|---|
| [01_method_and_architecture.md](01_method_and_architecture.md) | `B2_PAFPN_RT` 完整方法原理、精确网络层与维度、`+129` 参数对照证明、数学公式、训练损失、数据增强与 `STRICT_HIGH_EMIT` 零泄漏标定流程（逐行核对自 `scripts/s26_trackers.py`） | 直接用于**第 3 章方法节** / 小论文 **Section III (Methodology)** |
| [02_master_metrics_and_tables.md](02_master_metrics_and_tables.md) | 全部 **7 张可发表级核心实验表格**（三基准主表、官方 `test35` 盲测表、`2×2` 正交消融、同机 7 范式含 CVPR 2026 `FDTA` 对照、SportsMOT 分项、MOT17 逐序列、第 4/5 章五组机理边界汇总）与逐项溯源链接 | 直接用于**第 3–4 章实验节** / 小论文 **Section IV (Experiments & Analysis)** |
| [03_figures_and_story_guide.md](03_figures_and_story_guide.md) | 全文 **8 张核心插图蓝图**（结构图、精度-速度 Pareto 气泡图、三基准单调梯度图、`7×7` 空间可见性热力图、拥挤交叉定性案例、离线-闭环解离图、边际漂移图），标明“本地 CSV 可直接画”vs“需服务器出图” | 指导论文制图与定性分析 |
| [04_missing_gaps_and_server_supplement_list.md](04_missing_gaps_and_server_supplement_list.md) | 经全库排查列出的 **P0 / P1 / P2 仓库缺口与服务器低成本补充任务清单** | 直接对照缺口清单查漏补缺 |
| [05_server_backup_specification.md](05_server_backup_specification.md) | **S26–S34 核心资产二次冷备份分包规范**（必存核心包 + 可选大权重包 + 排除项 + 校验与 `rsync` 下载命令） | 指导服务器压缩归档与本地二次保存 |
| [tables_master.csv](tables_master.csv) | 机读主表（覆盖三基准、`test35`、消融、7 范式与机理实验，全精度浮点） | 直接喂给 Python/Matplotlib/LaTeX 脚本自动生成图表 |

---

## 二、论文核心叙事定位（两套写作框架）

### 1. 硕士学位论文 5 章蓝图（工作量与深度已超优秀硕士标准）
- **第 1 章 绪论**：密集遮挡与同质外观场景（群舞、球类对抗、动态行人）下多目标跟踪的核心痛点——外挂 ReID 计算重、无区分全框特征在遮挡期发生表观污染、端到端与视觉基础模型虽精度高但推理慢且部署重。
- **第 2 章 相关工作**：Tracking-by-Detection（SORT/ByteTrack/OC-SORT/Deep-OC-SORT/Hybrid-SORT）、端到端 Transformer 跟踪（MOTR/MOTRv2/MeMOTR/MOTIP/FDTA CVPR 2026）与视觉基础模型跟踪（SAM 2.1 / SAM2MOT），详见深度调研报告 [mot_2022_2026_survey_and_novelty_audit_20261209.md](../research/mot_2022_2026_survey_and_novelty_audit_20261209.md)。
- **第 3 章 面向密集遮挡的单通轻量显式空间可见性路由跟踪（正面核心章 · S21–S27, S32 Part 1）**：
  - 提出 **`B2_PAFPN_RT`**：复用检测器单次前向 `PAFPN 7×7×256` RoI 特征，通过**邻域条件跨注意力 + 仅 `129` 参数的显式 `7×7` 空间可见性头 + 质量加权时序记忆**，以总计 `356,482` 参数、`19.40 FPS`、`0.755 GiB` 显存，全方位 Pareto 反超 `86M` 外挂 `ViT-B/16`；
  - 在 **DanceTrack（`val25 +2.544` / 官方盲测 `test35 61.80`）**、**SportsMOT（`val45 +1.404`）**、**MOT17-val-half（域内 `+0.391`）** 实现三基准全正增益且呈清晰物理梯度；同机对比 **CVPR 2026 `FDTA`** 速度领先 **`1.83×`**、`DetA` 高 **`+5.05`**、`IDSW` 少 **`585`** 次。
- **第 4 章 结构可见性路由的机理边界与跨范式实证剖析（深度分析章 · S28–S31, S33）**：
  - 系统验证五类直觉“合理但实测失效”的扩展路线，揭示四条普适规律：① 冻结特征接重型端到端解码器过拟合（S28）；② 联合端到端微调中无条件残差膨胀（S29）；③ `SAM 2.1` 像素剪影蒸馏造成“离线 `AUROC 0.668→0.961` 但闭环退化 `-0.49/-0.63`”的指标解离（S30 v2 / S31）；④ 跨 TBD 与 E2E 双范式下“训练域内边际阈值向未见视频漂移 `2–4×`”及“事后硬掩码破坏 E2E 时序解码器”（S33）。
- **第 5 章 总结与展望**（或未来跳出范式冲刺 `75+` SOTA 成功后升级为第 5 章新方法突破）。

### 2. 小论文投稿定位与精准卖点
- **拟定英文题目方向**：*Single-Pass Real-Time Multi-Object Tracking via Neighborhood-Conditioned Structural Visibility Routing*（或加入副标题强调跨基准梯度与可见性监督解离分析）。
- **推荐目标梯队**：
  - **冲刺档（中科院一区尾/二区顶，CCF-B）**：`IEEE TCSVT`（最匹配轻量单通实时 + 多库消融 + 机理分析）、`WACV`、`BMVC`、`Pattern Recognition`；
  - **稳妥主力档（中科院二三区 / JCR Q1–Q2 / CCF-C）**：`IEEE SPL`（4–5 页精炼快报极易中）、`CVIU`、`IVC`、`EAAI`、`ESWA`、`ICME`、`ICASSP`；
  - **中文核心/卓越期刊**：《自动化学报》（冲刺）、《中国图象图形学报》（稳妥）。
- **核心防审稿避坑策略**：绝不宣称“超越 75+ 重型端到端或 90 分离线多遍回放 SOTA”，而是精准锚定 **“极轻量单通实时 TBD（`356K` / `19.4 FPS` / `0.755 GiB`）+ 等参仅 `+129` 参数因果验证 + 三基准物理单调梯度 + 含 CVPR 2026 `FDTA` 同机实测效率前沿 + `SAM 2.1` 离线-闭环解离机理”**。

---

## 三、学术诚信与必须保留的透明披露清单

撰写论文时必须主动声明以下事实边界（反而极大提升审稿人信任度）：
1. **DanceTrack `test35` 当前覆盖**：已记录 `s73` 官方 CodaBench HOTA（`B0 56.60 / B1 60.00 / B2 61.80`），分项 `DetA/AssA/MOTA/IDF1` 与 `s13/s37` 盲测均值待补充上传（见 [04_missing_gaps_and_server_supplement_list.md](04_missing_gaps_and_server_supplement_list.md)）。
2. **`SportsMOT` 检测器来源标注**：S30 v2 / S24 中 SportsMOT 使用 DanceTrack/MOT17 迁移检测器（标注为 `CROSS_TRACKING_DETECTOR_TRANSFER`），属于受控局部同底座公平对比，不冒充 SportsMOT 官方零外源竞赛榜单。
3. **`MOT17` 切分与权重边界**：S32 Part 1 评测范围为标准 `MOT17-val-half`（7 段 FRCNN / `2,659` 帧），主结论严格以零泄漏 `bytetrack_ablation.pth.tar` 域内 3 种子为准；迁移组在 `402` 帧 `MOT17-train-half` 尾段标定（非零样本标定）且源 S27 权重带上游历史预训练。
4. **`S27` DanceTrack `seed 13` 历史标定差异**：`seed 13` 复用 S26 标定代理（非严格发射），`seed 37/73` 使用 `STRICT_HIGH_EMIT` 标定（所有正式闭环推理均严格发射）；建议按缺口清单 P1-4 用 5 分钟统一 `seed 13` 标定彻底消除脚注。
5. **非独立重跑声明**：全部报告审计均已完成原始 TrackEval CSV 逐单元格核对与哈希验签，但 `independent_reproduction` 均为 `NOT_RUN`。
