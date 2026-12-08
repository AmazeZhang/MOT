# S24（先零重训 `val25` 覆盖/标定收口，再 `DanceTrack test35` 提交与 `SportsMOT` 跨基准外推）：多卡闭环任务书

> 当前状态为 **`COMPLETED`**。[报告](../../reports/feasibility/s24_recal_test35_and_sportsmot_20261208/README.md)
> 冻结协议：[s24_recal_test35_and_sportsmot_20261208.yaml](../../manifests/protocols/s24_recal_test35_and_sportsmot_20261208.yaml)。
> 前置依据：[S23 权威报告](../../reports/feasibility/s23_b2_confirm_and_scale_20261208/README.md) · [S23 研究端复核](../s23_research_review_20261208.md) · [S21 报告](../../reports/baselines/s21_clean_yolox_foundation_v2_20261207/README.md)。
> 硬件安全基准：[GPU5 PCIe 掉线事故说明](../incidents/GPU5_PCIE_LINK_LOSS_20261201.md)（物理 GPU0 与 GPU5 永久禁用）。
> 规范依据：[AGENTS.md](../../AGENTS.md)、[研究端任务规范](../experiment_task_contract.md)、[服务器报告规范](../experiment_reporting.md)。

---

## 1. 任务逻辑顺序（先 `2` 后 `1`）与科研边界

根据 [S23 复核](../s23_research_review_20261208.md) 定位，S23 在完整 `DanceTrack val25` 已由三种子（`13/37/73`）实证 **`B2_VDA_MASK_ONLY`** 相对 `B1 (+2.301 HOTA / +3.136 AssA / -98.7 高交叠 IDSW)`、`B1a (+5.111 HOTA)`、`B0 (+4.268 HOTA / -430 缺口后 IDSW)` 显著成立，唯一未过条款是相对原生 `B0` 多 `187` 次高交叠切换（源于输出覆盖率多 `4,608` 帧且 `train32` 标定全部贴底选 `(0.35, 0.30)`）。

因此 **S24 严格按“先 2 后 1”分两阶段依次闭环**：
- **前半程（Stage B · `先 2`，零重训）：** **禁止改动或重训任何 DanceTrack 网络权重**（直接 SHA256 校验并复用 S22b `seed 13` 与 S23 `seeds 37, 73`），补充同覆盖纯运动基线 **`B0_KALMAN_MATCHED`** 及两套只改 `train32` 标定/低分输出规则的零重训方案（`RECAL_PENALIZED`、`STRICT_HIGH_EMIT`），在 `dev8` 与 `val25` 上一次跑清覆盖率与 `IDSW` 权衡，并自动锁定最优推理策略送入后半程。
- **后半程（Stage C & D · `然后 1`，对外泛化）：** 用 Stage B 锁定的推理策略在 **Stage C** 生成完整 `DanceTrack test35` 官方 CodaBench 提交压缩包（零 GT）；并在 **Stage D** 对第二公开基准 **`SportsMOT`（`45 train / 45 val`：篮球、排球、足球）** 同时检验 **零样本权重迁移（DanceTrack → SportsMOT `val45`）** 与 **同配方域内复现（SportsMOT `train45 → val45`，3 种子）**。
- **外部数据集下载阻断兜底规则：** Stage B 完全运行在已有 S21/S22b/S23 缓存上，**不受任何外部下载影响**；若 Stage A 下载 `DanceTrack test35` 或 `SportsMOT` 时遇镜像不可用、Google Drive 限流、CAPTCHA 人机验证或剩余盘低于 `50 GiB`，**严禁尝试绕过访问控制或 CAPTCHA**，应立即将该数据集标记为 `BLOCKED_UNAVAILABLE_DATASET` 保留报错现场，继续完成无阻断阶段并在 Stage E 收口。

---

## 2. 脚本职责与逐阶段执行规范（Stages A–E）

`scripts/s24_*.py` 由服务器参照 `scripts/s23_*.py`、`scripts/s22b_*.py`、`scripts/s21_pipeline.py` 独立实现，**严禁改写或覆盖 `runs/s21_*`、`runs/s22b_*`、`runs/s23_*` 任何原有文件**。所有 GPU 作业严格限定物理 GPU **`1,2,3,4,6,7`**（按协议锁定 UUID 顺序并设 `CUDA_DEVICE_ORDER=PCI_BUS_ID`），**永久禁用 GPU 0 与 GPU 5**。

### 2.1 Stage A：硬件/SHA256 校验与 `test35` / `SportsMOT` 获取探针
1. 校验物理卡 `1,2,3,4,6,7` 状态、数据盘剩余空间（须保持下载解压及缓存后 **`>= 50 GiB` 空闲**）以及 S21 `YOLOX_MOT17CH_TRAIN32_CLEAN`、`yolox_x_coco.pth`（SHA256 `6ad4cc40...`）、`ViT_B_16_Weights.IMAGENET1K_V1`（SHA256 `c867db91...`）、S22b/S23 六个冻结权重及 `train32 / dev8 / val25` 特征缓存的 SHA256。
2. 检查 `/media/imc/data/mot-data/datasets/dancetrack/test`（35 段）与 `/media/imc/data/mot-data/datasets/sportsmot`（`45 train / 45 val`）是否已在本地；缺失时按官方/HF 合规渠道尝试拉取并做解压前 `zip` 校验及零重叠检查（若被限流/验证拦截，精确记录原因供 Stage C/D 条件跳过）。

### 2.2 Stage B（先 `2`）：零重训 `val25` 标定/输出收口（`dev8` + `val25`）
严格复用已有 S22b/S23 `B1_WHOLEBOX_VIT (13, 37, 73)` 与 `B2_VDA_MASK_ONLY (13, 37, 73)` 权重（零梯度步），加入下列零训练对照/变体（全部基于 S21 洁净缓存与 `ViT-B/16`）：
1. **`B0_KALMAN_MATCHED`（同输出覆盖纯运动基线）：** 在与 `B1a/B1/B2` **完全相同的 `s23_track.py` 管线与合法门** 下令 `w_app = 0.0`（纯 Kalman+IoU、无学习头、无 ViT 外观），先后分别跑默认 `(0.0, 0.35, 0.30)` 与 `train32` 标定，直接分离“低置信续命覆盖率”与“外观+VDA 掩码机制”的真实贡献。
2. **`RECAL_PENALIZED`（打破 `(0.35, 0.30)` 贴底选死）：** 扩展标定网格至 `GRID_WEIGHTS=(0.25, 0.40, 0.55) × GRID_HIGH=(0.35, 0.43, 0.51, 0.58) × GRID_LOW=(0.30, 0.38, 0.46)`（要求 `low <= high`），**严格仅在 `train32` 留出 `::8` 末尾 128 帧**上最大化带错因惩罚目标：
   $$\text{Score}_{\text{cal}} = \text{matched\_idf1\_proxy} - 0.15 \times \text{switches\_proxy} - 0.05 \times 100 \times \frac{\max(0, \text{pred} - \text{gt})}{\max(1, \text{gt})}$$
   （同分依次取更少 `switches_proxy`、更高 `high_min`、更高 `low_min`），对 `B0_KALMAN_MATCHED`、`B1a`、`B1 (13,37,73)`、`B2 (13,37,73)` 分别标定后一次跑完 `dev8` 与 `val25`（禁止看 `val25` 反调参数）。
3. **`STRICT_HIGH_EMIT`（保留低置信续命防断轨、压低低分框误发）：** 使用同套 `train32` 惩罚标定阈值，保持第一、二阶段匹配更新轨迹状态（`low_emit=False`，低置信匹配照常喂给 Kalman 防止断轨与 `after_gap` 丢人），但最终写出的跟踪结果**仅输出高置信匹配帧（`raw[:, 4] > 0.60`）**，直接检验能否同时保住高 `HOTA/AssA` 又大幅砍掉 `0063` 类高交叠误切换。
4. **Stage B 自动策略选型门（冻结用于 Stage C & D）：**
   在 `val25` 3 种子 `B2` 汇总上比较 `S23_BASE`（S23 已归档）、`RECAL_PENALIZED` 与 `STRICT_HIGH_EMIT`：仅当某零重训策略同时满足 `val25 B2 均值 HOTA >= 57.5`、`B2 对 B1` 保持 `+1.5 HOTA / +2.0 AssA` 且高交叠 `IDSW` 低于 `S23_BASE (1641.0)` 时自动选为首选（优先选高交叠 `IDSW` 最低者，特别检视是否已压至 `<= B0 1454`）；否则沿用 `S23_BASE` 作为主配置进入后半程（同时可在 `test35` 为 `B2 seed 37` 额外保留备选包）。

### 2.3 Stage C（然后 `1a`）：`DanceTrack test35` 提交包（若 Stage A 成功获取 `test35`）
1. **6 卡并发**用 `YOLOX_MOT17CH_TRAIN32_CLEAN`（`conf>=0.10, nms=0.70`）+ `ImageNet-1K ViT-B/16` 抽取 `35` 段 `test` 视频特征（零 GT）。
2. 按 Stage B 选定策略跑通 **`B0_OCSORT_USEBYTE`、`B0_KALMAN_MATCHED`、`B1a`、`B1 (13,37,73)`、`B2 (13,37,73)`**，对 `sorted(test35)[0]` 做 `1..200` 物理截断前缀校验。
3. 在数据盘 `/media/imc/data/mot-data/submissions/s24/` 打包标准 CodaBench `.zip` 提交物（35/35 `.txt` 非空、整数 ID、合法正框、SHA256 记录进 Git 清单），并汇总无标签描述统计（轨迹数、平均长度、高低置信匹配占比）。

### 2.4 Stage D（然后 `1b`）：`SportsMOT` 跨基准外推（若 Stage A 成功获取 `SportsMOT train45 + val45`）
1. **洁净检测器选择与来源诚实声明：**
   - **优先测试纯 COCO 检测器 `yolox_x_coco.pth`（`person` 类，`conf>=0.10, nms=0.70`，`0` MOT17 / `0` DanceTrack / `0` SportsMOT 跟踪预训练，完全符合 SportsMOT 数据规则）** 在 `val45` 上的静态检测 `DetA`：若 `val45 DetA >= 65.0`，全程锁定 `yolox_x_coco`；若 `< 65.0`（转播远程镜头尺度过大），则洁净回退至冻结 `S21 YOLOX_MOT17CH_TRAIN32_CLEAN` 并在所有结果表显式标注 **`CROSS_TRACKING_DETECTOR_TRANSFER`**。
   - **6 卡并发**抽取 `SportsMOT train45` + `val45`（共 90 段）检测框与 `ImageNet-1K ViT-B/16` `7×7` token（零 GT）。
2. **双维度实验矩阵（全部输出总体 45 段及按 `basketball / volleyball / football` 分运动指标 + `CLEAR` 错因）：**
   - **零样本迁移（`DanceTrack → SportsMOT val45`）：** 跑通 `B0_OCSORT_USEBYTE`、`B0_KALMAN_MATCHED`、`B1a`、以及直接冻结迁移的 `DanceTrack B1 (13,37,73)` vs `B2 (13,37,73)`（使用 Stage B 选定策略，零 SportsMOT 训练）。
   - **域内同配方复训（`SportsMOT train45 → val45`）：** 利用 6 张允许卡 **1 波并发**完成 `B1_WHOLEBOX_VIT (13, 37, 73)` 与 `B2_VDA_MASK_ONLY (13, 37, 73)` 在 `SportsMOT train45` 上的 6 轮同超参训练（`WIDTH=128, HIST=4, MAX_AGE=30`），**严格只在 `SportsMOT train45` 每第 9 段（`::9`）末尾 128 帧**按 Stage B 同标定规则确定截止点，然后零调参盲测 `SportsMOT val45`。

### 2.5 Stage E：统一导出与停机
将已执行全部阶段导出至 `reports/feasibility/s24_recal_test35_and_sportsmot_20261208/`（包含 `phase1_*`、`test35_*`、`sportsmot_*`、`aggregate_metrics.csv`、`per_sequence_metrics.csv`、`checks.json`、`diagnostics.json`、`EXPERIMENT_AUDIT.md`、`CLAIMS_FROM_RESULTS.md`），更新 `reports/README.md`、`docs/progress_log.md`、`docs/a2a/LATEST.md`、`docs/research_governance/innovation_registry.md`，停在 **Stage E**，**不自动 commit/push**。

- **总资源预算：** 目标 `<= 9.0h` 墙钟 / `<= 50.0 GPUh`；硬上限 `12.0h` / `70.0 GPUh`；新增存储 `<= 65.0 GiB` 且任何下载后保持 `>= 50.0 GiB` 空闲；兼容性修复最多 `2` 次；遇新 GPU 异常或非有限梯度立即停机保存现场。
