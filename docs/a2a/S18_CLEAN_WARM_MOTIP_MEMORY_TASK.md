# S18：基于洁净 `S17` 检测底座的纯轨迹侧记忆对照 + `dev8` 阈值分布诊断

> 状态 **Stage E 已完成，五项数值门达到，后续晋级待研究端裁决。** [结果与交接](../../reports/feasibility/s18_clean_warm_motip_memory_20261204/README.md) · [LATEST](LATEST.md)
> 冻结协议：[s18_clean_warm_motip_memory_20261204.yaml](../../manifests/protocols/s18_clean_warm_motip_memory_20261204.yaml)。
> 前置依据：[S17 报告](../../reports/baselines/s17_clean_detr_foundation_20261203/README.md) · [S16 C v3 报告](../../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/README.md) · [S16 C v3 审计](../../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/EXPERIMENT_AUDIT.md)。
> 硬件安全基准：[GPU5 PCIe 掉线事故说明](../incidents/GPU5_PCIE_LINK_LOSS_20261201.md)（物理 GPU0 与 GPU5 永久禁用）。
> 规范依据：[AGENTS.md](../../AGENTS.md)、[研究端任务规范](../experiment_task_contract.md)、[服务器报告规范](../experiment_reporting.md)。

## 身份与决策

- **Task ID / 版本 / 日期：** `S18`（`s18_clean_warm_motip_memory_20261204`） / v1 / 2026-12-04。
- **硕士论文科研定位（修正合规 + 温启动主对照）：**
  1. **S17 检测底座归档现状：** `S17` 以 `ONLY_DETR=True` 在 `motion_train32` 跑满官方 20 epochs，将 `dev8 DetA` 从 `55.893` 提至 `67.219`（`+11.326`，8/8 全胜，非拥挤五段均值达 `82.407`、`0012` 达 `74.860`），仅因未训练过的极端拥挤 `0020/0044` 未跨过 `72.0` 而忠实登记为 `FOUNDATION_GATE_NOT_MET`。该权重（`epoch20.pth`, SHA256 `8438540d...cd6e`）已消除 `COCO-only` 严重欠收敛，足以作为洁净共用起点。
  2. **S18 核心解决两件 S16 C v3 遗留问题：**
     - **先补一件约 5 分钟的零训练小诊断（Stage A1）：** 直接用 `S17 epoch20.pth` 在单卡 GPU1 上扫 `DET_THRESH ∈ {0.15, 0.20, 0.25, 0.30, 0.40}`（一次前向仅约 4.3 分钟），查清 `0020` 的 `5,801` 漏检是否落在 `0.15~0.30` 置信带、以及 `0044` 的 `4,032` 误检集中在哪一档，为后续是否微调追踪阈值提供客观置信分布依据（本诊断不修改 Stage C 既定上游 `0.30` 口径）。
     - **主线两臂干净重建（Stage B–E）：** 从完全同一的 **`S17 epoch20.pth` 共享检测底座**出发，对称跑 **3 epochs**（`16,653` 步/臂，`MultiStepLR(milestones=[2], gamma=0.1)`，`DETR_NUM_TRAIN_FRAMES=4`）对比原生 **`M_BASE_CLEAN`** 与修正版 **`M_OUR_CLEAN`**：
       - **关键代码修正（清理 S16 审计红线）：** 明确移除未写进协议的 `unknown_features = query + mixture @ memory`（固定 `softmax(-distance/0.02)` 空间特征混入），令 `unknown_features` 仅通过共享可训练投影 `query`，只保留纯粹历史轨迹侧的 `DualScaleContext`（`trajectory_features = track + own`）+ `L_inst_nce` + `Occlusion-Drop`，彻底检验这套修正后方案在正常温启动底盘上是否能真正打赢原生 MOTIP（尤其观察 `0012/0020/0044` 的 `HOTA / AssA` 是否还倒退、以及 `FP` 增量是否消退）。
       - **关键协议条款对齐（消除训练槽位歧义）：** 协议明确写明两臂训练期均沿用 MOTIP 原生 DETR-GT 匹配槽位组织（`teacher-forced slot alignment` 仅作监督归列），上下文中所有框、分数、邻域 IoU 与速度偏移均严格只读因果 DETR 预测输出；在线推理全程零 GT。
       - **附带零成本 `Route A` 预检（Stage D）：** 在 CPU 上基于导出观测统计个体冲突 $c(i,s)$ 与同帧均值的实际差异率，提前判断后续启动 `Route A` 归因消融的可区分度。
- **允许主张与不允许主张：**
  - 允许主张：`S17 epoch20.pth` 的检测置信度分段规律；严格审计合规、无空间查询混入的修正版三件套整包相对同一洁净温启动原生 MOTIP 在 `dev8`（`seed=13`）上的闭环增量；以及 `M_BASE_CLEAN` 在干净检测底座下的真实基线水准。
  - 不允许主张：禁止未审先用本次结果做 `13/37/73` 多 seed、`val25`/`test35` 或 `SportsMOT`；禁止因 `Stage A1` 阈值诊断私改 `Stage C` 评测阈值；若审计复现任何 `FAIL`，晋级自动暂缓。
- **通过 / 失败后的明确决策出口：**
  - **全部五项增量门槛通过 + 审计非 `FAIL`（且确认温启动基线站稳、拥挤三段未现严重 AssA 倒退）：** 立刻依据 Stage D 的差异率预检启动 **`S19`：Route A 归因消融（`FRAME_MEAN` vs `LOCAL_RULE`）** + 多 seed / 全量基准规划。
  - **未达门槛或高密 `AssA` 仍偏低：** 停止当前整包堆叠方向，依据 `Stage A1` 阈值诊断与纯净轨迹侧误差解剖，决定转向“可见性/遮挡中心修正（如 `PersonPath22 / OA-SORT` 线）”或“缺检后生命周期重连”。

## 科学细节与对照设计

- **严格共享输入与边界：**
  - 共享起点：`/media/imc/data/mot-data/runs/s17_clean_detr_foundation_20261203/attempts/s17_b_train32_v1/epoch20.pth`（SHA256 `8438540dd343d09a0dc54a2fe5764bea9a13283fcff7942499cef2f73d74cd6e`）。
  - 划分：[dancetrack_motion_train_dev_v1_20261112.yaml](../../manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml)（`train32`: 32 段 34,231 帧；`dev8`: 8 段 7,565 帧，零重叠）。
- **两臂对比定义：**
  1. **`M_BASE_CLEAN`：** `MOTIP@ffc0e905` 原版 `TrajectoryModeling`、`IDDecoder` 与损失（从 `S17 epoch20.pth` 初始化 DETR，跟踪头按固定 `seed=13` 初始化）。
  2. **`M_OUR_CLEAN`：** 与 `M_BASE_CLEAN` 共享完全相同的初始化、采样顺序、`16,653` 优化步、`99,918` 曝光与 `DETR_NUM_TRAIN_FRAMES=4` 联合微调，叠加修正后三项：
     - **① 纯轨迹侧 `DualScaleContext`：** 仅更新 `trajectory_features = track + own`（门控输入严格只用因果 DETR 预测框的同帧最大邻域 IoU、检测置信度 `sigmoid` 与年龄 + 近 5 步 + 匀速外推偏移）；**彻底删除 S16 `c_v3` 中 `unknown_features` 的 `+ mixture @ memory`（`softmax(-distance/0.02)`）硬混合**，`unknown_features` 只通过共享残差线性投影 `query`。
     - **② `L_inst_nce`（$\tau=0.07, \lambda=0.25$）：** 作用于共享投影后 `query`，锚点取当前有效匹配检测，正样本取 clip 内同一 GT 最晚先前有效观测，负样本取同帧 `IoU >= 0.15` 异 ID 与 4 近邻（无有效正/负例时跳过并计数，绝不出 NaN）。
     - **③ `Occlusion-Drop`（$p=0.20, \lambda=0.20$）：** 当存在 `IoU >= 0.25` 竞争者且原 ID 已有先前有效词时，按确定性顺序以 0.20 概率遮蔽目标并保留至少一个竞争者，仅屏蔽被删检测进入当前及后续历史，并以竞争者原生目标 CE + Hinge `max(0, p_missing_word - 0.20)` 约束不误继承删失旧 ID。

## 执行矩阵

| Stage | 输入与范围 | 服务器实现责任与指令 | 必须回传 | 通过条件 | 通过后 / 失败后 |
|---|---|---|---|---|---|
| **A1（~5 分钟）：`S17` 检测阈值分布扫描** | `S17 epoch20.pth` + `dev8`（7,565 帧，零训练） | 物理 GPU1 对 `dev8` 单次前向，按 `{0.15, 0.20, 0.25, 0.30, 0.40}` 五档导出 `DetA/DetRe/DetPr/LocA/FP/FN`（分列全集与拥挤 3 段/其余 5 段） | `stage_a_det_threshold_sweep.csv`、GPU 前后检查 | 8/8 段与 7,565 帧完整覆盖、零 GPU 错误 | **自动进 A2** |
| **A2（~2 分钟）：S18 洁净验证与 6 卡短测门禁** | `epoch20.pth`、`train32` | 校验 `S17` SHA256 与无 `distance` 混合代码（确认 `unknown_features` 无 `mixture @ memory` 写入）；验证等价、无 GT 推理、可训梯度及 6 卡 20 步逐 rank 有限性与预算投影（`<= 24h / 144 GPUh`） | `runtime_lock.json`、短测逐 rank JSONL、源码快照 | 全校验 PASS、零 GPU 报错、投影在预算内 | **自动进 B**；任意失败立即停止 |
| **B：6 卡 3 epochs 对称训练** | `motion_train32`（`seed=13`），6 卡 UUID 白名单 | 对称训练 **`M_BASE_CLEAN`** 与 **`M_OUR_CLEAN`** 各 `3 epochs`（`16,653` 步/臂，`milestones=[2], gamma=0.1`），保存末轮 `epoch3.pth` 与 CPU 重载核验 | `learning_curves.csv`、完整 6 rank 记录、`epoch3` 哈希与重载差 `0` | 100% 步数有限、零硬件错误、步数/曝光完全一致 | **自动进 C** |
| **C：`dev8` 单次闭环评测** | 末轮 `epoch3.pth`，`dev8`（7,565 帧） | 物理 GPU1 上沿用上游默认 `object-max@0.20`、`DET_THRESH=0.30`、`NEWBORN_THRESH=0.60` 单次闭环评测并跑 TrackEval | `aggregate_metrics.csv`（2 行）、`per_sequence_metrics.csv`（16 行） | 8/8 段完整、导出零误差、推理零 GT | **自动进 D/E** |
| **D/E：诊断、`Route A` 预检、导出与停止** | A–C 全部产物 | 计算 CLEAR 错因分解、`0012/0020/0044` 分层、配对案例与 **CPU `Route A` 冲突差异率预检**；导出至 `reports/feasibility/s18_clean_warm_motip_memory_20261204/` 并更新 `README` / `progress_log` / `LATEST` | 完整报告包、`checks.json`、`artifacts.json`、`EXPERIMENT_AUDIT.md`、`CLAIMS_FROM_RESULTS.md` | 全校验 PASS 且同家族审计清晰 | **停在 E 交回研究端裁决 `S19`**；不自动 commit/push |

- **预算与安全约束：** 继续严格禁用物理 **GPU0 与 GPU5**，仅用固定 UUID 白名单物理 GPU `1,2,3,4,6,7`（单卡评测 GPU1）；Stage A1 `<= 0.5 GPUh`，Stage A2–E 总预算墙钟 `<= 24.0h` / 总卡时 `<= 144.0 GPUh`（基于 S16 c_v3 实测 `105.1 GPUh` 留足余量），新增存储 `<= 30 GiB`，兼容性修复上限 `2` 次。

## 回传和停止点

- **权威报告路径：** `reports/feasibility/s18_clean_warm_motip_memory_20261204/`（大文件放 `/media/imc/data/mot-data/runs/s18_clean_warm_motip_memory_20261204/`）。
- **研究端凭 Git 要回答的四个问题：**
  1. `S17 epoch20.pth` 在 `{0.15..0.40}` 阈值下，`0020` 与 `0044` 的漏检/误检结构分别是什么？
  2. 温启动后的洁净原生 **`M_BASE_CLEAN`** 在 `dev8` 上从 `41.553` 抬升到了什么高度？是否已稳定超过或接近历史基准？
  3. 去掉未经协议授权的 `softmax(-distance/0.02)` 查询混入后，纯净版 **`M_OUR_CLEAN`** 相对 `M_BASE_CLEAN` 是否依然能过五项增量门槛、且是否消除 `0012/0020` 倒退与 `FP +602`？
  4. `dev8` 与训练样本中“个体冲突 $c(i,s) \neq$ 帧均值”的实际比例是否足以支持立刻开启 **`Route A` 归因消融（`S19`）**？
- **最后允许自动步骤：** Stage E 报告交付；严禁自动开启 `Route A` 训练、多 seed、官方 `val/test` 或 `commit/push`。
