# S19：6 Epoch 充分收敛对称对比（验证 `M_OUR_CLEAN` 是否真实提高上限而非仅前期加速）

> 状态为 **`COMPLETED`**。2026-12-07 完成 Stage E，冻结裁决为 `STOP_AT_FROZEN_NUMERIC_GATE`。[当前交接](LATEST.md) · [权威报告](../../reports/feasibility/s19_converged_warm_motip_20261205/README.md)
> 冻结协议：[s19_converged_warm_motip_20261205.yaml](../../manifests/protocols/s19_converged_warm_motip_20261205.yaml)。
> 前置依据：[S18 报告](../../reports/feasibility/s18_clean_warm_motip_memory_20261204/README.md) · [S18 审计](../../reports/feasibility/s18_clean_warm_motip_memory_20261204/EXPERIMENT_AUDIT.md) · [S17 检测底座](../../reports/baselines/s17_clean_detr_foundation_20261203/README.md)。
> 硬件安全基准：[GPU5 PCIe 掉线事故说明](../incidents/GPU5_PCIE_LINK_LOSS_20261201.md)（物理 GPU0 与 GPU5 永久禁用）。
> 规范依据：[AGENTS.md](../../AGENTS.md)、[研究端任务规范](../experiment_task_contract.md)、[服务器报告规范](../experiment_reporting.md)。

## 身份与决策

- **Task ID / 版本 / 日期：** `S19`（`s19_converged_warm_motip_20261205`） / v1 / 2026-12-05。
- **硕士论文决定性校验问题：**
  - S18 在 `S17 epoch20.pth` 上对称跑 `3 epochs` 时，`M_OUR_CLEAN` 相对原生 `M_BASE_CLEAN` 大涨 **`+7.154` HOTA / `+9.121` AssA / `8/8` 全胜**（`40.192 → 47.347`）且审计无 `FAIL`。但 **`M_BASE_CLEAN` 在 3 epoch 时才 `40.192` HOTA（`0053 AssA` 仅 `28.464` 对比我方 `54.537`）**，明显尚未达到 MOTIP 原生 10-epoch 调度应有的关联收敛水平。
  - 因此 **`S19` 专门把两臂训练周期翻倍至 `6 epochs`（`33,306` 步/臂，`MultiStepLR(milestones=[4, 5], gamma=0.1)`，完全镜像上游 `[6, 9]/10` 的衰减比例）**，严格对称测试：
    1. 原生 `M_BASE_CLEAN` 充分训练至 `6 epochs` 后，到底能涨到多高？是否会追平 S18 的 `+7.154` 差距？
    2. `M_OUR_CLEAN` 在 `6 epochs` 上是否继续拉升并冲破历史校准强基线 `T2_TH040 = 57.572`、同时仍相对充分收敛的 `M_BASE_CLEAN` 保持 **`>= +1.5 HOTA / >= +2.0 AssA / 5/8 胜 / -15% 拥挤 IDSW`** 净胜？
- **允许主张与不允许主张：**
  - 允许主张：同共享 `S17` 起点、`train32 → dev8`、`seed=13`、`6 epochs` 充分收敛配方下，`M_OUR_CLEAN` 整包相对收敛后 `M_BASE_CLEAN` 的净增益与收敛后绝对定位（含相对 S18 `3 epochs` 的演进，但保留组件隔离归因留给后续 `Route A` / 消融）。
  - 不允许主张：禁止评估中间 `epoch4.pth` 来挑最好权重（`epoch4.pth` 仅作中断恢复保留，唯一正式评估末轮 `epoch6.pth`）；禁止未过 S19 审计和门槛就擅自跑 multi-seed（`37/73`）或 `val/test`。
- **明确决策出口：**
  - **通过全部 5 项增量门槛 + 审计无 `FAIL`（且充分收敛对比稳固）：** 立刻转入 **`S20`（[路线 A](../../docs/research/route_a_history_conflict_handoff_20261201.md) 历史冲突归因与组件隔离消融）** 及多 seed `13/37/73` + 全量 `DanceTrack val/test` / `SportsMOT` 确认规划；
  - **若 `M_BASE_CLEAN` 训熟后追平差距导致增量低于 `+1.5 HOTA / +2.0 AssA`（或双臂卡死）：** 停止继续堆砌当前 MOTIP 记忆包，依据 S19 曲线与错因分析止损转向新范式（如可见性遮挡修正 / 轨迹级恢复）。

## 实验设计与 S18 延续边界

- **共享起点与划分（100% 沿用 S18）：**
  - 起点权重：`/media/imc/data/mot-data/runs/s17_clean_detr_foundation_20261203/attempts/s17_b_train32_v1/epoch20.pth`（SHA256 `8438540dd343d09a0dc54a2fe5764bea9a13283fcff7942499cef2f73d74cd6e`）。
  - 训练/评估划分：`motion_train`（32 段、34,231 帧） / `motion_dev`（8 段、7,565 帧），零重叠；评估采用固定 `epoch6.pth` + 上游 `object-max@0.20`（`DET_THRESH=0.30`, `NEWBORN_THRESH=0.60`）。
- **两臂模型与代码口径：**
  - 模型实现与 GT/槽位边界 **100% 与已过审计的 S18 代码一致**（`CleanTrajectoryContext` 仅注入历史轨迹侧 `track + own`，`unknown_features` 零距离混合，`L_inst_nce` + `Occlusion-Drop` 定义不变）。
  - **顺手修补 S18 完整性审计仅剩的两项 `WARN` 观测细节：**
    1. 训练日志除 `nce_anchors` 外，补充导出 `nce_skipped`（缺正例或负例被跳过的锚点数）；
    2. Stage C 评测在 `diagnostics.json` 记录检测分数与 ID 后验分数的分位数摘要，并在 `runtime_lock.json` 记录完整环境依赖（Python/PyTorch/CUDA/PyYAML/SciPy/Accelerate 版本）。
- **6 Epoch 对称调度：**
  - 两臂均训 `6 epochs`（每 epoch `5,551` 步，总计 `33,306` 优化步、`199,836` clip 曝光），`MultiStepLR(milestones=[4, 5], gamma=0.1)`（前 4 个 epoch 保持适配基准 LR，第 5、6 epoch 依次衰减 10×、100×）；`epoch4.pth` 仅留存磁盘不作 `dev8` 评测，严格只测末轮 `epoch6.pth`。

## 执行矩阵

| Stage | 输入与范围 | 服务器实现责任与指令 | 必须回传 | 通过条件 | 通过后 / 失败后 |
|---|---|---|---|---|---|
| **A：环境锁、短测修正与预算校核** | `S17 epoch20.pth`、`train32`、`S18` 已验核心代码 | 记录全量运行依赖快照；补充 `nce_skipped` 计数器与评测分位数统计；校验共享参数一致、无 `unknown` 混合、20 步 6 卡逐 rank 有限性 + 非零梯度 + 零 GPU 报错 + 预计总墙钟 `<= 42h` / 卡时 `<= 252 GPUh` | `runtime_lock.json`、源码快照、短测记录、依赖版本清单 | 全检查 PASS，硬件零报错，预计不超预算 | **自动进 B**；任意失败立即停止 |
| **B：6 卡 `6 epochs` 对称长训** | `motion_train32`（`seed=13`），物理 GPU `1,2,3,4,6,7` | 对称运行 `M_BASE_CLEAN` 与 `M_OUR_CLEAN` 各 `33,306` 步（`milestones=[4, 5]`），保存 `epoch4.pth`（留存恢复）与 `epoch6.pth`（SHA256 + CPU 零差重载核验） | `learning_curves.csv`（含 `nce_anchors / nce_skipped`）、完整 6 rank 记录、`epoch6` 哈希 | 100% 步数有限、零 GPU 报错、两臂曝光完全对称 | **自动进 C** |
| **C：`dev8` 单次闭环评测** | 末轮 `epoch6.pth`，`dev8`（7,565 帧） | 物理 GPU1 单卡按 `object-max@0.20`、`DET_THRESH=0.30`、`NEWBORN_THRESH=0.60` 评测两臂 `epoch6.pth`，记录检测与 ID 分数摘要 | `aggregate_metrics.csv`、`per_sequence_metrics.csv`、分数分位数 | 8/8 段完整、导出零误差、推理零 GT | **自动进 D/E** |
| **D/E：机理剖析、导出与停止交接** | A–C 全部产物 | 导出 CLEAR 分解、`0012/0020/0044` vs 其余 5 段分层、配对案例、Route A 冲突差异率及与 `S18 (3 ep)` 演进对比表至 `reports/feasibility/s19_converged_warm_motip_20261205/`；更新 `README` / `progress_log` / `LATEST` | 完整报告包、`checks.json`、`artifacts.json`、`EXPERIMENT_AUDIT.md`、`CLAIMS_FROM_RESULTS.md` | 全校验 PASS | **严格停在 E 交回研究端裁决 `S20`**；不自动 commit/push |

- **预算与安全约束：** 严格禁用物理 **GPU0 与 GPU5**，仅用固定 UUID 白名单物理 GPU `1,2,3,4,6,7`（单卡 GPU1）；预计 6 epochs 双臂墙钟约 `35.2h` / 卡时约 `208 GPUh`，设置上限 **墙钟 `<= 42.0h` / 总卡时 `<= 252.0 GPUh`**，新增存储 `<= 35 GiB`（保留 `>= 50 GiB` 空闲），兼容性修复上限 `2` 次。

## 回传和停止点

- **权威报告路径：** `reports/feasibility/s19_converged_warm_motip_20261205/`（大文件放 `/media/imc/data/mot-data/runs/s19_converged_warm_motip_20261205/`）。
- **研究端凭 Git 要回答的两个决定性问题：**
  1. 当 `M_BASE_CLEAN` 与 `M_OUR_CLEAN` 都训满 `6 epochs` 收敛周期后，`M_BASE_CLEAN` 是否追平了 S18 的 `+7.154` 差距，还是 `M_OUR_CLEAN` 依旧以 `>= +1.5 HOTA / >= +2.0 AssA` 净胜并冲破历史基准线 `T2_TH040 (57.572)`？
  2. 在更充分收敛状态下，密集三段（尤其 `0020` 与 `0044`）的 `AssA` 与 `IDSW` 是否同步转好，从而安全启动 **`S20`（Route A 归因消融与组件隔离）**？
- **最后允许自动步骤：** Stage E 报告导出；严禁在无授权下评估 `epoch4`、`dev8` 调参、开启多 seed / `val` / `test` 或 `commit / push`。
