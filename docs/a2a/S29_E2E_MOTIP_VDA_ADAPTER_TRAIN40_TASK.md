# S29（方向 A 过夜主战：全联合端到端 `MOTIP + 零初始化解耦遮挡可见性适配器 VDA-Adapter`）：六卡任务书

> 当前状态：**`COMPLETED_STAGE_E`**。Stage E已完成并停止，数值晋级门=False；主协议VDA相对BASE ΔHOTA=+0.297773、ΔAssA=+0.303870。完整性审阅WARN、主张判断no（同家族暂定），本轮不晋级。[当前交接](LATEST.md)
> 冻结协议：[s29_e2e_motip_vda_adapter_train40_20261209.yaml](../../manifests/protocols/s29_e2e_motip_vda_adapter_train40_20261209.yaml)。
> 前置依据：[S28 权威报告](../../reports/feasibility/s28_yolox_vda_motip_v2_aligned_20261209/README.md) · [官方 test35 阶段成果](../milestones/dancetrack_test35_codabench_20261209.md) · [S16 Stage B1 基线报告](../../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/README.md)。
> 硬件安全基准：[GPU5 PCIe 掉线事故说明](../incidents/GPU5_PCIE_LINK_LOSS_20261201.md)（物理 GPU0 与 GPU5 永久禁用）。
> 规范依据：[AGENTS.md](../../AGENTS.md)、[研究端任务规范](../experiment_task_contract.md)、[服务器报告规范](../experiment_reporting.md)。

---

## 1. 科研命题与 S28 → S29 的双范式突破设计

- **Task ID / 版本 / 日期：** `S29`（`s29_e2e_motip_vda_adapter_train40_20261209`） / v2 / 2026-12-09。
- **为什么立刻切入全联合端到端 `MOTIP + VDA-Adapter`（瞄准 `val25 66+` / 官方 `test35 70+`）：**
  - S27 已稳固封板论文轻量实时 TbD 线：**`B2_PAFPN_RT` `val25` 3 种子 `59.607 ± 0.583` / 官方 `test35` `61.80` HOTA @ `19.40 FPS / 0.755 GiB / 356K` 参数**（`+5.20` vs `B0`，`+1.80` vs 等参 `B1`）。
  - S28 实证冻结单类 `PAFPN` 特征接 18.6M `MOTIP` 解码器会在 10 轮后记死训练集（`99.9%` train acc → `58.97` `val25`），证明冲击 **`70+` 顶会一档** 必须让检测主干与关联解码器**端到端联合反传**。
  - S16 Stage B1 已在本机核验官方 `train40`-only 权重 `r50_deformable_detr_motip_dancetrack.pth` 在完全未见过的 `val25` 上取得 **`64.520 HOTA / 55.373 AssA / 69.754 IDF1 / 2,752 IDSW`**（对应官方 `test35 ~68–69.6`），但其中高达 **`63.7%`（`1,752/2,752`）的身份切换仍发生在同帧高交叠竞争（`IoU >= 0.30`）瞬间**！
  - **S29 核心原创设计（吸取 S19 与 S28 全部教训）：**
    1. **直接从 Deformable-DETR 多尺度编码器特征图做单次前向 `7×7×256 MultiScaleRoIAlign`**（零逐框裁剪、零外挂 ViT），将我们在 TbD 线已验证有效的 **`B2` 邻域条件空间可见性掩码（`K=3` 重叠邻域交叉注意 + 7×7 空间可见性预测 + 掩码池化）**封装为轻量 **`VDA-Adapter`**（新增参数 `<= 3.0%`）；
    2. **严格零初始化残差注入（Zero-Init Residual）+ 零坐标破坏约束**：最后一层线性映射 `out_proj` 权重与偏置严格初始化为 `0`，仅将可见外观残差 `Δf_vis` 加到 DETR 的 `output_embeds` 上（`embed_out = embed_detr + out_proj(f_vis)`），**严禁对 `trajectory_features` 或 `trajectory_boxes` 乘标量 `quality`**（彻底杜绝 S28 缩放破坏 2D 空间坐标的隐患），且在 Step 0 与原生 `MOTIP` 逐位完全一致；
    3. **端到端联合反传 + 强双对照**：总损失 = 原生 `MOTIP`（检测 + `IDDecoder`）+ `0.35 * L_vis`（前遮后可见性 BCE + `cut_paste` 遮挡增强）+ `0.10 * L_sep`（`IoU >= 0.30` 异主余弦分离）。同时从完全相同的 `r50_deformable_detr_motip_dancetrack.pth` 对等微调 **`E2E_MOTIP_BASE_FT`**（原生无改动 MOTIP 同日程微调对照）与 **`E2E_MOTIP_VDA_FT`**，并与冻结 **`E2E_MOTIP_OFFICIAL_ZERO_FT`**（本轮同阈值实测）三方同台比对！
- **严格边界：** 仅 `seed 13`、仅在官方 `DanceTrack train40` 训练、仅在 `val25` 零调参固定末轮权重评测（使用冻结的上游推理阈值 `hungarian@0.30` 为主、`object-max@0.20` 为辅）；**本轮严禁触碰 `test35` 与 `SportsMOT`**（过门后再由 S30 扩多种子与 `test35` 冲 `70+`）。

---

## 2. 脚本职责与逐阶段执行规范（Stages A → E）

`scripts/s29_*.py` 由服务器在已验证环境 **`/media/imc/data/mot-data/envs/s01-motip`** 与 **`/media/imc/data/mot-data/third_party/MOTIP`**（`ffc0e905`）上实现（不改写上游仓库或任何 S01–S28 原始目录）。所有 GPU 作业严格限定物理 GPU **`1,2,3,4,6,7`**（UUID 顺序绑定 + `CUDA_DEVICE_ORDER=PCI_BUS_ID`），**永久禁用 GPU 0 与 GPU 5**。

### 2.1 Stage A：复用锁、Step-0 逐位等价单测、6 卡 `bf16` 50-step 测速锁与零微调基线复核（`~20 min`）
1. 核验物理 GPU `1,2,3,4,6,7` UUID、磁盘剩余 `>= 50 GiB`、`MOTIP@ffc0e905`、`r50_deformable_detr_motip_dancetrack.pth` SHA-256 及 `train40`（40 段 / 41,796 帧）与 `val25`（25 段 / 25,508 帧）零重叠。
2. 单元测试验收 **`VDA-Adapter` 四项硬不变量**：
   - `VDA-Adapter` 新增可训练参数占比 `<= 3.0%`；
   - Step 0 下 `E2E_MOTIP_VDA_FT` 与 `E2E_MOTIP_BASE_FT` 的 `output_embeds`、`IDDecoder` logits 及单段推理输出逐位完全一致（`max_abs_diff == 0.0`）；
   - 确认代码中无任何 `trajectory_features * quality` 或 `trajectory_boxes` 改写；
   - 1 步反向验证 `VDA-Adapter`（`context / visibility / out_proj`）、`DETR backbone/encoder/decoder`、`TrajectoryModeling` 与 `IDDecoder` 全部梯度有限且非零。
3. 在 6 卡（`1,2,3,4,6,7`）跑 **`bf16` 50-step 有限冒烟与计时**（`clip_anchor_stride = 4`，`detr_num_train_frames = 4`，分组学习率：`backbone 1e-5` / `DETR+IDDecoder 3e-5` / `VDA-Adapter 2e-4`，`grad_clip = 0.1`），按降序阶梯 **`[4, 3, 2]` 轮**自动锁定双臂总计（训练 + `val25` 评测）墙钟 `<= 11.0h` 且 `<= 66.0 GPUh` 的最大轮数，写入 `runtime_lock.json`。
4. 在物理 GPU 1 复核 **`E2E_MOTIP_OFFICIAL_ZERO_FT`** 的 `val25` 指标（使用S29 det/newborn=0.50/0.50实测，S16的64.520/64.485仅为不同阈值的历史背景）、200 帧前缀一致与 `batch=1` 端到端 FPS/峰值显存。

### 2.2 Stage B：6 卡 `bf16` DDP 顺序双臂全联合端到端微调（过夜主阶段，`~7–10h`）
1. 先用 6 卡（`1,2,3,4,6,7`）按锁定轮数训练 **`E2E_MOTIP_BASE_FT`**（`seed 13`，固定末轮权重），校验零非有限步与 CPU 逐位重载一致。
2. 再用 6 卡（`1,2,3,4,6,7`）以完全相同的片段顺序、步数与学习率日程训练 **`E2E_MOTIP_VDA_FT`**（`seed 13`，固定末轮权重），额外逐 100 步记录 `L_vis`、`L_sep`、`out_proj` 权重范数与残差比例 `||Δf_vis|| / ||embed_detr||`，校验零非有限步与 CPU 逐位重载一致。

### 2.3 Stage C：完整 `val25` 零调参双协议闭环评测、CLEAR 剖解与 GPU 1 真机测速（`~0.8h`）
1. 在物理 GPU 1 对 `E2E_MOTIP_BASE_FT` 与 `E2E_MOTIP_VDA_FT` 执行完整 `val25`（25 段 / 25,508 帧）官方 `TrackEval` 评测，均跑固定双协议（主协议 **`hungarian@0.30`**，副协议上游默认 **`object-max@0.20`**，严禁 `val25` 扫阈选优）。
2. 运行精确 `CLEAR` 错因剖析（总 IDSW、高交叠 `IoU>=0.30` IDSW、缺口后 IDSW、配对错例样本）及 `dancetrack0004` `1..200` 物理截断前缀一致核验。
3. 在 **物理 GPU 1** 对三组（`OFFICIAL_ZERO_FT / BASE_FT / VDA_FT`）实测 `batch=1` 端到端延迟分解（`DETR` 前向、`VDA RoIAlign+Adapter`、`TrajectoryModeling+IDDecoder`）、总 FPS 与峰值显存（GiB）。

### 2.4 Stage D/E：晋级门裁决、报告导出与干净停机
- **晋级门（进 S30 多种子 + 官方 `test35` 冲 `70+`，按主协议 `hungarian@0.30`）：**
  - `E2E_MOTIP_VDA_FT` 须达 **`val25 HOTA >= 65.5`**；
  - 相对同日程微调对照 `E2E_MOTIP_BASE_FT` 净增 **`>= +1.0 HOTA`** 且 **`>= +1.5 AssA`**，且 `DetA` 退化不超过 `-0.3`；
  - 相对冻结官方零微调 `E2E_MOTIP_OFFICIAL_ZERO_FT（本轮同阈值实测主协议HOTA）` 净增 **`>= +0.8 HOTA`**。
- 无论过门与否均只跑 1 轮，导出完整报告包至 `reports/feasibility/s29_e2e_motip_vda_adapter_train40_20261209/`，更新 `reports/README.md`、`docs/progress_log.md`、`docs/a2a/LATEST.md`，**停在 Stage E，不自动 commit/push**。

- **资源上限：** 物理 GPU `1,2,3,4,6,7`（永久禁用 0 与 5）；目标 `<= 11.0h` 墙钟 / `<= 66.0 GPUh`（硬上限 `14.0h / 84.0 GPUh`）；新增数据盘 `<= 15.0 GiB` 且保留 `>= 50.0 GiB` 空闲；兼容修复上限 `2` 次。

## 服务器执行记录（用户口径选择前，2026-12-09）

- 已快进拉取`f66c5a0`，S29执行脚本位于`scripts/s29_*.py`。原始协议保持v1并独立快照保存，未擅自改阈值或晋级参照。
- 官方MOTIP权重SHA为`c642793c1f3d526aa8537d59bc6a3d201b44b16099076519ffad5ec379050800`，MOTIP固定`ffc0e905`；train40/val25的41,796/25,508帧、GT及seqinfo哈希一致且名单不交叠。test35与SportsMOT未读取。
- 实际原模型参数59,141,664，Adapter新增478,785（0.8096%），满足<=3%；协议约41.8M仅为原估计。CPU719个共享状态张量相同。GPU1真实220帧验证Step-0的embeddings/boxes/ID logits/在线输出逐位一致，物理200帧前缀一致。
- 两臂6rank各50步BF16均有限，VDA首次反向的context/visibility/out_proj、DETR主干/编码器/解码器、TrajectoryModeling与IDDecoder同时非零。两臂原生采样日程哈希一致。原生30帧片段、4帧DETR反传、anchor_stride4，10,179片段/轮，1,697步/rank/轮（每轮3个DDP补齐片段）。
- 首次六卡elastic rendezvous在worker启动前SIGSEGV，保留`s29_a_50_E2E_MOTIP_BASE_FT_v1`。改为静态单机rendezvous后BASE v2与VDA v1短测成功，计兼容修复1/2。BF16使用两臂相同的MSDA FP32编译算子桥接，未修改上游源码。
- 实测max-rank中位步时BASE1.4685s/VDA1.8514s，按预写15%余量、2h评测报告预留计算，4轮投影9.308h/45.631GPUh，满足目标。该轮数仍是预算暂选，正式锁须在基线验收后完成。
- S29显式det/newborn0.50/0.50与历史S16基线0.30/0.60存在比较口径冲突。已向用户请求科学选择；未执行新val25指标、正式长训或后续晋级。建议按S29显式阈值重测零微调基线并用同口径实测值作+0.8门，待用户明确后形成协议v2。
- 工程证据路径`/media/imc/data/mot-data/runs/s29_e2e_motip_vda_adapter_train40_20261209/`。本阶段只有工程验收，不是HOTA提点。未自动commit/push。

## 用户授权的口径修订v2（正式基线结果前）

用户明确“那就按s29,你注明”。S29保留det/newborn0.50/0.50、hungarian@0.30主协议与object-max@0.20副协议；三组统一。历史S16的64.520来自0.30/0.60，仅作背景。官方零微调基线在本轮同阈值重新测得后，作为相对+0.8 HOTA门的参照。绝对65.5、相对BASE的+1.0 HOTA/+1.5 AssA及DetA下降不超过0.3均保持。协议v1、工程短测和待决报告保留；本修订发生于任何S29完整val25科研指标或长训结果产生前。基线验收与预算锁完成后自动执行B–E，停在报告导出，不开启新seed、test35或SportsMOT，也不自动commit/push。
