# S22b（方案 X 第 2 轮收官修复）：`ImageNet-1K ViT-B/16` + 校准解耦 `VDA`

> 当前执行状态为 **`NOT_RUN / DESIGN_READY_SERVER_IMPL_ASSIGNED`**（仅立项与冻结协议；基于 [s22_assets.py](../../scripts/s22_assets.py)、[s22_model.py](../../scripts/s22_model.py)、[s22_train.py](../../scripts/s22_train.py)、[s22_track.py](../../scripts/s22_track.py) 另建 `s22b_*.py` 实施以下修复并锁入 `runtime_lock.json`，严禁覆盖既有 `S22` 产物）。
> 冻结协议：[s22b_scheme_x_vit_vda_v2_20261207.yaml](../../manifests/protocols/s22b_scheme_x_vit_vda_v2_20261207.yaml)。
> 前置依据：[S22 权威报告](../../reports/feasibility/s22_scheme_x_vit_vda_20261207/README.md) · [S22 审计](../../reports/feasibility/s22_scheme_x_vit_vda_20261207/EXPERIMENT_AUDIT.md) · [S22 结论范围](../../reports/feasibility/s22_scheme_x_vit_vda_20261207/CLAIMS_FROM_RESULTS.md) · [S21 报告](../../reports/baselines/s21_clean_yolox_foundation_v2_20261207/README.md)。
> 硬件安全基准：[GPU5 PCIe 掉线事故说明](../incidents/GPU5_PCIE_LINK_LOSS_20261201.md)（物理 GPU0 与 GPU5 永久禁用）。
> 规范依据：[AGENTS.md](../../AGENTS.md)、[研究端任务规范](../experiment_task_contract.md)、[服务器报告规范](../experiment_reporting.md)。

---

## 1. 身份、S22 四大定位根因与收官止损边界

- **Task ID / 版本 / 日期：** `S22b`（`s22b_scheme_x_vit_vda_v2_20261207`） / v1 / 2026-12-07。
- **为什么值得做这一轮最终修复（`S22` 的真实发现）：**
  - S22 虽未过门（`X = 40.962` vs `B1a = 44.453`），但源码与序列拆解暴露出它主要死在四个可精确定位的实现问题，而非机制无效——相反，**在同样受限的 PAFPN 特征与坏打分管线上，`B2_VDA_MASK_ONLY` 相对等参数 `B1` 仍稳定净胜 `+3.080 HOTA / +3.328 AssA`、`7/8` 胜出、`IDSW` 少 `1,237` 次**。
- **S22b 必须解决的四处具体问题（对应 S22 源码）：**
  1. **特征从“单类检测 `PAFPN`”换成“2012 `ImageNet-1K ViT-B/16` 裁切外观 Token”：** S22 因 `DINOv2`（2023 `LVD-142M`）无图像级排除清单退回 `YOLOX` 单类 PAFPN（通道压缩 `128×3` 后几乎不含身份外观信息）。本轮改用 `torchvision.models.vit_b_16(weights=IMAGENET1K_V1)`（**ILSVRC 2012 ImageNet-1K 冻结发布于 DanceTrack 2022 之前整整 10 年，时间线上 100% 自证零暴露！**），对每个 `S21` 框裁切 `224×224` 抽 `14×14` 局部 ViT patch token 并池化至 `7×7×768`，保留清晰人体局部外观与结构信息。
  2. **修掉导致 `0053` 崩盘（`22 -> 1,034 IDSW`）的未校准 `row_null` 打分与 `t-1` 过拟合：** S22 训练把 `t-1` 紧贴框直接当 `prediction` 让 `assoc` 刷到 `0.0012`，推理时却把多类 `cross_entropy` 的 `row_null` 当逐对 Sigmoid 中心，生生把极简 `0053` 拆出 `1,034` 次切换。S22b 必须改用：**① 变步长断链采样（`gap 1..12` + 随机丢帧）与 `±4%` Kalman 尺度框抖动**；**② 显式外观余弦 + 几何 IoU + 有界残差 `scores = (1 - w_app) * geo + w_app * cosine01 + 0.15 * tanh(pair_res)`**，配对称 InfoNCE + 中心校准 BCE 损失，并在 **`motion_train32` 留出尾部序列上逐臂独立标定 `(w_app, high_min, low_min)`**。
  3. **修掉导致 `0024` 暴跌 `-10.06` 点的粗暴清零合成遮挡与无条件 `shift`：** 改用**真实邻居切块复制粘贴（cut-paste）遮挡** + 孤立清晰目标上加 **`L_shift_null = ||shift||^2` 零偏移正则**，并在推理时**仅当遮挡严重度/重叠触发门限（如 `1 - quality >= 0.15` 且存在邻框或严重置信度衰减）才启用有界 `shift` 更新**，严禁扰动清晰无遮挡目标的 Kalman 状态。
- **硬止损规则（方案 X 最后一轮，`ROUND 2 EXIT`）：**
  - 本轮过门（`X_OUR_FULL` 或 `B2_VDA_MASK_ONLY` 相对最强 `max(B1_WHOLEBOX_VIT, B1a_VIT_STATIC_BYTE)` 净胜 **`>= +1.5 HOTA` 与 `>= +2.0 AssA`、`>= 6/8` 胜出、降低高交叠 `IDSW` 且超越 `B0=43.168`**）→ **立刻定型并进 `S23`（`13/37/73` 多种子 + `DanceTrack val/test` + `SportsMOT` + `PersonPath22` 可见框真值验证）**；
  - 若本轮仍未过门 → **永久止损 `方案 X`（禁止 `S22c`）**，按研究计划转向 **`方案 Y（DEIM / FDTA / LA-MOTR）`** 或 **`候补 1（洁净 CAMEL + 2B/2A）`**。

---

## 2. 技术细节与 6 卡混用执行矩阵

### 2.1 Stage A：权重时间线核验、`vit_b_16` Token 抽取与门前验收

1. **视觉主干来源锁：** 使用 `mot-det` 环境中 `torchvision.models.vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)`（如遇网络阻断，次选同样 2012 `ImageNet-1K` 的 `resnet50` `IMAGENET1K_V1`；**不得再回退到缺少身份信息的 `YOLOX PAFPN`**），记录发布年份 `2012`、权重路径与 `SHA256` 至 `source_audit.json` 与 `runtime_lock.json`。
2. **6 卡并发按视频抽取 `7×7×768` Crop Patch Tokens：** 严格读取 RGB 图像 + 校验哈希后的 S21 `MOT17CH` 洁净 `train32`（34,231 帧 / 269,354 框）与 `dev8`（7,565 帧）检测缓存（**零 GT 访问**），用 `bf16` 分批推理并存 `float16`。注意预估体积 `~347k × 49 × 768` 原始 fp16 约 ~25 GiB；若考虑存储效率与读写速度，允许在抽取脚本里用确定性空间 `14×14 -> 7×7` 池化并用 `float16` 存储（或固定随机正交/均值分组将 `768 -> 384`，控制在 `<= 25 GiB` 内并在 `source_audit.json` 如实登记）。
3. **修改前门验收（必须全部通过后才进 Stage B）：**
   - `B1_WHOLEBOX_VIT` 与 `X_OUR_FULL` 可训练参数量相差 **`<= ±5%`**；
   - `100-step` 训练 smoke 全步数有限；
   - **`dancetrack0001` 前缀截断测试（`1..200` 帧与完整序列前 200 帧逐字节一致）** 4 臂均通过。

### 2.2 Stage B–E：四臂异步并发训练、Held-out 标定与停止点

| Stage | 执行内容与控制要求 | 6 卡物理调度（禁用 GPU0/5） | 通过门槛 | 后续流向 |
|---|---|---|---|---|
| **A** | `ImageNet-1K ViT-B/16` 核验、40 段 `7×7` token 抽取、代码修改、`100-step` smoke、`±5%` 参数与 `1..200` 前缀核查 | 抽取阶段 **6 卡 (`1,2,3,4,6,7`) 异步**分片执行；smoke 在允许卡执行 | 0 dev8 重叠、0 硬件错、参数差 ≤5%、前缀一致 | **自动进 B** |
| **B** | 并行训练 `B1_WHOLEBOX_VIT`、`B2_VDA_MASK_ONLY`、`X_OUR_FULL`（变步长 `1..12` + 框抖动 + 切贴遮挡 + `L_shift_null` + 校准损失），完成后用 `train32` 尾部 `::8` 序列为 `B1a/B1/B2/X` 逐臂标定最优 `(w_app, high_min, low_min)`（或固定标定网格） | **4 张允许卡 (`1,2,3,4`) 异步并发单卡训练**，各查各卡前后健康与空闲 | 100% 步数有限、0 GPU 报错、末轮 CPU 重载 diff=0、标定全在 `train32` 内 | **自动进 C** |
| **C** | 在 `S21` 同检测与 `ViT` token 缓存上严格在线跑通 `B1a / B1 / B2 / X` 闭环，跑官方 `TrackEval` 与 `CLEAR` 错因剖析 + 校准前后对照 | 单卡并行/异步回放 `dev8`，CPU 评测 | 8/8 段 7,565 帧完整、零 GT 访问、导出与 TrackEval 完全对账 | **自动进 D/E** |
| **D/E** | 汇总结论并对照 `S22`、归档报告至 `reports/feasibility/s22b_scheme_x_vit_vda_v2_20261207/`，更新 `reports/README.md`、`progress_log.md`、`LATEST.md` | CPU 只读审核与打包 | 全核验 PASS | **停在 E；过门进 `S23`，未过则停止方案 X；不自动 commit/push** |

- **资源上限：** 严格物理 GPU `1,2,3,4,6,7`，永久禁用 GPU 0 与 GPU 5；目标 `<= 8.0h / 45.0 GPUh`（硬上限 `12.0h / 70.0 GPUh`）；新增数据盘 `<= 35 GiB`（保留 `>= 50 GiB` 空闲）；兼容性修复上限 `2` 次。
