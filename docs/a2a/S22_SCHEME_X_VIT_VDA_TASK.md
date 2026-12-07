# S22（方案 X 第 1 轮）：`ViT-VDA` 邻居感知遮挡可见性解耦与时空关联协同

> 当前执行状态为 **`NOT_RUN / DESIGN_READY_SERVER_IMPL_ASSIGNED`**（仅立项与冻结协议；S22 特征提取、模型结构、异步调度与评测脚本由服务器端实现并锁入 `runtime_lock.json`）。
> 冻结协议：[s22_scheme_x_vit_vda_20261207.yaml](../../manifests/protocols/s22_scheme_x_vit_vda_20261207.yaml)。
> 前置依据：[S21 权威报告](../../reports/baselines/s21_clean_yolox_foundation_v2_20261207/README.md) · [S21 审计](../../reports/baselines/s21_clean_yolox_foundation_v2_20261207/EXPERIMENT_AUDIT.md) · [S21 错因诊断](../../reports/baselines/s21_clean_yolox_foundation_v2_20261207/diagnostics.json) · [S22 架构级调研](../research/s22_arch_e2e_vit_dit_survey_20261207.md)。
> 硬件安全基准：[GPU5 PCIe 掉线事故说明](../incidents/GPU5_PCIE_LINK_LOSS_20261201.md)（物理 GPU0 与 GPU5 永久禁用）。
> 规范依据：[AGENTS.md](../../AGENTS.md)、[研究端任务规范](../experiment_task_contract.md)、[服务器报告规范](../experiment_reporting.md)。

---

## 1. 身份、核心科学问题与论文主张定位

- **Task ID / 版本 / 日期：** `S22`（`s22_scheme_x_vit_vda_20261207`） / v1 / 2026-12-07。
- **直接承接的 S21 实证基线与瓶颈：**
  - `S21` 已完整过门（审计 `PASS`，`FOUNDATION_GATE_MET`），选定洁净底座 **`YOLOX_MOT17CH_TRAIN32_CLEAN`**（`dev8 DetA@0.30 = 76.493`, 拥挤 `69.974`, 非拥挤 `86.481`），并已导出完整 **`motion_train32` 检测缓存（`32` 段、`34,231` 帧、`269,354` 框）** 与 `dev8` 缓存；
  - 同检测流上零训练 `OCSORT_060_USEBYTE` 仅得 `43.168 HOTA / 25.915 AssA / 1,127 IDSW`，其中 **`805 / 1,127（71.4%）` 发生在 `IoU >= 0.30` 高交叠区**，**`883 / 1,127（78.3%）` 发生在检测缺口之后**，且在 `DetA = 82.81` 的非拥挤五段上纯运动 `AssA` 也只有 `31.66`。
- **S22 检验的论文核心假设（方案 X：`ViT-VDA`）：**
  在固定同一套 `S21` 洁净检测框上，从整框池化升级为 **“密集 ViT Patch Token + 邻居条件交叉注意力遮挡可见性解耦（`VDA`） + 遮挡中心偏移修正 + 可见性加权非对称记忆更新与时序关联（`VisAssoc`）”**，能否：
  1. 大幅超越纯运动基准 `B0_OCSORT_USEBYTE (43.168)`；
  2. 更关键地：**相对参数量严格匹配的等底座整框 ViT 时序关联基线 `B1_WHOLEBOX_VIT` 净胜 `>= +1.5 HOTA` 与 `>= +2.0 AssA`（逐视频 `>= 6/8` 胜出，显着压低 `high_overlap IDSW`）**？
- **防陷入止损门：** 本轮为方案 X 第 1 轮主线验证；若过门则在 `S23` 立刻冻结结构扩展至 `13/37/73` 多种子、`DanceTrack val/test`、`SportsMOT` 与 **`PersonPath22`（visible/full box 真值机理校验）**；若未过门则只允许至多 `1` 轮由诊断支持的定向调整（或切换备选：`CAMEL+2B/2A` / `方案 Y DEIMv2`）。

---

## 2. 架构与对照矩阵（同一 `S21` 洁净检测流，5 个台阶严密剥离）

### 2.1 视觉 Token 提取（Stage A 锁定并零 GT 缓存）

- **首选主提取器：`dinov2_vits14`**（`D=384`，LVD-142M 自监督预训练，0 帧 MOT/DanceTrack 暴露），由 `mot-det` 环境在 Stage A 验证可用并锁 SHA256；逐帧提取全图密集 patch token 后，对 `S21` 缓存检测框（`conf >= 0.10`）执行 `RoIAlign` 输出 **`7 × 7 × 384` 局部空间 token 网格**（`41,796` 帧全切分到 6 张允许物理卡异步抽取，仅读 RGB 与 `S21` 缓存，严禁读取 GT）。
- **确定性保底回退：** 若 Stage A 15 分钟内无法下载/校验 `DINOv2` 权重，自动切换并锁定 **`YOLOX_MOT17CH_TRAIN32_CLEAN`（S21 `final.pth` 冻结多尺度 PAFPN 特征图 + `RoIAlign 7×7`）**，零外部下载风险且 100% 洁净。

### 2.2 四条并行对照与方案 X 全架构

| 条件 ID | 模型结构与组件 | 训练损失与输入范围 | 科研验证职责 |
|---|---|---|---|
| `B0_OCSORT_USEBYTE` | 直接引用 `S21` 冻结结果（不重跑） | 零训练 | 纯运动+Byte 下限标尺（`43.168 HOTA / 25.915 AssA`） |
| `B1a_VIT_STATIC_BYTE` | 冻结均匀池化 ViT embedding 余弦 + Byte/Kalman 运动 | `train32` 内无泄漏标定阈/权重（零重头网络） | 量化“无学习适配器/无时序变换器”纯静态 ViT 外观收益 |
| **`B1_WHOLEBOX_VIT`** | **等参数量自注意力/MLP 整框对照**（无邻居跨目标交互、`m_i≡1`、`dx=dy≡0`）+ 相同 `VisAssoc` 时序关联头 | `[L_id_contrastive, L_assoc_bipartite]`，`motion_train32` `seed=13` | **最强同底座等容量对照**：剥离出纯 ViT+时序关联的底座分，严格匹配可训练参数量 `±5%` |
| `B2_VDA_MASK_ONLY` | 方案 X 去偏移消融：**邻居条件交叉注意力 `VDA`** 预测空间可见掩码 `m_i ∈ (0,1)^{7×7}` 与软锚点更新（`dx=dy≡0`）+ `VisAssoc` | 增加 `L_vis`（`train32` 透视 `y2` 交叠掩码 + 合成随机遮挡掩码）+ `L_sep` 重叠间隔损失 | 单独验证“遮挡局部 token 解耦 + 非对称防污染记忆”净增益 |
| **`X_OUR_FULL`** | **完整方案 X**：`VDA` 空间可见掩码 `m_i` + **遮挡中心偏移修正 `(dx, dy)`** + 去遮挡实例嵌入 + 可见性加权时序/跨缺口 `VisAssoc` | 全损失：`L_id + L_assoc + L_vis + L_shift（合成局部遮挡框中心回归）+ L_sep` | **主主张候选架构** |

---

## 3. 核心训练/因果与 6 卡混用调度约束（服务器实现要点）

1. **防历史/未来泄漏铁律（吸取 `S08/S16 c_v3/S19` 全部教训）：**
   - `L_vis` 与 `L_shift` 仅允许利用 `motion_train32` 自身 GT 框透视遮挡关系（`IoU>0` 时 `y2` 较小的后排框交叠区作弱遮挡代理）及 `train32` 单目标/邻居随机合成局部裁切遮挡生成监督；
   - `VisAssoc` 序列切片训练中的历史原型必须严格按时间先后因果构建，**严禁在推理或损失构建中窥视未来帧**；
   - `dev8` 闭环推理严格逐帧在线（`1..T`）执行且零 GT 访问；Stage A/C 前必须执行 **前缀一致性测试（`1..200` 帧结果与截断 `201..T` 后完全一致）**。
2. **阈值与后处理禁止在 `dev8` 调参：** 所有关联阈值与代价权重先在 `motion_train32` 内部留出验证片段或固定规则标定锁定，所有手臂在 `dev8` 使用完全一致的因果推理入口（高分/低分两阶段候选复用 `S21` `conf>=0.10` 缓存）。
3. **6 卡同步 / 异步混合调度（严格物理 GPU `1,2,3,4,6,7`，禁用 GPU0 与 GPU5）：**
   - **Stage A / B0 视觉 Token 抽取：** 把 `40` 个序列切分到 **`6` 张允许物理卡异步并发抽取**（每张卡绑固定 UUID，互不阻塞，仅约数分钟完成）。
   - **Stage B 模型训练：** `B1_WHOLEBOX_VIT`、`B2_VDA_MASK_ONLY`、`X_OUR_FULL` 与 `B1a` 标定等 **各自独立单卡异步并发运行于物理 GPU `1, 2, 3, 4`**（`CUDA_DEVICE_ORDER=PCI_BUS_ID`，每个 worker 只核对并锁自己绑定的单卡 UUID 空闲状态与前后健康检查，不因其它卡上的并发 worker 而误触发空闲拦截；GPU 0 与 GPU 5 全程严格禁用）。若 Stage A 测速发现某单卡显存/速度过慢需要加速，允许改回 2 卡/6 卡同步 DDP，但须记入 `runtime_lock.json`。
   - **Stage C 评测：** 按手臂/序列在可用卡异步执行 `dev8` 闭环与 CPU TrackEval + CLEAR 诊断。

---

## 4. 执行矩阵与停止点

| Stage | 内容 | 必须交付 | 通过门控 | 下一步 |
|---|---|---|---|---|
| **A：核验、ViT Token 抽取与结构锁** | 校验 `S21 train32/dev8` 缓存 SHA256；抽取 40 段 `7×7` ViT（或回退 FPN）Token；实现 `B1a/B1/B2/X` 并做 `100-step` smoke + `±5%` 参数量核对 + `1..200` 前缀因果测试 | `source_audit.json`、`runtime_lock.json`、Token 覆盖校验、参数对比表 | 零 dev8 重叠、0 硬件报错、参数误差 ≤5%、前缀严格一致 | **自动进 B** |
| **B：6 卡异步并发训练** | 在 `train32` 异步训练 `B1 / B2 / X`（及 `B1a` 内部标定），保存全曲线与末轮权重 CPU 零差重载 | `learning_curves.csv`、各臂权重 SHA256、逐卡前后健康检查 | 100% 步数有限、0 GPU 报错、末轮重载 diff=`0` | **自动进 C** |
| **C：`dev8` 闭环与 CLEAR 诊断** | 同一 `S21` 检测与 Token 流上严格在线跑通 `B1a / B1 / B2 / X` 官方 `TrackEval` 与 CLEAR 分类 | `aggregate_metrics.csv`、`per_sequence_metrics.csv`、`diagnostics.json` | 8/8 段 7,565 帧完整、零 GT 访问、导出零误差 | **自动进 D/E** |
| **D/E：消融对账、审计与停机** | 生成相对 `B1` 与 `B0 (43.168)` 的消融/逐视频增量表、案例与可见性/高交叠统计；交付至 `reports/feasibility/s22_scheme_x_vit_vda_20261207/` 并更新索引 | 完整报告包、`EXPERIMENT_AUDIT.md`、`CLAIMS_FROM_RESULTS.md` | 全检验 `PASS` | **严格停在 E；若过门由研究端定案 `S23` 多种子/`val`/`SportsMOT`/`PersonPath22`；不自动 commit/push** |

- **资源与安全上限：** 仅允许物理 GPU `1,2,3,4,6,7`，永久禁用 GPU 0 与 GPU 5；目标墙钟 `<= 10.0h` / 卡时 `<= 50.0 GPUh`（硬上限 `14.0h / 75.0 GPUh`）；新增数据盘占用 `<= 35 GiB`（保留 `>= 50 GiB` 空闲）；兼容性修复上限 `2` 次。
