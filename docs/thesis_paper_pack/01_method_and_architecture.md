# 01 · 邻域可见性、完整框修正与轨迹连接

> B2 对应 [s26_trackers.py](../../scripts/s26_trackers.py) 与 [s34_ablation_model.py](../../scripts/s34_ablation_model.py)。符号为写作说明，实验数字和历史偏差见[核查报告](06_thesis_and_icml_review_20261215.md)。

---

## 1. 研究动机与核心洞察

在群舞（DanceTrack）、球类竞技（SportsMOT）和动态机位拥挤行人（MOT17）场景中，主流 Tracking-by-Detection（TBD）面临两难：
1. **外挂 ReID / ViT 沉重且易被遮挡污染**：为每个检测框裁图再过独立 ReID/ViT 网络（如 `86M ViT-B/16`）带来近 `10×` 特征提取延迟与额外显存，且全框池化会把遮挡者的肢体/背景混入目标特征，引发关联漂移与记忆模板污染。
2. **纯运动启发式在长遮挡与非线性运动下可能失效**：OC-SORT/Kalman 在目标交错或急转弯后缺乏可区分外观线索，只能依赖短时几何外推。

**核心洞察**：单阶段检测器（如 `YOLOX-X`）的 `PAFPN` 特征金字塔在检测前向中**已经免费计算了包含空间语义的多尺度特征**；同时，检测框集合自身的**局部几何邻域关系**（哪些框与当前框高 IoU 重叠、相对位置和尺度如何）天然编码了“局部网格是否可能被邻居遮挡”的结构先验。因此，我们提出 **单通轻量邻域条件显式空间可见性路由（`B2_PAFPN_RT`）**：**复用检测器 `PAFPN` 特征，在 356,353 参数对照上增加 `129` 个预测头参数，用于估计 `7×7` 空间可见性权重**，用于单帧池化、匹配与时序记忆。

---

## 2. 网络架构与精确数学形式化

### 2.1 单次前向共享特征提取（Single-Pass `PAFPN` RoIAlign）
给定第 $t$ 帧图像与冻结 `YOLOX-X (800×1440)` 检测框集合 $\{\mathbf{b}_i = (x_1, y_1, x_2, y_2, s_i)\}_{i=1}^{N_t}$：
- 直接从检测器已计算的 `PAFPN` 特征图做 `RoIAlign`，得到每个目标的 $G \times G \times C$ 空间网格特征（$G=7$，$G^2=49$，$C=256$）；
- 经层归一化与线性投影加可学习 2D 网格位置编码 $\mathbf{P} \in \mathbb{R}^{49 \times D}$（$D=128$）：
  $$\mathbf{X}_i^{(0)} = \mathrm{Linear}_{256 \to 128}\!\big(\mathrm{LN}(\mathbf{F}_i)\big) + \mathbf{P} \in \mathbb{R}^{49 \times 128}$$
- 将 $\mathbf{X}_i^{(0)}$ 还原为 $7 \times 7 \times 128$ 并做 $2 \times 2$ 自适应平均池化得到自身 4 个象限摘要，叠加标准象限相对坐标 $(\pm 0.25, \pm 0.25, 0.5, 0.5)$ 经几何编码器 $\phi_{\text{geo}}: \mathbb{R}^4 \to \mathbb{R}^{128}$（`Linear(4,128)-GELU-Linear(128,128)`）得到自身上下文键：
  $$\mathbf{Q}^{\text{own}}_i = \mathrm{Pool}_{2\times 2}(\mathbf{X}_i^{(0)}) + \phi_{\text{geo}}(\mathbf{g}_{\text{quad}}) \in \mathbb{R}^{4 \times 128}$$

### 2.2 邻域条件空间跨注意力（Neighborhood-Conditioned Spatial Cross-Attention）
对于当前帧中每个目标 $i$，计算其与同帧其他目标的框交并比 $\mathrm{IoU}(\mathbf{b}_i, \mathbf{b}_j)$，选取 IoU 最大的前 $K$ 个邻居（$K = \mathrm{NEIGHBORS} = 3$，仅保留 $\mathrm{IoU} > 0$ 者，其余做 `key_padding_mask` 屏蔽）。对每个邻居 $j \in \mathcal{N}_K(i)$，构造尺度归一化相对几何特征并截断至 $[-4, 4]$：
$$\mathbf{g}_{i,j} = \mathrm{clip}_{[-4,4]}\!\left(\frac{c_x^j - c_x^i}{w_i},\; \frac{c_y^j - c_y^i}{h_i},\; \log\frac{w_j}{w_i},\; \log\frac{h_j}{h_i}\right) \in \mathbb{R}^4$$
将邻居的 4 个象限特征与**共享**几何编码器 $\phi_{\text{geo}}(\mathbf{g}_{i,j})$ 相加，并与自身象限拼接构成多头交叉注意力的键/值集合（最多 $4 + 4K = 16$ 个 token）：
$$\mathbf{K}_i = \big[\mathbf{Q}^{\text{own}}_i;\; \{\mathbf{Q}^{\text{own}}_j + \phi_{\text{geo}}(\mathbf{g}_{i,j})\}_{j \in \mathcal{N}_K(i)}\big] \in \mathbb{R}^{(4+4K)\times 128}$$
使用 4 头交叉注意力（`MultiheadAttention(128, 4)`）+ 残差层归一化 + 两层 FFN（`128 → 256 → 128`）更新 49 个空间网格特征：
$$\mathbf{H}_i = \mathrm{LN}\!\Big(\tilde{\mathbf{H}}_i + \mathrm{FFN}(\tilde{\mathbf{H}}_i)\Big), \quad \tilde{\mathbf{H}}_i = \mathrm{LN}\!\Big(\mathbf{X}_i^{(0)} + \mathrm{MHA}(\mathbf{X}_i^{(0)}, \mathbf{K}_i, \mathbf{K}_i)\Big) \in \mathbb{R}^{49 \times 128}$$

### 2.3 显式 `7×7` 空间可见性路由与去遮挡池化（预测头 `+129` 参数）
- **本文 `B2_PAFPN_RT`**：接单层线性头 `nn.Linear(128, 1)`（仅 $128 + 1 = \mathbf{129}$ 个参数）为 49 个空间格子预测可见性逻辑值 $z_{i,g}$ 与可见性掩码 $m_{i,g} = \sigma(z_{i,g}) \in (0,1)$，据此执行可见性加权空间池化与标量质量估计：
  $$\mathbf{e}_i = \mathrm{L2Norm}\!\left(\frac{\sum_{g=1}^{49} m_{i,g}\,\mathbf{h}_{i,g}}{\max\!\big(\sum_{g=1}^{49} m_{i,g},\; 10^{-5}\big)}\right) \in \mathbb{R}^{128}, \qquad q_i = \frac{1}{49}\sum_{g=1}^{49} m_{i,g} \in (0,1)$$
- **近等参数对照 B1** 保留空间注意力和时序网络，关闭邻域键拼接，使用均匀池化和固定质量值 1。B2 共有 356,482 个可训练参数，B1 为 356,353。两者还改变了注意力输入、辅助损失和训练时遮挡增强的使用，差值衡量整套方法。S34 的“空间”分支包含邻居和分离损失，“质量”分支同时作用于时间编码、记忆权重和成对打分。

### 2.4 质量加权时序记忆编码（Quality-Aware Temporal Memory）
每条活跃轨迹维护最近 $H = 4$ 帧历史观测槽位 $\{\mathbf{e}_{k,\tau}, \Delta t_{k,\tau}, q_{k,\tau}\}_{\tau=1}^H$（最大跟踪龄 $A_{\max}=30$）。将归一化时间差与可见性质量 $(\Delta t / A_{\max}, q)$ 经时间-质量 MLP（`2 → 128 → 128`）注入特征后送入 1 层 Pre-Norm Transformer 编码器（`d=128, 4 heads, FFN=256`），再按**可见度正比、时间龄衰减**权重汇总为抗污染轨迹原型：
$$\bar{\mathbf{e}}_k = \mathrm{L2Norm}\!\left(\frac{\sum_{\tau=1}^H w_{k,\tau}\,\mathbf{v}_{k,\tau}}{\max\!\big(\sum_{\tau=1}^H w_{k,\tau},\; 0.1\big)}\right), \qquad w_{k,\tau} = \frac{\mathbb{I}_{\text{valid}}\cdot \max(q_{k,\tau}, 0.1)}{1 + 0.1\,\Delta t_{k,\tau}}$$

### 2.5 成对关联打分头（Pairwise Association Head）
对当前检测 $i$ 与轨迹 $k$ 的卡尔曼预测框 $\hat{\mathbf{b}}_k$，拼接外观绝对差 $|\mathbf{e}_i - \bar{\mathbf{e}}_k| \in \mathbb{R}^{128}$ 与 8 维多线索证据（相对中心偏移、对数尺度比、外观余弦相似度、框 IoU、可见性调制检测置信度 $s_i \cdot q_i$、归一化轨迹缺失龄 $\text{age}_k / 30$），经末层零初始化 MLP（`136 → 128 → 1`）输出成对关联得分，与运动 IoU 代价按训练尾段标定权重融合执行匈牙利匹配。

---

## 3. 训练目标、遮挡增强与训练尾段标定协议

### 3.1 多任务监督损失（仅训练 `6` 轮）
$$\mathcal{L} = 1.0\,\mathcal{L}_{\text{assoc}} + 0.5\,\mathcal{L}_{\text{InfoNCE}} + 0.35\,\mathcal{L}_{\text{vis}} + 0.1\,\mathcal{L}_{\text{sep}}$$
- **几何可见性代理**。以 GT 框下沿更低的对象为潜在前景，将落入其框内的网格中心置为不可见。该标签依赖视角，不是真实深度或像素可见性标注。S30 v2 的对照支持特定跟踪设置下的差异，未直接验证深度排序。
- **遮挡模拟数据增强**：训练采样间隔 `MAX_GAP = 12`，结合 `Cut-Paste` 合成遮挡、`Box-Jitter` 与随机缺帧 `Gap-Keep`，优化器采用 `AdamW`（`weight_decay=0.01`），按计划训练 **6 epochs**（单种子约数十分钟）完成既定训练，无验证集早停挑轮（固定取末轮 `epoch 6`）。

### 3.2 训练尾段校准与 `STRICT_HIGH_EMIT` 发射策略
- **训练尾段标定（验证集用于阶段评估）**：在训练集按固定步长留出尾帧（如 DanceTrack `train40[::8]` 5 段尾段、SportsMOT `sports_train[::9]` 5 段尾段、MOT17 `MOT17-train-half` 末 15% `402` 帧），在离散网格 `WEIGHTS = (0.25, 0.40, 0.55)`、`HIGH = (0.35, 0.43, 0.51, 0.58)`、`LOW = (0.30, 0.38, 0.46)`（满足 `LOW <= HIGH`）上自动选定关联融合权重与两阶段阈值。
- **`STRICT_HIGH_EMIT` 输出策略（S24 冻结）**：保留低分框参与轨迹内部状态延续，但仅在匹配检测分数 `> 0.60` 时对外发射轨迹行，用于控制对外输出的误检和漏检权衡。

## 4. 冻结分割轨迹的输出框修正（M3）

[特征和损失](../../scripts/s36_amodal.py) 与[输出逻辑](../../scripts/s36_engine.py#L953)共同确定机制。A0 从持久 SAM 2.1 轨迹读取可见框；A1 在匹配检测满足可靠性、尺寸和覆盖条件时替换为检测框；A2 使用 M3。三者共享上游轨迹与帧，A2 不改轨迹编号，也不把修正框写回分割记忆。

M3 读取 22 个标量，包含归一化可见框 4 维、匹配检测状态与相对几何 6 维、质量与重叠 3 维、历史尺度及比例 4 维、邻居存在标记与几何 5 维。网络为两层宽 96、带 LayerNorm 和 SiLU 的 MLP，末层 4 维零初始化，共 12,292 个参数。该计数不含检测器和 SAM。输入无需额外视觉嵌入，质量量仍由视觉系统产生。

对原框中心和宽高 `(cx,cy,w,h)`，令 `d = a · tanh(MLP(x))`。当 `nu ≥ 0.85` 且 `miou < 0.08` 时 `a = 0.25`，否则取 0.75。中心增加 `(w·d₁,h·d₂)`，宽高乘以 `exp(clip(d₃:₄, −0.4, 0.75))`，输出限制在图像内。允许缩小、放大和平移。训练时按帧一对一匹配 GT，保留 IoU ≥ 0.35，以 GIoU 损失加 15 倍按图像尺寸归一化的加权 Smooth L1 训练。匹配筛选限制了对极端遮挡的解释范围。

## 5. 前视窗口内的片段连接

[A3–A5 实现](../../scripts/s36_st_idc.py)共享 A2 输出。A3 以双向运动外推、尺度与 IoU 打分。A4 使用时序端点、SAM 对象指针和几何证据学习连接分数。A5 先按连续严重碰撞规则切分，再学习连接。连接后同帧重复 ID 会去重，输出行数可能改变。三组均允许最多 60 帧前视。测试端先生成缓存再处理片段，前缀一致性检查覆盖指定片段，未验证所有流式输入的最坏延迟。
