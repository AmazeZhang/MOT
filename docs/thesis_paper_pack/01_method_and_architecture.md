# 01 · 核心方法与网络架构详述（`B2_PAFPN_RT`）

> **源码核验依据**：本文所有网络结构、张量维度、超参数与损失权重均逐行核对自实际运行代码 [`scripts/s26_trackers.py`](../../scripts/s26_trackers.py)（`TemporalAssociation`, lines 69–168）、[`scripts/s22_model.py`](../../scripts/s22_model.py) 与 [`scripts/s24_track.py`](../../scripts/s24_track.py)（`PolicyTracker`），与论文/实验报告完全一致。

---

## 1. 研究动机与核心洞察

在群舞（DanceTrack）、球类竞技（SportsMOT）和动态机位拥挤行人（MOT17）场景中，主流 Tracking-by-Detection（TBD）面临两难：
1. **外挂 ReID / ViT 沉重且易被遮挡污染**：为每个检测框裁图再过独立 ReID/ViT 网络（如 `86M ViT-B/16`）带来近 `10×` 特征提取延迟与额外显存，且全框池化会把遮挡者的肢体/背景混入目标特征，引发关联漂移与记忆模板污染。
2. **纯运动启发式在长遮挡与非线性运动下崩溃**：OC-SORT/Kalman 在目标交错或急转弯后缺乏可区分外观线索，只能依赖短时几何外推。

**核心洞察**：单阶段检测器（如 `YOLOX-X`）的 `PAFPN` 特征金字塔在检测前向中**已经免费计算了包含空间语义的多尺度特征**；同时，检测框集合自身的**局部几何邻域关系**（哪些框与当前框高 IoU 重叠、相对位置和尺度如何）天然编码了“局部网格是否可能被邻居遮挡”的结构先验。因此，我们提出 **单通轻量邻域条件显式空间可见性路由（`B2_PAFPN_RT`）**：**零外挂主干、单次前向共享 `PAFPN` 特征、仅增 `129` 个可训练参数预测 `7×7` 空间可见性权重**，同步净化单帧表观与轨迹时序记忆。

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

### 2.3 显式 `7×7` 空间可见性路由与去遮挡池化（仅 `+129` 参数！）
- **本文 `B2_PAFPN_RT`**：接单层线性头 `nn.Linear(128, 1)`（仅 $128 + 1 = \mathbf{129}$ 个参数）为 49 个空间格子预测可见性逻辑值 $z_{i,g}$ 与可见性掩码 $m_{i,g} = \sigma(z_{i,g}) \in (0,1)$，据此执行可见性加权空间池化与标量质量估计：
  $$\mathbf{e}_i = \mathrm{L2Norm}\!\left(\frac{\sum_{g=1}^{49} m_{i,g}\,\mathbf{h}_{i,g}}{\max\!\big(\sum_{g=1}^{49} m_{i,g},\; 10^{-5}\big)}\right) \in \mathbb{R}^{128}, \qquad q_i = \frac{1}{49}\sum_{g=1}^{49} m_{i,g} \in (0,1)$$
- **严格等容量对照 `B1_PAFPN_RT`**：完全共享所有主干、几何编码器、空间注意力、时序 Transformer 与成对打分层的参数与随机初始化，仅关闭邻域键拼接并令 $m_{i,g} \equiv 1, q_i \equiv 1$（即均匀全框池化）。两者可训练参数量分别为 **`356,482`（`B2`）vs `356,353`（`B1`）**，仅差 **`+129` 参数（`+0.036%`）**，从结构上彻底排除了“参数扩容红利”。

### 2.4 质量加权时序记忆编码（Quality-Aware Temporal Memory）
每条活跃轨迹维护最近 $H = 4$ 帧历史观测槽位 $\{\mathbf{e}_{k,\tau}, \Delta t_{k,\tau}, q_{k,\tau}\}_{\tau=1}^H$（最大跟踪龄 $A_{\max}=30$）。将归一化时间差与可见性质量 $(\Delta t / A_{\max}, q)$ 经时间-质量 MLP（`2 → 128 → 128`）注入特征后送入 1 层 Pre-Norm Transformer 编码器（`d=128, 4 heads, FFN=256`），再按**可见度正比、时间龄衰减**权重汇总为抗污染轨迹原型：
$$\bar{\mathbf{e}}_k = \mathrm{L2Norm}\!\left(\frac{\sum_{\tau=1}^H w_{k,\tau}\,\mathbf{v}_{k,\tau}}{\max\!\big(\sum_{\tau=1}^H w_{k,\tau},\; 0.1\big)}\right), \qquad w_{k,\tau} = \frac{\mathbb{I}_{\text{valid}}\cdot \max(q_{k,\tau}, 0.1)}{1 + 0.1\,\Delta t_{k,\tau}}$$

### 2.5 成对关联打分头（Pairwise Association Head）
对当前检测 $i$ 与轨迹 $k$ 的卡尔曼预测框 $\hat{\mathbf{b}}_k$，拼接外观绝对差 $|\mathbf{e}_i - \bar{\mathbf{e}}_k| \in \mathbb{R}^{128}$ 与 8 维多线索证据（相对中心偏移、对数尺度比、外观余弦相似度、框 IoU、可见性调制检测置信度 $s_i \cdot q_i$、归一化轨迹缺失龄 $\text{age}_k / 30$），经末层零初始化 MLP（`136 → 128 → 1`）输出成对关联得分，与运动 IoU 代价按训练尾段标定权重融合执行匈牙利匹配。

---

## 3. 训练目标、遮挡增强与零泄漏标定协议

### 3.1 多任务监督损失（仅训练 `6` 轮）
$$\mathcal{L} = 1.0\,\mathcal{L}_{\text{assoc}} + 0.5\,\mathcal{L}_{\text{InfoNCE}} + 0.35\,\mathcal{L}_{\text{vis}} + 0.1\,\mathcal{L}_{\text{sep}}$$
- **几何邻域可见性伪标签（`y2`）**：无需人工像素标注或重型分割教师，直接由训练帧同帧 GT 框的局部遮挡几何关系计算 `7×7` 格子可见性目标 $y_{i,g} \in [0, 1]$（S30 v2 证明该几何遮挡相对排序显著优于 `SAM 2.1` 人体背景剪影占空比）。
- **遮挡模拟数据增强**：训练采样间隔 `MAX_GAP = 12`，结合 `Cut-Paste` 合成遮挡、`Box-Jitter` 与随机缺帧 `Gap-Keep`，优化器采用 `AdamW`（`weight_decay=0.01`），仅需 **6 epochs**（单种子约数十分钟）即可收敛，无验证集早停挑轮（固定取末轮 `epoch 6`）。

### 3.2 严格零泄漏校准与 `STRICT_HIGH_EMIT` 发射策略
- **留出训练尾段标定（零验证集调参）**：在训练集按固定步长留出尾帧（如 DanceTrack `train40[::8]` 5 段尾段、SportsMOT `sports_train[::9]` 5 段尾段、MOT17 `MOT17-train-half` 末 15% `402` 帧），在离散网格 `WEIGHTS = (0.25, 0.40, 0.55)`、`HIGH = (0.35, 0.43, 0.51, 0.58)`、`LOW = (0.30, 0.38, 0.46)`（满足 `LOW <= HIGH`）上自动选定关联融合权重与两阶段阈值。
- **`STRICT_HIGH_EMIT` 输出策略（S24 冻结）**：保留低分框参与轨迹内部状态延续，但仅在匹配检测分数 `> 0.60` 时对外发射轨迹行，显著抑制高重叠误检与身份切换。
