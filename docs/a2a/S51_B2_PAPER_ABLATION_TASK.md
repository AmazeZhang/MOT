# S51 v1.1 · VisRoute / B2 小论文审稿闭环补证（`PAFPN_B2_K0` 邻域隔离 + `S34` 四配置三种子补全 + 同检测流公开基线）

**2026-12-18 · 研究设计冻结（v1.1），待用户下发。尚未执行。** [冻结协议](../../manifests/protocols/s51_b2_paper_ablation_v1_20261218.yaml) · [A0 仓库检查](../../scripts/s51_check_handoff.py) · [A2A 规范](../experiment_task_contract.md) · [模板](../templates/server_experiment_task.md) · [汇报规范](../experiment_reporting.md)。独立于已结案的 S49（`ARCHIVE_STOP`）与 S50（`COMPLETED / STOP`），不改动任何历史运行目录或基线代码。

> **v1.0 → v1.1 修订摘要**：① 补全全部 23 项静态文件锁（21 份 MOT 上游脚本/协议/全精度锚点表 + 1 份本任务书 + 1 份 CPU 检查脚本，全部 64 位 SHA-256 核验）；② 事前锁死邻域收益主张门中的“≥2/3 种子正向”为**同一批至少 2/3 个随机种子的 `ΔHOTA > 0` 与 `ΔAssA > 0` 同时满足**；③ 明确按 `<attempt>/<arm>/seed_<seed>` 三级隔离目录、双端设种及 A1 三项数值对齐断言（同权 `K=3 == 原 B2`、无重叠 `K=0 == K=3`、12 步多步并集非零有限梯度）；④ 显式锁定 `valid_tuples: 27`、Stage D 对照全精度原表复核 `0.0` 误差、优先复用 `S34` 统一重标 `s13` 及 `OC_SORT` 仓来源与默认超参。

---

## 1. 身份、决策与服务器领取第一步

- **任务 ID / 版本 / 日期**：`s51_b2_paper_ablation_v1_20261218` / `v1.1` / `2026-12-18`
- **设计依据基线提交（MOT 仓库）**：`05d84a146d2447bd76ec82a0516e8620d254108a`（仅作设计溯源，服务器禁止 `git checkout` 回退至该提交）。
- **前置权威报告与已知结果**：
  - [S26 报告](../../reports/feasibility/s26_yolox_train40_realtime_and_motip_20261209/README.md)（冻结 `train40 YOLOX-X` 底座与 `PAFPN` 缓存，`s13` 测速 `19.40 FPS / 0.755 GiB`）；
  - [S27 报告](../../reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/README.md)（DanceTrack `val25` 3 种子锚点：`B1_PAFPN_RT = 57.063538 ± 0.115009`，`B2_PAFPN_RT = 59.607327 ± 0.583293`，`ΔHOTA = +2.543789`）；
  - [S34 报告](../../reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/README.md)（`s73` 四配置与 $K$ 消融：[ablation_2x2_and_k.csv](../../reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/ablation_2x2_and_k.csv) 与 `s13` `STRICT_HIGH_EMIT` 统一复核：[seed13_unification.csv](../../reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/seed13_unification.csv)）；
  - `S49`（`ARCHIVE_STOP`）与 `S50`（`COMPLETED / STOP`）均已独立结案关闭，不与本任务混用资产。
- **为什么现在做、任务类别与唯一主问题**：
  - **任务类别**：`VisRoute`（仓库代号 `B2_PAFPN_RT`）小论文审稿闭环消融与同底座公平对照补证（**小论文表 1 与表 4 缺口封口**，非新算法探索，不扩充至第二库或测试集）。
  - **主问题**：在冻结 `train40 YOLOX-X PAFPN` 特征、完全一致的 `356,482` 参数量、四项联合损失（`L_assoc + L_InfoNCE + L_vis + L_sep`）与 `Cut-Paste` 增强下：
    1. **Part A（邻域隔离）**：邻域条件空间交叉注意力（`K = 3`）相对纯本框可见性路由（`PAFPN_B2_K0`, `K = 0`）是否产生可跨 3 种子复现的闭环 HOTA / AssA 净增益？
    2. **Part B（四配置三种子补全）**：`S34` 在 `seed 73` 上观察到的四配置排序（`Shared-Base < VisRoute-QMem < VisRoute-Spatial < VisRoute`）与正向描述性交互在全 3 种子 `{13, 37, 73}` 上是否保持稳健？
    3. **Part C（同检测流公开 TbD 基线）**：在完全相同的冻结 `S26 val25` 检测框流上，`B2_PAFPN_RT` 相对本地 `third_party/OC_SORT` 自带的原生 `ByteTrack`（`BYTETracker`）与纯 `OC-SORT`（`use_byte=False`）的精确同底座净增益是多少？
- **正向 / 负向 / 不确定分别导致的论文决策（研究端裁决，不触发服务器自动扩张）**：
  - **若 Part A 达论文主张线**（3 种子均值 `B2(K=3) − B2(K=0) >= +0.50 HOTA` 且 `>= +0.80 AssA`，且**同一批至少 2/3 个随机种子的 `ΔHOTA > 0` 与 `ΔAssA > 0` 同时满足**）：小论文正式主张“同配方下允许使用前 $K=3$ 重叠邻框信息相对纯本框 `K=0` 具有跨种子复现的闭环增量”（仍明确不拆解邻框纹理与相对几何各自贡献）；
  - **若 Part A 任一项未达标**：**诚实保留全部 `K=0` 结果写入表 4**，论文叙事收缩为“完整可见性路由与质量记忆组合效应”，绝不追调 $K$ 或隐藏 `K=0`；
  - **若 Part B 3 种子复现四配置排序与正向描述性交互**：升级表 4 为全 3 种子均值 ± 标准差（明确表述为四配置组合消融与配置间描述性交互，因 `L_vis / Cut-Paste / L_sep / neighbors` 随配置同步开关，不宣称单算子因果分解）；若交互未在 3 种子复现，则在正文删去交互趋势表述；
  - **若工程中断或证据缺失（`INCONCLUSIVE`）**：停机回传已完成组与精确缺口，由研究端决定是否单补缺失组。

### 服务器领取与第一步

任务 ID 为 `s51_b2_paper_ablation_v1_20261218`。从 [LATEST](LATEST.md) 只领取这一项。先读 [AGENTS](../../AGENTS.md)，从服务器仓库根目录记录接收时间、实际 `HEAD` 与工作树。协议中的 `base_commit=05d84a1…` 是设计所依据的历史版本，勿回退到该提交。记录本次任务书、协议、检查脚本的 SHA-256 和含时区的冻结时间。协议、文件锁或入口冲突时立刻回传差异，禁止自行重算锁来放行。

下列为本地已验证过的纯 CPU 仓库交接检查命令。在服务器 A0 使用具备 PyYAML 的解释器（优先 `/home/imc/anaconda3/envs/mot-det/bin/python`）重新执行并保存 `stdout`、`stderr` 和退出码：

```sh
CUDA_VISIBLE_DEVICES='' python -B scripts/s51_check_handoff.py
```

预期返回 `PASS_REPO_ONLY`、`23` 项静态文件锁全过、`train40` 40 段 `41,796` 帧（拟合 `41,156` 帧 + 5 尾段 `640` 帧）、`val25` 25 段 `25,508` 帧、`27` 组有效标定三元组、`7` 组新学习拟合 / `189` 次标定 / `175` 段学习推理（`178,556` 帧次）/ 至少 `50` 段 CPU 公开基线推理（`51,016` 帧次）、物理允许卡 `[1,2,3,4,6,7]` 与 `s26` UUID 核对通过。该检查不访问服务器数据盘、真实 GT 或 GPU；通过后继续 A0 的运行期资产锁集成，不能据此直接跳入 B。

---

## 2. 科学设计

- **可否定假设**：
  - $H_{1}$：在保持 `spatial_mask=True`、`quality_memory=True`、相同 `356,482` 参数与全部损失/增强不变的前提下，关闭邻域交叉注意力（`K=0`）会导致 DanceTrack `val25` 3 种子闭环 HOTA 与 AssA 相对默认 `K=3` 明显下降。
  - $H_{2}$：`S34` `s73` 观察到的四配置排序（`Shared-Base < VisRoute-QMem < VisRoute-Spatial < VisRoute`）在 `seeds {13, 37, 73}` 均值口径下保持成立。
- **核心架构与代码实现责任**：
  - 模型数学核心**直接复用已锁定的 [s34_ablation_model.py](../../scripts/s34_ablation_model.py)**（`AblationTemporalAssociation`），其第 63 行 `if self.spatial_mask and self.neighbors > 0:` **原生支持 `neighbors=0` 且保持 `spatial_mask=True, quality_memory=True`**（但原 `ABLATION_ARMS` 注册表未含 `PAFPN_B2_K0`，且旧 [s34_worker_b.py](../../scripts/s34_worker_b.py) 写死 `SEED=73` 并按臂直接清理目录）。
  - **服务器实现责任**：新建完全隔离的脚本 `scripts/s51_{common,worker,baselines,score,run}.py`（禁止修改或覆盖 `s26_*`、`s27_*`、`s34_*`、`s50_*` 源码与历史输出目录），在 `s51` 独立字典中显式注册 `PAFPN_B2_K0 = dict(spatial_mask=True, quality_memory=True, neighbors=0)`，**按 `<attempt>/<arm>/seed_<seed>` 三级隔离输出目录**（禁止沿用旧 `s34_worker_b.py` 跨种子覆写清理逻辑），显式同步设置 `s26_trackers.SEED = seed`、`s26_detector.SEED = seed` 及 Python/NumPy/Torch 种子，并强制启用 `_setup_strict_calibration` `STRICT_HIGH_EMIT`。
  - **条件锚点复用策略**：优先复用 **`S34 Part 1B` 统一 `STRICT_HIGH_EMIT` 重标后的 `s13`**（[seed13_unification.csv](../../reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/seed13_unification.csv) 与 `S34` bundle）及 **`S27` 严格标定的 `s37 / s73`**（[aggregate_metrics.csv](../../reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/aggregate_metrics.csv) 与 `S27` bundle），使用前须在 A0 核对源文件、样本顺序、检查点 SHA-256 与最终标定参数，并如实披露 `s13` 历史非严格标定与 `S34` 统一标定数值一致但运行环境不宣称逐位相同的边界；不因历史标定口径差异而重训 `B1/B2`。
  - 注意：[s26_trackers.py](../../scripts/s26_trackers.py) 字符串分派要求组名包含 `"PAFPN"` 以进入 `kind="pafpn"` 路径，`PAFPN_B2_K0`、`PAFPN_QMEM_ONLY_K0`、`PAFPN_MASK_ONLY_K3` 均满足此约束。
- **数据来源、精确划分与历史披露**：
  - 数据集：官方 DanceTrack `train40`（40 段，41,796 帧）与 `val25`（25 段，25,508 帧），索引严格锁自 [S27 input_splits.json](../../reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/input_splits.json) 及 `S26/input_inventory.json`。
  - 标定留出：`train40[::8]` 5 段（`0001 / 0023 / 0044 / 0061 / 0080`）末 128 帧共 640 帧（与 `S27` / `S34` 逐帧一致），在 `train40` 拟合中排除（剩余 `41,156` 帧），仅用于 27 组 `STRICT_HIGH_EMIT` 离散网格标定。
  - 冻结检测与特征缓存：只读复用 `/media/imc/data/mot-data/runs/s26_yolox_train40_realtime_and_motip_20261209/detector_features/`（`conf >= 0.10`，`NMS IoU = 0.70`，`PAFPN 256×7×7` FP16）。禁止重训检测器或重提特征。
  - **历史使用披露**：DanceTrack `val25` 已在 `S16–S34` 中反复用于算法开发与评估，本轮结果定位为受控同底座消融闭环，不冒充全新未见测试集；严禁在 `val25` 上执行任何超参调节或早停。
- **GT 边界与严格因果时序**：
  - 训练与 640 帧尾段标定仅访问 `train40` GT；全部 `val25` 闭环推理（7 组学习臂 + 公开 TbD 基线）严格满足 `gt_read = false`、逐帧 `1..T` 在线演进、无未来帧访问。
  - 所有 7 组新学习臂必须在 `dancetrack0004`（`sorted(val25)[0]`）上通过 **1..200 帧物理截断前缀逐字节一致检验**（复用 `s34_worker_b.py::_physical_prefix_check`）。
  - `val25` GT 仅允许在所有预测文件及哈希封存（`blind_lock_all.json`）之后，在 Stage D 纯 CPU 评测中打开一次。
- **初始化、随机种子、有效参数与优化步数**：
  - 每个 `(arm, seed)` 均从随机初始化重新训练（禁止加载历史 `B2` 权重热启动），显式绑定 `s26_trackers.SEED = seed`、`s26_detector.SEED = seed` 以及 Python/NumPy/Torch 随机种子。
  - 有效参数量：`PAFPN_B2_K0`、`PAFPN_QMEM_ONLY_K0`、`PAFPN_MASK_ONLY_K3` 均为 `356,482`（与 `B2_PAFPN_RT` 完全相等；较 `B1_PAFPN_RT` `356,353` 仅差 `129` 参数可见性线性头）。注意 `PAFPN_B2_K0` 与 `PAFPN_QMEM_ONLY_K0` 在前向中不构造邻框键，但 `context_geometry` 模块仍由自身 $2\times 2$ 象限调用并参与梯度更新，须在 Stage A1 冒烟中按**12 步多步并集**记录各模块非零有限梯度参数量（因 `self.pair[-1]` 零初始化，首步部分上游梯度可为零）。
  - 训练配方：与 `S26/S27/S34` 逐项一致——FP32、关闭 TF32、`AdamW (lr=3e-4, weight_decay=0.01)`、余弦退火至 `0.1×`、`batch=3`、`grad_norm=2`、固定 **6 个 epoch**、仅取第 6 轮末权重（无早停、无选轮），记录实际总步数、样本曝光与逐轮损失曲线。
- **主指标、配对单位与不确定性口径**：
  - 主指标：官方 CPU TrackEval `pedestrian` `COMBINED_SEQ` **HOTA**（0–100 点，全精度导出），辅以 **AssA、DetA、IDF1、MOTA、IDSW** 及离线 CLEAR 拆解的 **高交叠 IDSW（`heavy_gt_overlap_iou030`）** 与 **间隔后 IDSW（`gap_unmatched_frames > 0`）**。
  - 配对单位：跨 3 种子 `{13, 37, 73}` 按同种子精确配对计算均值、样本标准差与配对差值；另导出 `25` 段逐视频描述性均值差及胜/平/负计数。`n = 3` 种子不作参数显著性检验（$p$ 值），门槛仅作为论文主张分级决策界线。

---

## 3. 执行矩阵、待解析项与资源安全

### 3.1 分阶段执行矩阵（授权后 `A0 → A1 → B → C → D → R` 自动推进）

| 阶段 | 输入与精确范围 | 操作 / 命令入口与实现责任 | 必须回传（Git 可读） | 硬门及可观测证据 | 通过 / 失败 / 缺证动作 |
|---|---|---|---|---|---|
| **A0**（CPU 预检与锁） | 协议锁定的 **23 项静态文件锁** + 运行期缓存/`pafpn_proj.pt`/`S27`/`S34` 锚点与 `OC_SORT` 仓库提交核验 | 先运行 `CUDA_VISIBLE_DEVICES='' python -B scripts/s51_check_handoff.py`；**服务器实现** `scripts/s51_common.py` 与运行期资产锁校验：核验 `pafpn_proj.pt` 与 `S26` 缓存哈希、`S27/S34` 锚点全精度 bundle、`OC_SORT` 提交哈希与可用接口、磁盘余额 `>= 50 GiB`、排除物理 GPU `0/5` | `run_manifest.json`、`checks.json`、`evidence/preflight.json`、`evidence/asset_locks.json` | `s51_check_handoff.py` 返回 `PASS_REPO_ONLY`（23/23 锁全过）；运行期缓存/投影/锚点哈希一致；`mot-det` 环境零变更；物理 `0/5` 零探测 | 通过 → 自动进 **A1**；任何资产/哈希冲突 → 立即停机进 **R**（`INCONCLUSIVE`） |
| **A1**（GPU 1 工程冒烟与对齐校验） | `PAFPN_B2_K0`（`s73`）12 步冒烟 + 参数/梯度/前向对齐三项断言 | **服务器实现** `scripts/s51_worker.py` 冒烟入口，仅占物理 GPU `1`（UUID 绑定）：① 校验 `PAFPN_B2_K0` 参数量 `== 356,482`、键值长度恒为 `4`、按**12 步多步并集**核验各模块非零有限梯度；② 同随机权重下核对 `K=3` `AblationTemporalAssociation` 与原 `s26` `B2` 前向输出及损失误差 `<= 1e-6`；③ 无重叠输入下核对 `K=0` 与 `K=3` 前向输出误差 `<= 1e-6`；④ 做 7 组耗时与剩余预算预估 | `evidence/smoke.json`（含参数量、多步并集有效梯度、三项数值对齐误差、12 步有限损失、显存与预计总耗时） | `params == 356,482`、`key_len == 4`、同权 `K=3==B2` 且无重叠 `K=0==K=3`（`<= 1e-6`）、零 NaN/Inf、预估 `<= 14.0 GPUh`、物理 `0/5` 零触碰 | 通过 → 自动进 **B**；数值异常/超预算/修完 2 次仍败 → 停机进 **R** |
| **B**（7 组学习臂训练+标定+盲态推理） | 7 组 `(arm, seed)`：`PAFPN_B2_K0` × `{13, 37, 73}`、`PAFPN_QMEM_ONLY_K0` × `{13, 37}`、`PAFPN_MASK_ONLY_K3` × `{13, 37}` | **服务器实现**并行调度在允许物理卡 `{1,2,3,4,6,7}`（每进程单 UUID 逻辑 `cuda:0`，目录严格按 `<attempt>/<arm>/seed_<seed>` 隔离），每组完整执行：6 轮 `train40` 拟合 → `train40[::8]` 640 帧 27 组 `STRICT_HIGH_EMIT` 标定 → `val25` 25 段无 GT 推理 → `dancetrack0004` 200 帧物理截断前缀检验 | `learning_curves.csv`、`evidence/fit_summary.csv`、`evidence/calibration_grid.csv`（`189` 行）、`evidence/blind_lock_b.json` | 7/7 组完成 6 轮无 NaN/Inf；7/7 组 25 段预测齐全且 `gt_read=false`；7/7 组 200 帧物理截断前缀 `PASS` | 全部 7 组通过 → 自动进 **C**；单组失败且修满 2 次仍败 → 保留已完成组直转 **R**（`INCONCLUSIVE`） |
| **C**（同检测流公开 TbD 基线，纯 CPU） | 冻结 `S26 val25` 25 段检测框（`conf >= 0.10`, `NMS 0.70`） | **服务器实现** `scripts/s51_baselines.py`（纯 CPU `CUDA_VISIBLE_DEVICES=""`），锁定 `third_party/OC_SORT` 仓库 commit、坐标/置信度格式、低分截断与输出策略，按默认超参零调参运行：`PUB_BYTETRACK`（`OC_SORT` 仓内置 `BYTETracker`）与 `PUB_OCSORT_NATIVE`（`OCSort`, `use_byte=False`），表内明确标注实现来源与默认阈值；离线 ReID 仅在 A0 检出本地现成资产时加跑 | `evidence/public_baselines_config.json`、`evidence/blind_lock_all.json`（封存 B+C 全部预测文件 SHA-256） | 必选 2 组公开基线各 25/25 段预测字段合法、`gt_read=false`、200 帧前缀 `PASS`、零 `val25` 调参 | 通过并锁定全部预测哈希 → 自动进 **D**；可选外部基线缺失不阻断，仅如实登记 `omissions` |
| **D**（纯 CPU 官方 TrackEval 与 3 种子聚合） | 锁定后的 7 组学习臂 + 2 组公开 TbD 预测 + 只读复用 `S34` 统一 `s13` 及 `S27` `s37/73` 锚点 | 纯 CPU (`CUDA_VISIBLE_DEVICES=""`) 复验 `blind_lock_all.json` 全部预测哈希与 `val25` GT 哈希后，**一次性**调用官方 TrackEval 与 CLEAR 事件拆解（同 `s34_worker_b.py::score_stage_b`），计算完整 3 种子均值/标准差、同种子配对差值与判定门；锚点 `0.0` 复核一律对照**全精度原始 bundle/CSV**（禁止拿 6 位舍入摘要作等值断言） | `aggregate_metrics.csv`、`per_sequence_metrics.csv`、`ablation_2x2_and_k0_3seed.csv`、`public_tbd_same_det.csv`、`evidence/gates.csv`、`evidence/clear_summary.json` | 9 组新运行总体与 `9×25 = 225` 逐段全齐；CLEAR 事件数 `==` 官方 IDSW；全精度源锚点复核误差 `0.0` | 通过 → 自动进 **R** |
| **R**（报告包交付与停机） | A0–D 全部产物 | 按 [报告包模板](../templates/report_bundle/README.md) 产出 `README.md`、`artifacts.json`、只读审阅 `EXPERIMENT_AUDIT.md` 与 `CLAIMS_FROM_RESULTS.md`，更新 [报告索引](../../reports/README.md)、[进度](../progress_log.md)、[LATEST](LATEST.md) 并**停止** | 完整报告包位于 `reports/feasibility/s51_b2_paper_ablation_v1_20261218/` | 源值复算误差 `0.0`、`artifacts.json` SHA-256 全过、未触碰 GPU `0/5`、未自动 `git commit/push` | **任务终点，立即停止，交研究端将表 1 / 表 4 回填小论文** |

### 3.2 预期运行规模计数
- **学习训练（Stage B）**：`7` 次 6-epoch 拟合（`PAFPN_B2_K0` × 3 + `PAFPN_QMEM_ONLY_K0` × 2 + `PAFPN_MASK_ONLY_K3` × 2），`7 × 27 = 189` 次尾段标定，`7 × 25 = 175` 段 `val25` 闭环推理（`178,556` 帧次）。
- **同检测流公开基线（Stage C）**：必选 `2` 组 × `25` 段 = `50` 段 `val25` 纯 CPU 推理（`51,016` 帧次）；若 A0 检出本地已有离线 ReID/BoT-SORT 资产且零改环境可运行，最多增 `1` 组（`25` 段）。
- **合并统计表（Stage D）**：与已冻结的 `S27/S34` 锚点（`B0`、`B1` × 3、`B2(K=3)` × 3、`QMEM_ONLY_K0 s73`、`MASK_ONLY_K3 s73`、`B2(K=1/5) s73`）无缝拼接，形成完整 3 种子四配置消融表与同底座公开基线对比表。

### 3.3 待解析项与默认选择
1. **`third_party/OC_SORT` 中的 `BYTETracker` / `OCSort` 类导入路径**：在 Stage A0 只读检视 `/media/imc/data/mot-data/third_party/OC_SORT/trackers/`。默认使用该目录内上游 `byte_tracker` 与 `ocsort_tracker`（原生默认阈值，不做任何 `val25` 网格调参）；若某个类在本地仓库缺失或与 `mot-det` 依赖不兼容，允许记录为 `omissions` 而不阻断核心 Part A/B 交付。
2. **可选离线 ReID 基线（如 `BoT-SORT` / `Deep OC-SORT`）**：在 Stage A0 仅做只读盘查 `/media/imc/data/mot-data/{third_party,weights}`；若无现成离线权重，**严禁联网下载或安装新包**，直接标记 `NOT_AVAILABLE_OFFLINE_OMITTED`。
3. **非服务器项（CodaBench 盲测分项 `B2-E3b`）**：已由用户于 2026-12-18 人工导出并归档（`#1094528 / #1094523 / #1094522`）。服务器严禁访问网络或上传任何 CodaBench 文件。

### 3.4 预算、修复边界与 GPU 安全红线
- **资源硬上限**：总墙钟 **`4.0` 小时**（预计 `1.5–2.2` 小时）；累计 GPU **`14.0 GPUh`**（预计 `6–8 GPUh`）；新增数据盘 **`10.0 GiB`**（保留剩余盘 `>= 50 GiB`）；工程实施上限 `90` 人分钟（含在总墙钟内）；预留 `20` 分钟用于 Stage R。
- **修复与尝试规则**：全轮累计最多 **`2` 次无语义兼容修复**（仅限路径、导入、日志、输出格式或脚本调度缺陷），独立尝试目录 `r0 / r1 / r2`，禁止覆盖旧尝试；OOM 时不得自动改 `batch_size`、精度、epoch 或数据划分。
- **GPU 与环境红线（严遵 [AGENTS.md](../../AGENTS.md)）**：
  - 物理 GPU **`0` 与 `5` 严禁使用且严禁健康探测**；仅允许物理 `{1, 2, 3, 4, 6, 7}`，按 [s26 协议](../../manifests/protocols/s26_yolox_train40_realtime_and_motip_20261209.yaml) 中的已核验 UUID 逐卡绑定单进程（`CUDA_DEVICE_ORDER=PCI_BUS_ID`，每进程仅见自身 UUID，逻辑 `cuda:0`）。
  - 任何新 Xid、PCIe Link Down、掉卡或非有限训练状态立即停止任务并保留失败现场。
  - 禁止修改 `/home/imc/anaconda3/envs/mot-det` 基础环境；CPU 阶段（A0、C、D、R）必须设置 `CUDA_VISIBLE_DEVICES=""`。

### 3.5 可执行工程门 vs 研究端审阅项
- **可执行工程硬门（服务器自检放行）**：
  1. `scripts/s51_check_handoff.py` 返回 `PASS_REPO_ONLY`（全部 23 项静态文件锁 100% 匹配）且运行期投影/缓存/锚点哈希 100% 匹配；
  2. `PAFPN_B2_K0` 参数量 `== 356,482`、12 步多步并集有效梯度非零有限、键值长度恒为 `4`、同权 `K=3==B2` 且无重叠 `K=0==K=3`（误差 `<= 1e-6`）；
  3. 7/7 学习臂与 2/2 必选公开基线完成全部 `25/25` 段 `val25` 推理、`gt_read == false`、200 帧物理截断前缀 `PASS`；
  4. Stage D 官方 TrackEval 导出与原始全精度评分误差 `0.0`，CLEAR 事件数逐段等于官方 IDSW。
- **研究端审阅与论文主张分级（Stage R 回传后由研究端裁决，不触发自动重跑）**：
  - **邻域信息整体收益主张（`B2(K=3)` vs `B2(K=0)`，3 种子均值，事前锁死）**：`ΔHOTA >= +0.50` 且 `ΔAssA >= +0.80` 且**同一批至少 2/3 个随机种子的 `ΔHOTA > 0` 与 `ΔAssA > 0` 同时满足** → 论文主张同配方下允许使用邻框信息的闭环增量；任一项未达即收缩回组合结论，完整保留 `K=0` 且不追调 $K$。
  - **四配置消融三种子稳健性**：核查四配置排序在 3 种子均值与逐种子下的保持比例，以及配置组合间描述性交互 `Full − (QMem + Spatial − Base)` 的 3 种子均值与方差。
  - **高交叠 IDSW 与案例抽样**：核查 `B2(K=3)` 相对 `B2(K=0)` 在高交叠 IDSW 与非高交叠 IDSW 上的净变化及最典型改善/恶化视频序列（`25` 段逐段配对差）。

---

## 4. 回传契约与停止点

- **权威报告目录**：`reports/feasibility/s51_b2_paper_ablation_v1_20261218/`（数据盘工作目录 `/media/imc/data/mot-data/runs/s51_b2_paper_ablation_v1_20261218/`）。
- **必须交付的 Git 可读核心文件**：
  - `README.md`、`run_manifest.json`、`checks.json`、`artifacts.json`、`EXPERIMENT_AUDIT.md`、`CLAIMS_FROM_RESULTS.md`；
  - `aggregate_metrics.csv`（全精度 9 指标 + 源定位）、`per_sequence_metrics.csv`（全精度 `25` 段逐视频）、`ablation_2x2_and_k0_3seed.csv`（直接对应小论文表 4）、`public_tbd_same_det.csv`（直接对应小论文表 1）；
  - `learning_curves.csv`、`evidence/{preflight,smoke,blind_lock_all,clear_summary,public_baselines_config}.json`、`evidence/{fit_summary,calibration_grid,gates}.csv`。
- **研究端须仅凭 Git 仓库即可直接回答的三个问题**：
  1. 在参数量、损失与增强完全一致的前提下，引入前 `K=3` 重叠邻框上下文相对纯本框可见性路由（`K=0`）在 3 种子上带来多少精确 HOTA / AssA / 高交叠 IDSW 净变化？
  2. 四配置消融（`Shared-Base / VisRoute-QMem / VisRoute-Spatial / VisRoute`）在完整 3 种子下的均值、标准差与配置间描述性交互项是多少？
  3. 在同一 `train40 YOLOX-X` 检测流上，`B2_PAFPN_RT` 相对原生 `ByteTrack` 与原生 `OC-SORT` 的精确同底座净增益是多少？
- **最后一个允许自动执行的步骤与停止点**：完成 Stage R 报告包与 `EXPERIMENT_AUDIT.md` / `CLAIMS_FROM_RESULTS.md` 写入、更新 [报告索引](../../reports/README.md)、[进度](../progress_log.md) 与 [LATEST](LATEST.md) 后**立即停止**。严禁自动启动第二轮训练、严禁扩展至 SportsMOT/MOT17/test35、严禁自动 `git commit` 或 `git push`。
- **服务器回信格式（严格遵循 A2A 规范第 5 节）**：`任务与版本 → 完成组与分母 → 主结果或工程验收 → 失败、偏离与限制 → 权威报告路径 → 停止点及请研究端裁决事项`。
