# S34 服务器任务书：论文写作收官证据补齐（`PAFPN_RT` `2×2` & $K$ 消融、统一 `s13` 标定、`FLOPs/FPS`、定性图）与 S26–S34 核心资产二次备份打包

- **任务 ID / 协议 ID**：`s34_thesis_paper_supplement_and_backup_20261212`
- **当前状态**：**`DESIGN_READY_NOT_RUN`**（研究端已完成论文收敛包 `docs/thesis_paper_pack/` 与缺口审计，待用户批准推送后由服务器一键执行）
- **版本冻结协议**：[s34_thesis_paper_supplement_and_backup_20261212.yaml](../../manifests/protocols/s34_thesis_paper_supplement_and_backup_20261212.yaml)（`version: 1`）
- **配套规范**：[04_missing_gaps_and_server_supplement_list.md](../thesis_paper_pack/04_missing_gaps_and_server_supplement_list.md) · [05_server_backup_specification.md](../thesis_paper_pack/05_server_backup_specification.md) · [AGENTS.md](../../AGENTS.md)
- **核心目标（零检测重训、零主环境修改、预计 `< 1.5 小时`）**：一次性补齐硕士论文与小论文（`IEEE TCSVT / WACV / IEEE SPL`）在仓库排查出的全部 P0/P1 缺口，同时完成 S26–S34 核心权重/盲测包/报告的二次冷备份压缩与校验，为随后跳出思维冲刺下一阶段 SOTA 做好稳固大后方。

---

## 1. Part 1：论文证据补齐（预计 ~35–45 分钟）

### 1A · 最终 `356K PAFPN_RT`（`train40 YOLOX-X`, `val25`）同底座 `2×2` 正交消融 + 邻居数 $K$ 敏感性
- **目的**：把早期 S23 `ViT + train32 + dev8` 的 `2×2` 消融正式升级为与主表 1 完全一致的 **`PAFPN_RT + train40 + val25`** 底座，并补充邻居数 $K \in \{1, 3, 5\}$ 敏感性（彻底堵死审稿人常见追问）。
- **执行规格**：复用已缓存的 S26 `train40 PAFPN` 特征，在主种子 **`seed 73`** 上仅补训 4 个 6-epoch 轻头（与已归档的 S27 `B1_PAFPN_RT s73 = 57.091` 和 `B2_PAFPN_RT s73 = 60.246` 共享初始化与配方，**绝不覆写 S27**）：
  1. `PAFPN_MASK_ONLY_K3`（`spatial_mask=True, quality_memory=False, K=3`）；
  2. `PAFPN_QMEM_ONLY_K0`（`spatial_mask=False, quality_memory=True, K=0`，全框质量记忆对照）；
  3. `PAFPN_B2_K1`（`spatial_mask=True, quality_memory=True, K=1`）；
  4. `PAFPN_B2_K5`（`spatial_mask=True, quality_memory=True, K=5`）。
- 严格在 `train40[::8]` 上按 `STRICT_HIGH_EMIT` 标定（零 `val25` 调参），跑官方 CPU TrackEval，保留 `gt_read: false` 与 `dancetrack0004` `200` 帧物理截断前缀一致回执。

### 1B · 统一 S27 DanceTrack `seed 13` 的 `STRICT_HIGH_EMIT` 标定口径（零重训，约 5 分钟）
- 加载已冻存的 S26/S27 `B1_PAFPN_RT s13` 与 `B2_PAFPN_RT s13` checkpoint，用与 `seed 37/73` 完全一致的 `STRICT_HIGH_EMIT` 规则在 `train40[::8]` 重新标定并在 `val25` 评测；
- 并列导出 `legacy_s26_cal` vs `unified_strict_cal` 对照与统一口径后的 3 种子均值 ± 标准差（绝不改写历史 S27 目录）。

### 1C · 精确 `FLOPs / MACs` 统计 + `MOT17 / SportsMOT` GPU 1 `batch=1` FPS/VRAM（约 5 分钟）
- **零安装包改动**：在现有 `mot-det`（以及隔离 `fdta` 环境）内使用 PyTorch `FlopCounterMode` / 原生 hook 或标准统计输出精确参数量与 **GFLOPs / MFLOPs**：`YOLOX-X (800×1440)`、`B1_PAFPN_RT` 头（`N=10` 目标/帧）、`B2_PAFPN_RT` 头（`N=10, K=3`）、`B2_VIT_T40 (86M ViT-B/16)`、`YOLOX_MOTIP_BASE_V2 (18.6M)`、`FDTA`；
- 物理 GPU 1 `batch=1` 实测 `B2_PAFPN_RT` 在 **`MOT17-11-FRCNN`** 与 **1 段 SportsMOT 篮球验证序列**的推理 FPS 与峰值显存（同时清晰区分含解码与排除解码口径）。

### 1D · 导出 6 张顶刊级 300-DPI 高清插图至 `docs/thesis_paper_pack/figures/`（总大小 `<= 8 MB`，约 10 分钟）
1. `fig_vis_heatmap_comparison.png`：3 个 DanceTrack `val25` 密集重遮挡帧的四联对比（原图+邻居框 | `B1` 均匀 | `B2_PAFPN_RT (Y2)` 预测 `7×7` 热力图 | `S30 v2 SAM2-Distill` `7×7` 热力图）；
2. `fig_qualitative_dancetrack_crossover.png`：DanceTrack `val25` 上 `B2` 明显胜出段的连续 4 帧交叉保号定性对比（`B0_OCSORT` vs `B1_PAFPN_RT` vs `B2_PAFPN_RT`）；
3. `fig_qualitative_mot17_11_crossover.png`：移动相机 `MOT17-11-FRCNN` 连续 4 帧对比（`B0 / B1 / B2`）；
4. `fig_failure_case_honest.png`：1–2 组诚实失败边界案例（`dancetrack0014` 或 SportsMOT 排球远景小框）；
5. `fig_pareto_efficiency_val25.png`：DanceTrack `val25` 跨 7 范式（含 CVPR 2026 `FDTA`）精度–速度–显存 Pareto 图；
6. `fig_three_benchmark_gradient.png`：三基准（DanceTrack / SportsMOT / MOT17）单调增益梯度 + `MOT17` 静态 vs 移动机位双子图。

---

## 2. Part 2：S26–S34 核心资产二次备份打包与校验（CPU-only，约 10–15 分钟）

严格按 [05_server_backup_specification.md](../thesis_paper_pack/05_server_backup_specification.md) 在 `/media/imc/data/mot-data/backups/thesis_convergence_20261212/` 生成并核验两份原子压缩包（**绝不删除或覆写历史 S25 备份及 S21–S33 目录，绝不包含原始图像帧、大特征缓存、conda 二进制或 `local/` 密钥**）：
1. **分包 1（必存核心包）**：`mot_thesis_s26_s33_core_must_keep_20261212.tar.gz`（2 个核心检测器权重 + 全部 3 种子 `356K` 关联器权重及 S34 消融权重 + 7 份 S27 `test35` 校验 ZIP + `docs/thesis_paper_pack/` 含新图 + `reports/` 权威报告 CSV + `src/scripts/configs` 与 3 环境 `pip freeze` 锁）；
2. **分包 2（可选上游大权重冷备包）**：`mot_thesis_s26_s33_aux_sota_weights_20261212.tar.gz`（`sam2.1_hiera_large.pt`、`sam2.1_hiera_small.pt`、`FDTA/DanceTrack.pth`、`FDTA/SportsMOT.pth`）；
3. 输出 `SHA256SUMS.txt`、`backup_manifest.json`，执行 `tar -tzf` 与 `sha256sum -c` 全量自检，并将精简核验结果导出至 `reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/backup_verification.json`。

---

## 3. 安全红线、预算硬顶与停机交付

- **GPU 红线**：**永久禁用物理 GPU `0` 与 `5`**，仅用允许 UUID `{1,2,3,4,6,7}`（`CUDA_DEVICE_ORDER=PCI_BUS_ID`）；基础 `mot-det` `310` 包零变动；
- **预算硬顶**：墙钟 **`<= 3.0h`**、卡时 **`<= 12.0 GPUh`**、新增数据盘 **`<= 10.0 GiB`**（含二次备份压缩包）；单阶段常规修复最多 `2` 次；
- **执行顺序**：`Stage A (预检) → Stage B (Part 1A 消融 + 1B s13 统一) → Stage C (1C FLOPs/FPS + 1D 制图) → Stage D (Part 2 二次备份打包自检) → Stage E (报告导出、独立只读 EXPERIMENT_AUDIT.md & CLAIMS_FROM_RESULTS.md、更新 governance 文档后停止，严禁自动 commit/push 或上传 CodaBench)`。
