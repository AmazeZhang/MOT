# 04 · 仓库缺口排查、服务器补充清单与二次备份方案

> 本清单通过逐项审计 `reports/`、`docs/` 与 `scripts/` 现状生成，严格区分 **P0（发小论文/写大论文必补）**、**P1（冲刺 `IEEE TCSVT / WACV` 强烈建议补齐）** 与 **P2（数据安全二次归档备份）**。全部补充项均**零大训练、总 GPU 耗时预计 `< 1.5 小时`**。

---

## 一、论文写作缺口清单（按优先级排序）

### 【P0 · 必补项】（缺了审稿人必扣分 / 表格留空）

1. **P0-1 · 补齐 3 组定性可视化高清图（当前仓库 PNG 数为 `0`）**
   - **缺口原因**：仓库目前全为定量 CSV/JSON，缺少可视化定性证据。
   - **服务器补充内容**：基于已落盘的 DanceTrack `val25` & `MOT17-val-half` 原图帧 + S27 `B1/B2_PAFPN_RT (s73)` 权重 + S30 v2 `SAM2_DISTILL` 权重 + 已保存轨迹 `.txt`，导出：
     1. **`7×7` 空间可见性热力图四联对照图**（原图+邻居框 / `B1` 均匀 / `B2_Y2` / `B2_SAM2_DISTILL`，挑 3 个典型重遮挡帧）；
     2. **拥挤交叉时序保号 4 帧对比图**（`B0` vs `B1` vs `B2`，DanceTrack 2 组 + `MOT17-11` 1 组）；
     3. **诚实失败案例图**（`dancetrack0014` 或 SportsMOT 排球远景小框 1–2 组）。
   - **算力/耗时**：单卡 GPU 1（严禁 GPU 0/5）约 **5–10 分钟**，导出小体积 PNG 至 `docs/thesis_paper_pack/figures/`（总大小 `< 5 MB`）。

2. **P0-2 · 补全 DanceTrack 官方盲测 `test35` 全五项分项指标与 3 种子均值（无需 GPU！）**
   - **缺口原因**：[dancetrack_test35_codabench_20261209.md](../milestones/dancetrack_test35_codabench_20261209.md) 目前仅录入了 `s73` 的 HOTA（`B0 56.60 / B1 60.00 / B2 61.80`），`DetA / AssA / MOTA / IDF1` 仍为 `PENDING_USER_DETAILS`，且已校验打好的 `s13 / s37` ZIP 尚未上传。
   - **补充动作（用户手工操作，0 GPU）**：
     1. 从 CodaBench 历史提交页抄录 `B0_OCSORT_USEBYTE.zip`、`B1_PAFPN_RT_s73.zip`、`B2_PAFPN_RT_s73.zip` 的完整 `HOTA / DetA / AssA / MOTA / IDF1` 五项分数；
     2. 如额度允许，从服务器 `/media/imc/data/mot-data/submissions/s27/` 下载已校验的 `B1_PAFPN_RT_{s13,s37}.zip` 与 `B2_PAFPN_RT_{s13,s37}.zip` 上传 CodaBench，直接升级为**官方盲测 3 种子均值 ± 标准差**！

---

### 【P1 · 强烈建议项】（冲刺 `IEEE TCSVT / WACV / BMVC` 堵死审稿人常见追问）

3. **P1-1 · 在最终 `356K B2_PAFPN_RT` (`train40 YOLOX-X`, `val25`) 上补跑 `2×2` 正交消融 + 邻居数 $K$ 敏感性**
   - **缺口原因**：现有 S23 `2×2` 消融是在早期 `ViT-B/16 + train32 + dev8` 上做的（`44.57 → 47.74`），审稿人很可能追问*“在你们主表 1 用的最终 `PAFPN_RT + train40 + val25` 上，空间掩码与质量记忆各自贡献是多少？邻居数 $K=3$ 敏感吗？”*
   - **服务器补充内容**：复用已缓存的 S26 `train40 PAFPN` 特征（零检测提取），在单种子 `seed 73`（或 3 种子若快速）上仅补训 4 个极快 6-epoch 小头：
     - `PAFPN_MASK_ONLY`（有空间掩码、无质量记忆）
     - `PAFPN_QMEM_ONLY`（无空间掩码、有质量记忆）
     - `PAFPN_B2_K1`（$K=1$ 邻居）与 `PAFPN_B2_K5`（$K=5$ 邻居）
   - **算力/耗时**：6 卡并行约 **20–30 分钟（< 1.5 GPUh）**，直接把主方法消融表的严谨度拉到顶刊水平。

4. **P1-2 · 统一 S27 DanceTrack `seed 13` 的 `STRICT_HIGH_EMIT` 标定口径（彻底消除审计脚注！）**
   - **缺口原因**：S27/S30/S31 每份报告都必须披露“复用 S26 `seed 13` 采用了非严格代理标定，而 `seed 37/73` 采用了 `STRICT_HIGH_EMIT` 标定”。
   - **服务器补充内容**：不重训权重，直接加载 S26/S27 已冻存的 `B1/B2_PAFPN_RT seed 13` checkpoint，用 `STRICT_HIGH_EMIT` 在 `train40[::8]` 尾段重跑标定与 `val25` 评测，与历史值并列核对。
   - **算力/耗时**：约 **5 分钟**。

5. **P1-3 · 补齐全套效率剖析：`FLOPs / MACs` 精确统计 + `MOT17 / SportsMOT` GPU 1 FPS/VRAM**
   - **缺口原因**：目前已有精确参数量（`356,482` vs `356,353`）、DanceTrack 逐模块 `ms/f` 与峰值显存，但缺少 `TCSVT/SPL` 表格标配的 **GFLOPs / MFLOPs** 列，且 `MOT17-val-half` 与 `SportsMOT val45` 未单独记录 GPU 1 `batch=1` FPS。
   - **服务器补充内容**：运行轻量分析脚本输出 `YOLOX-X`、`356K B1/B2_PAFPN_RT`（按每帧 10 个目标算关联头 MFLOPs）、`86M ViT-B/16`、`18.6M MOTIP`、`FDTA` 的参数量与 GFLOPs/MFLOPs，并补测 `B2_PAFPN_RT` 在 `MOT17`（如 `MOT17-11`）与 `SportsMOT` 单段上的 GPU 1 FPS/VRAM。
   - **算力/耗时**：约 **3–5 分钟**。

---

## 二、【P2 · 服务器核心资产二次备份压缩方案】（覆盖 S26–S33 全新核心成果）

> **说明**：S25 已完成早期 S21–S24 打包（`mot_core_thesis_bundle_20261208.tar.gz` 719 MB + 辅助包 2.40 GB）。以下清单专门针对 **S26–S33 论文最终采用的核心成果**，建议服务器整理打包至 `/media/imc/data/mot-data/backups/thesis_convergence_20261212/` 并生成 `SHA256SUMS.txt` 与 `MANIFEST.json`，供你下载到本地硬盘/网盘做二次冷备份：

### 分包 1：`mot_thesis_s26_s33_core_must_keep_20261212.tar.gz`（必存核心包 · 预计 ~1.2–1.8 GB）
1. **核心检测器权重（2 个）**：
   - S26 冻结 `train40 YOLOX-X 800×1440` 最终权重（DanceTrack & SportsMOT 底座）
   - S31/S32 零泄漏 `bytetrack_ablation.pth.tar`（SHA-256 `26cb8d28...`，MOT17 底座）
2. **核心 `356K B1/B2_PAFPN_RT` 全部 3 种子最终权重（18 个小文件，总计 < 50 MB！）**：
   - DanceTrack S27/S26：`B1_PAFPN_RT` & `B2_PAFPN_RT`（`seeds 13, 37, 73`）
   - SportsMOT S30 v2：`B1_PAFPN_RT` & `B2_PAFPN_RT_Y2` & `B2_SAM2_DISTILL`（`seeds 13, 37, 73`）
   - MOT17 S32 Part 1：`B1_PAFPN_RT_INDOMAIN` & `B2_PAFPN_RT_INDOMAIN`（`seeds 13, 37, 73`）
3. **官方盲测提交包（7 份已校验 ZIP，约 47 MB）**：
   - `/media/imc/data/mot-data/submissions/s27/` 下全部 7 份 DanceTrack `test35` ZIP（`B0` + `B1/B2 s13/s37/s73`）
4. **完整 Git 仓库快照 + `reports/` 全部权威报告包与原始 TrackEval 详细 CSV（S21–S33）**。

### 分包 2：`mot_thesis_s26_s33_aux_sota_weights_20261212.tar.gz`（可选大权重包 · 预计 ~2.6 GB）
> *（注：均为公开上游可重下权重，若你本地硬盘空间宽裕建议一并冷备，方便离线复现 S30/S32/S33）*
- `/media/imc/data/mot-data/weights/sam2/sam2.1_hiera_large.pt`（898 MB，SHA-256 `2647878d...`）
- `/media/imc/data/mot-data/weights/sam2/sam2.1_hiera_small.pt`（~184 MB）
- `/media/imc/data/mot-data/weights/fdta/DanceTrack.pth`（789 MB，SHA-256 `8fed9a07...`）
- `/media/imc/data/mot-data/weights/fdta/SportsMOT.pth`（789 MB，SHA-256 `fd3769f4...`）

### 明确**不建议**打进冷备包的大体量可再生目录（省下几十 GB 空间）
- 原始数据集解压视频帧（DanceTrack / SportsMOT / MOT17 图像目录，可从官方源恢复）；
- `PAFPN` / `ViT` 临时磁盘特征缓存（`roi.bin` / `tokens.npy`）；
- `conda` / `venv` 虚拟环境目录（仅保留 `pip freeze` 依赖锁文件即可）。

---

## 三、给服务器的直接执行指令模板（等你拍板即可复制发送）

如果你决定让服务器先补齐上述 **P0-1 + P1-1/2/3 + P2 二次备份打包**（全部零风险、预计 `< 1 小时`、严格禁用物理 GPU `0/5`），告诉我一声，我可以按 `docs/experiment_task_contract.md` 规范为你立一个轻量的 **`S34_THESIS_FIGURES_ABLATION_AND_BACKUP`** 任务包推送上去，服务器一键跑完回传！
