# S30 v2 服务器实验任务书：`SAM 2.1` 像素级可见性蒸馏放行执行（零语义提速 + `4.5h` Stage B 门）

- **任务 ID / 协议 ID**：`s30_sam2_pixel_visibility_distillation_v2_20261210`
- **执行状态（2026-12-10）**：**`COMPLETED_STAGE_E` · 审计 `PASS`（暂定） · 闭环主张 `FAIL / NOT_MET`（机理对齐 `PASS`，决定 `NO_PROMOTION / STOP_ROUTE`）** — Stage A0–E 已全量跑通（`7.191h / 33.776 GPUh / 0.641 GiB`，GPU `0/5` 全程未触碰），详见证据 [权威报告](../../reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/README.md) · [实验审计](../../reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/EXPERIMENT_AUDIT.md) · [主张边界](../../reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/CLAIMS_FROM_RESULTS.md)。
- **版本冻结协议**：[s30_sam2_pixel_visibility_distillation_v2_20261210.yaml](../../manifests/protocols/s30_sam2_pixel_visibility_distillation_v2_20261210.yaml)（`version: 2`，状态 `EXECUTED_STAGE_E_NO_PROMOTION`）
- **遵循契约**：[experiment_task_contract.md](../experiment_task_contract.md) · [experiment_reporting.md](../experiment_reporting.md) · [AGENTS.md](../../AGENTS.md)
- **前序承接（不可变保留 S30 v1）**：S30 v1（`9cff216`，[S30 v1 报告](../../reports/feasibility/s30_sam2_pixel_visibility_distillation_20261210/README.md) · [S30 v1 审计 `PASS`](../../reports/feasibility/s30_sam2_pixel_visibility_distillation_20261210/EXPERIMENT_AUDIT.md)）已零事故建成隔离 `SAM 2.1` 环境（`/media/imc/data/mot-data/envs/sam2`，`Python 3.11.15 / torch 2.5.1+cu121 / SAM-2 2b90b9f5 / sam2.1_hiera_small.pt`），并通过 5 段诊断训练视频的 **4/4 全部质量与显存硬门**（无遮挡覆盖 `0.472`、高遮挡 `0.310`、对比度 `-0.162`、峰值显存仅 `1.10–1.16 GiB`、`y2` L1 分歧 `0.516` 且排球最高 `0.537`），仅因 `1.15×` 放大后的 Stage B 预测 `3.0189h > 3.000h`（超 68 秒）自动停机。**本 v2 协议在未产生任何 Stage B/C/D 科研结果前正式批准修订，所有科学输入、切分、对照、损失、种子（`13/37/73`）与晋级门与 v1 完全一致。**

---

## 1. 相对 S30 v1 的三项唯一工程修订（零科学变更）

1. **独立不可变 v2 目录（严禁覆盖 v1）**：
   - 数据盘运行目录：`/media/imc/data/mot-data/runs/s30_sam2_pixel_visibility_distillation_v2_20261210`
   - 报告输出目录：`reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210`
   - `test35` 提交包目录（条件触发）：`/media/imc/data/mot-data/submissions/s30_v2`
   - 保留 S30 v1 运行目录与报告包 100% 不可变。
2. **复用已核验 `SAM 2.1` 隔离环境与权重**：
   - 直接校验并复用 `/media/imc/data/mot-data/envs/sam2`、`/media/imc/data/mot-data/third_party/sam2`（`2b90b9f5`）及 `/media/imc/data/mot-data/weights/sam2/sam2.1_hiera_small.pt`，无需重装重下；原 MOT 主环境（`310` 个包）与 `s01-motip` 评测环境继续严禁修改。
3. **两项数学 100% 等价提速 + 联合提取门放宽至 `4.5h`**：
   - 在 `s30_masks.py`（或 v2 脚本）中授权落实：
     - **① `area_grid` 局部整数裁剪积分**：先将二值掩码裁剪到 `[floor(x1)..ceil(x2), floor(y1)..ceil(y2)]` 再做 `float64` 2D `cumsum`（消除每帧 50+ 次全 1080p 整图积分；在 `target_pooling_acceptance.json` 中强制校验与原整图实现最大绝对误差 `<= 1e-6`）；
     - **② `offload_state_to_cpu=False`**（保留 `offload_video_to_cpu=True`；v1 峰值仅 `1.16 GiB`，关闭状态来回拷贝后显存仍在 `<= 18 GiB` 安全线内）；
   - 将 Stage A1/B 联合提取墙钟门（**6 卡 `SAM 2.1` 掩码提取 + SportsMOT `PAFPN` 特征提取之和，含安全余量**）从硬编码 `3.0h` 修订为从 v2 YAML 读取的 **`4.5h`**；总预算仍严控在 **`<= 10.0h` 墙钟 / `<= 45.0 GPUh` / 新增数据盘 `<= 35.0 GiB`**。

---

## 2. 硬件安全与执行顺序（Stage A0 → E 自动全跑后停机）

- **物理 GPU 安全红线不变**：**永久禁用 GPU 0 与 GPU 5**，仅使用固定 UUID 白名单物理 GPU **`1,2,3,4,6,7`**（`CUDA_DEVICE_ORDER=PCI_BUS_ID`）。
- **自动化流水线**：
  - **Stage A0**：核验 GPU UUID、复用 `sam2` 隔离环境与权重 SHA-256、通过局部裁剪 `area_grid` 数值等价单测及 GPU 1 10 帧冒烟（`offload_state_to_cpu=False`）→ **自动进 A1**；
  - **Stage A1**：用提速版提取 5 段诊断训练序列，核验 4 项掩码质量/显存门 + **联合提取预测（掩码 + SportsMOT 特征）`<= 4.5h`** → **自动进 B**；
  - **Stage B**：6 卡并发提取 SportsMOT `train45/val45` 冻结 S21 `PAFPN` 特征（沿用已验证匿名内存锁）+ 6 卡并发提取 SportsMOT `train45`、DanceTrack `train40` 与 11 段留出 `val` 诊断集的 `SAM 2.1` 互斥像素可见性 → **自动进 C**；
  - **Stage C**：并发训练与评测 SportsMOT `val45`（`seeds 13/37/73`：`B0_OCSORT_USEBYTE`、`B0_KALMAN_MATCHED`、`B1_PAFPN_RT`、`B2_PAFPN_RT_Y2`、`B2_PAFPN_RT_SAM2_DISTILL`，输出总体 + 篮球/足球/排球三运动分层）与 DanceTrack `val25`（`seeds 13/37/73`：`B2_PAFPN_RT_SAM2_DISTILL` vs 复用 S27 `B0/B1/B2_Y2` + 物理 GPU 1 `batch=1` 全 3 种子测速/显存）→ **自动进 D**；
  - **Stage D**：(D1) 11 段留出 `val` 离线像素可见性对齐诊断（`L1 / BCE / Pearson / AUROC` + 6 例 `7×7` 案例）；(D2) 同冻结 S26 `YOLOX-X` 检测上的零 GT 在线教师上界 `TEACHER_YOLOX_SAM2_REF`（完整 `val25`，若 6 卡推算 `> 2.0h` 按规则退守排序前 10 段并标注）+ GPU 1 测速；(D3) 若满足协议条件门（`val25 >= 59.50` 且 `val25 >= 59.607` 或 SportsMOT 跨视角修复过门），打包 3 份 `test35` CodaBench ZIP 至 `/media/imc/data/mot-data/submissions/s30_v2`（绝不自动上传）→ **自动进 E**；
  - **Stage E**：导出完整报告包至 `reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/`，执行确定性核验与独立语义审计（`EXPERIMENT_AUDIT.md` + `CLAIMS_FROM_RESULTS.md`），更新 `reports/README.md`、`docs/progress_log.md`、`docs/a2a/LATEST.md` 后**停止**（禁止自动 `git commit / push` 或上传 CodaBench）。

---

## 3. 预设晋级门（与 v1 完全一致，严禁事后修改）

1. **主张 1（SportsMOT 跨视角排球修复门）**：排球 3 种子均值 `B2_SAM2_DISTILL - B2_Y2 >= +0.80`（`3/3` 种子全胜）且 `B2_SAM2_DISTILL >= B1_PAFPN_RT - 0.15`；SportsMOT 45 段总体 `B2_SAM2_DISTILL` 胜 `B1`（`3/3` 正）且 `>= B2_Y2 + 0.30`。
2. **主张 2（DanceTrack `val25` 确认门）**：`PASS_IMPROVED`（`>= 60.10`，胜 `B1 >= +2.50` `3/3` 正，GPU 1 `>= 18.0 FPS`）或 `PASS_PARITY_WITH_VOLLEYBALL_REPAIR`（主张 1 通过且 `val25 >= 59.50`，可见性对齐全面优于 `B2_Y2`，GPU 1 `>= 18.0 FPS`）。
3. **主张 3（机理对齐）**：11 段离线诊断中 `B2_SAM2_DISTILL` 在排球 `L1` 低于 `B2_Y2` 且总体细胞级 `AUROC` 高于 `B2_Y2`。
