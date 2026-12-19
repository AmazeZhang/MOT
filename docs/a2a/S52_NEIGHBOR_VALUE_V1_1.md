# S52 v1.1 · 工程续跑任务书（复用 `r3` Stage D 训练与推理）

2026-12-19 · **用户批准工程续跑，保留原始 `v1`（`r0..r3`）全部停机现场与报告目录，科学条件、划分、模型、损失、标定网格与判门标准与 [v1 正式任务书](S52_NEIGHBOR_VALUE_TASK.md) 和 [v1 冻结协议](../../manifests/protocols/s52_neighbor_value_v1_20261218.yaml)（`07443da8746a178d79999c9be9d2367132d2b378342b699176b2a4c587610fcd`）完全一致。**

## 1 · 续跑背景与三项工程修复

`v1` 在 `r3` 中已完成 `A0`、`A1` 以及 Stage D 全部 `6/6` 组 6 轮拟合（`33,366` 步）、`12/12` 组标定（324 候选）和 `22/22` 组 `dev8` 盲态推理（`176` 段轨迹与盲态账本 + 200 帧物理截断检验，`dev8`/`val25` GT 均 0 读取），但在 GPU 1 实时测速 `d_prof_BASE_PLAIN` 第 603 帧因实时 `StageBDetector`（PyTorch 2.6.0）与 S26 冻结缓存（PyTorch 2.5）相差 `0.26 px`（`3.0e-4` 相对差）超出过严的 `1e-4` 断言而依规停机（[v1 停机报告](../../reports/feasibility/s52_neighbor_value_v1_20261218/README.md)）。

`v1.1` 合并以下三项工程修正（不改动任何 `v1` 39 项冻结文件，也不改动 `v1` 报告和 `r0..r3` 目录）：
1. **测速实时框浮点差异改作非阻断审计：** `scripts/s52_online.py`（`audit_live_vs_cache`）记录每帧 `shape_match`、最大像素差、相对差及超 `1e-4` 帧数到测速 JSON 的 `live_vs_cache_audit` 字段，不再阻断测速。
2. **统一 `decision.json` 读写路径：** `scripts/s52_score.py` 统一将 D/V 裁决写至 `stage_d/decision.json` 与 `stage_v/decision.json`，与 `s52_run.py`、`s52_worker.py`、`s52_report.py` 完全对齐。
3. **修复 Stage V 重复建目录与报告导出：** `scripts/s52_score.py` 将 `val25` TrackEval 输出隔离至 `stage_v/eval`（避免与 `stage_v` 冲突引发 `FileExistsError`），`scripts/s52_report.py` 同步读取 `stage_v/eval` 并修正 `_paired_summary_rows` 缺失 `FIXED` 行时的 `break` 逻辑。

## 2 · 预算、复用范围与执行顺序

- **独立目录与时间预算：** 运行根 `/media/imc/data/mot-data/runs/s52_neighbor_value_v1_1_20261219/`，权威报告目录 `reports/feasibility/s52_neighbor_value_v1_1_20261219/`。从 `v1.1` 首次启动起重新登记 **720 分钟墙钟（末 45 分钟留给 `R`）、54 GPUh、40 GiB 新增磁盘**，独立尝试编号 `r4..r6`（`compatibility_repairs: 2`）。
- **逐哈希复用 `r3` Stage D 产物：** `A0`、`A1` 须在 `v1.1` 下重新核验通过。随后 `stage_d` 逐项核验 `r3` 的 `A0/A1` 回执、`gt_logs` 零 `dev8`/`val25` GT 读取、6 组拟合权重与步日志哈希、12 组标定哈希及 22 组 `dev8` 预测/账本/截断哈希；核验通过后符号链接复用，**不重训 Stage D**。
- **推进路线：** `A0 → A1 → D 测速 (GPU 1 × 4) → D 盲态封存与 CPU TrackEval 判门 → P →（若 D 双门通过且预算充足则 F）→ V（一次 val25 CPU TrackEval）→ R 停止`。安全策略（禁用物理 GPU 0/5，仅用允许 UUID `1,2,3,4,6,7`）、GT 隔离和 `tmux` 持久守护与 `v1` 完全相同。
