# S41-A 工程补交报告：只读提取并核验 S40 既有 `clear_overlap` 与锁定预测资产 (`s41a_s40_existing_evidence_20261215`)

规范：[experiment_reporting.md](../../../docs/experiment_reporting.md) · 协议：[s41_hota_prefix_audit_v1_20261215.yaml](../../../manifests/protocols/s41_hota_prefix_audit_v1_20261215.yaml) · 任务书：[S41_HOTA_PREFIX_AUDIT_TASK.md](../../../docs/a2a/S41_HOTA_PREFIX_AUDIT_TASK.md) · 研究笔记：[s41_icml_evaluation_novelty_20261215.md](../../../docs/research/s41_icml_evaluation_novelty_20261215.md)

## 一页结论

- **Experiment / Eval ID**：`s41a_s40_existing_evidence_20261215` / 无新增权威跟踪评测（仅索引 S40 `s40_dev8_official_7arms`）· 完成时间 `2026-12-15T15:25:52.957413+08:00`（`+08:00`）。
- **工程验收目标**：只读锁定 `S40` 四份服务器源 JSON 与 `artifacts.json`、提取既有 `clear_overlap` 分组统计（`idsw` / `after_gap` / `high_overlap_iou030` / `consecutive`）、核验 `7` 组汇总与 `56` 行逐段指标及 `56` 份预测文件的 SHA-256、行数、帧范围、唯一 `(frame, id)` 键与 `(frame, id, score)` 顺序；**绝不读 GT、绝不重评/重训/探测 GPU、绝不自动启动 S41-B**。
- **执行与覆盖**：`STATUS = COMPLETED` | 四份 S40 JSON（`4/4`）、S40 汇总与逐段 CSV（`7/7` 与 `56/56`，最大偏差 `0.000e+00`）、`clear_overlap`（`7 × 8 = 56` 格）与 `56/56` 预测文件（每臂 `78,549` 行、`0` 重复键、`7` 臂逐序列键序完全一致）全部核验通过；先导单测 `tests/test_s41_evidence.py` `4/4 passed`。
- **核心实测摘要**：`A0` (`idsw=630, after_gap=504, consecutive=126, high_overlap_iou030=430`)、`M3` (`idsw=814, after_gap=505, consecutive=309, high_overlap_iou030=585`)、`MIX` (`idsw=925, after_gap=484, consecutive=441, high_overlap_iou030=667`)；S40 磁盘仅存按 `(arm, seq)` 分组的整型计数，**无**落盘逐事件 CLEAR 明细表或 `after_gap × high_overlap_iou030` 交叉表。
- **S41-A 门控结论与停止点**：**`A_PASS_STOP_FOR_REVIEW`** —— 按协议在此**无条件停止**；原 S40 `M3` 路线仍保持 `STOP_MECHANISM_ROUTE_NO_RETUNING`，**S41-B 尚未获批执行**。

| 工程验收条件（S41-A v1） | 实测 | 判定 | 证据链接 |
| --- | --- | --- | --- |
| A0：S40 清单/切分/4 源 JSON 字节与 SHA-256 锁 | `artifacts=25a80087...`, `score=4a3284a2...`, `fit=71a3abb1...`, `4/4` JSON 匹配 | `PASS` | [`evidence/prediction_checks.json`](evidence/prediction_checks.json) |
| A0：56 份预测 `.txt` SHA-256 vs `locked_prediction_sha256` | `56/56 OK`, `all_predictions_verified=True` | `PASS` | [`evidence/s40_existing.json`](evidence/s40_existing.json) |
| A1：S40 7 行汇总 & 56 行逐段复核 | `7/7` & `56/56`, `max_abs_diff=0.000e+00` | `PASS` | [`evidence/prediction_checks.json`](evidence/prediction_checks.json) |
| A1：56 份预测帧范围 `1..T`、行数、`0` 重复 `(frame,id)` 与键/分数序 | 每臂 `78,549` 行，`8/8` 序列 7 臂 `(frame,id,score)` 顺序一致 | `PASS` | [`evidence/prediction_checks.json`](evidence/prediction_checks.json) |
| A1：`clear_overlap` 计数一致性 (`idsw` & `S38 after_gap`) | `A0=630/504`, `M3=814/505`, `MIX=925/484`, `consecutive=idsw-after_gap` | `PASS` | [`evidence/s40_existing.json`](evidence/s40_existing.json) |
| 合规：纯 CPU、无 GT 读取、无 GPU 探测、预算与不扩跑 B | `CUDA_VISIBLE_DEVICES=''`, `gpu_probed=False`, `1.398s <= 1800s`, `1.0497 GiB <= 2.0` | `PASS` | [`checks.json`](checks.json) |

## A0 锁定摘要：源 JSON 与协议哈希（S40 归档参考 `a5f44bc`）

| 文件 | 位置 | 字节数 | SHA-256 | 与 S40 / S41 协议一致 |
| --- | --- | ---: | --- | --- |
| `reports/diagnostics/s40_m3_output_controls_v1_20261215/artifacts.json` | Git | 4711 | `25a800871aabd986ea256005d4ccf11c2c85924bc9b301f93fb6cdf9e848ac89` | `True` |
| `manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml` | Git | 2786 | `dd0b7fefd353532e04fb36206c7a1cf624cc661054b198653173f23e320926ff` | `True` |
| `score_summary.json` | Server (`/media/imc/data/mot-data/runs/s40_m3_output_controls_v1_20261215`) | 58747 | `4a3284a280dfab1064c190e493b5eee8bb323fd8e5cb2454e814a73182432b66` | `art=True, proto=True` |
| `fit_summary.json` | Server (`/media/imc/data/mot-data/runs/s40_m3_output_controls_v1_20261215`) | 10928 | `71a3abb16f711c4c1409f35ee25ee148a0aa1b056ba541cfac7eefcb8950fe0a` | `art=True, proto=True` |
| `lock_summary.json` | Server (`/media/imc/data/mot-data/runs/s40_m3_output_controls_v1_20261215`) | 6615 | `03c622ef8f0e59810df1bbb03e892d80862a2c1d4ac963229e13eb538a0ede52` | `art=True, proto=True` |
| `reconciliation_id_maps.json` | Server (`/media/imc/data/mot-data/runs/s40_m3_output_controls_v1_20261215`) | 16441 | `5f784d711f6d4ca696be21ace37b0f5e406c1d1641afcdad2b10c63ed280ad4a` | `art=True, proto=True` |

## A1 既有 `clear_overlap` 分组汇总（`motion_dev8`, `8` 段合计 / `81,099` 历史 GT 目标帧）

> **交叉表与事件明细说明**：核查 `score_summary.json` 顶层键（`anchor_parity`, `at`, `clear_overlap`, `elapsed_seconds`, `gate`, `gt_sigs`, `passed`, `reconciliation_M3_vs_A0`, `reconciliation_M3_vs_C`, `scores`, `stage`, `status`, `strongest_simple_control`）与 `/media/imc/data/mot-data/runs/s40_m3_output_controls_v1_20261215/` 目录结构，S40 在内存执行 `clear_event_trace` 后仅序列化分组整型计数（`clear_overlap[arm][seq]`），**磁盘上不存在逐事件 CLEAR 明细表或 `after_gap × high_overlap_iou030` 交叉表**（注：`high_overlap_iou030` 与 `after_gap` 可发生在同一次切换上，不可直接相加）。

| Arm | `idsw` | `after_gap` | `consecutive` (`idsw - after_gap`) | `high_overlap_iou030` (可与 `after_gap` 重叠) | `after_gap / idsw` | `high_overlap / idsw` | 预测总行数 | 哈希 & 键序 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `A0` | 630 | 504 | 126 | 430 | 0.800000 | 0.682540 | 78549 | `OK (8/8)` |
| `A1` | 681 | 505 | 176 | 464 | 0.741557 | 0.681351 | 78549 | `OK (8/8)` |
| `SCALE` | 637 | 510 | 127 | 442 | 0.800628 | 0.693878 | 78549 | `OK (8/8)` |
| `MIX` | 925 | 484 | 441 | 667 | 0.523243 | 0.721081 | 78549 | `OK (8/8)` |
| `LIN22` | 943 | 552 | 391 | 715 | 0.585366 | 0.758218 | 78549 | `OK (8/8)` |
| `NO_CONTEXT` | 816 | 502 | 314 | 587 | 0.615196 | 0.719363 | 78549 | `OK (8/8)` |
| `M3` | 814 | 505 | 309 | 585 | 0.620393 | 0.718673 | 78549 | `OK (8/8)` |

### 逐序列 `clear_overlap` 明细（`A0` / `M3` / `MIX` 重点对照；完整 7 臂见 [`evidence/s40_existing.json`](evidence/s40_existing.json)）

| 序列 | 帧数 | 行数/臂 | `A0` (`idsw / gap / cons / ov030`) | `M3` (`idsw / gap / cons / ov030`) | `MIX` (`idsw / gap / cons / ov030`) | 7 臂键序哈希前 12 位 |
| --- | ---: | ---: | --- | --- | --- | --- |
| `dancetrack0012` | 1203 | 12390 | `104 / 81 / 23 / 74` | `134 / 78 / 56 / 103` | `144 / 76 / 68 / 111` | `35dd050be93e` (`7/7=True`) |
| `dancetrack0020` | 583 | 18423 | `190 / 162 / 28 / 149` | `285 / 180 / 105 / 232` | `333 / 173 / 160 / 271` | `6577105467f5` (`7/7=True`) |
| `dancetrack0024` | 763 | 4525 | `3 / 2 / 1 / 2` | `3 / 1 / 2 / 2` | `3 / 1 / 2 / 2` | `5694f785ccf1` (`7/7=True`) |
| `dancetrack0033` | 803 | 6069 | `30 / 21 / 9 / 24` | `46 / 23 / 23 / 37` | `53 / 22 / 31 / 44` | `485e714fa535` (`7/7=True`) |
| `dancetrack0037` | 1203 | 8250 | `24 / 16 / 8 / 20` | `31 / 13 / 18 / 24` | `37 / 12 / 25 / 28` | `b135d985adca` (`7/7=True`) |
| `dancetrack0044` | 1203 | 13749 | `208 / 167 / 41 / 101` | `238 / 164 / 74 / 118` | `262 / 157 / 105 / 128` | `232b09a26081` (`7/7=True`) |
| `dancetrack0053` | 1204 | 5961 | `10 / 7 / 3 / 5` | `13 / 9 / 4 / 9` | `11 / 6 / 5 / 7` | `7609fd75054f` (`7/7=True`) |
| `dancetrack0086` | 603 | 9182 | `61 / 48 / 13 / 55` | `64 / 37 / 27 / 60` | `82 / 37 / 45 / 76` | `69d1d28866d5` (`7/7=True`) |

## 解释边界与竞争解释

- **已观察事实**：S40 四份源 JSON、56 份预测文件的 `78,549` 行（含唯一 `(frame, id)` 键、帧范围 `[1, T]` 与跨 7 臂完全一致的 `(frame, id, score)` 顺序）以及分组 CLEAR 边际计数（`A0: 630/504`, `M3: 814/505`, `MIX: 925/484`）均完整存在且哈希与一致性检查零差通过；`M3` 相比 `A0` 在 `consecutive` 连续切换上由 `126` 增至 `309`（`+183`）、`high_overlap_iou030` 由 `430` 增至 `585`（`+155`），`after_gap` 几乎持平（`504 -> 505`）；`MIX` 的 `consecutive` 为 `441`、`after_gap` 降至 `484`。
- **不可外推边界**：（1）由于磁盘无逐事件交叉表，不能从汇总直接拆分“同时满足 `after_gap` 与 `high_overlap_iou030`”的交集事件数或因果归因；（2）`idsw` 变化来自 CLEAR 逐帧 IoU 配对，不直接代表 HOTA 全局配对切换（HOTA 前段稳定性问题属尚未授权的 S41-B）；（3）S40 原先关于 `M3` 的 `STOP_MECHANISM_ROUTE_NO_RETUNING` 结论保持不变，S41-A 不修改或重评任何跟踪成绩。

## 验证、遗漏与交接

- **实际执行检查**：先导单测 `tests/test_s41_evidence.py`（`4 passed`）、`scripts/s41_extract_s40.py`、以及 `scripts/s41a_verify_and_export.py` 全量只读校验；结果见 [`checks.json`](checks.json)、[`run_manifest.json`](run_manifest.json)、[`dirty_source_record.json`](dirty_source_record.json)、[`environment_summary.json`](environment_summary.json)。
- **模板遗漏声明（见 `run_manifest.json` `omissions`）**：S41-A 不生成新评测分数、不训练、不读 GT，因此省略 `aggregate_metrics.csv`、`per_sequence_metrics.csv`、`learning_curves.csv`、`case_template.json` / `cases.jsonl` 与 S41-B 诊断文件。
- **大型产物与 Git 完整性**：服务器大型预测与 JSON 产物原样保留于 `/media/imc/data/mot-data/runs/s40_m3_output_controls_v1_20261215/`，未作修改；Git 包内所有文件均在 [`artifacts.json`](artifacts.json) 登记并校验 SHA-256。
- **唯一精确下一步**：**停机并呈报研究端与用户审阅 S41-A 交付物（`A_PASS_STOP_FOR_REVIEW`）**；未经研究端复核且用户另行显式下发指令前，**绝不启动 S41-B，不提交/推送**。
- **交接文件更新**：见 [`docs/a2a/LATEST.md`](../../../docs/a2a/LATEST.md)、[`reports/README.md`](../../../reports/README.md)、[`docs/progress_log.md`](../../../docs/progress_log.md)。
