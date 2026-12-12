# S33 · 统一免训练 `VG-FSCA` 快慢协同双范式验证与 CVPR 2026 `FDTA`（研究报告）

状态：**`COMPLETED_NEGATIVE_PRIMARY_GATES_NOT_MET / NO_PROMOTION`**（Part A `B2_PAFPN_RT + SAM 2.1 Large` 与 Part B1 `FDTA + VG-HYGIENE / VG-FSCA` 全部 `val25` 受控条件与 GPU 1 `batch=1` 测速均已完成官方 CPU TrackEval 评分，两条路线均未通过预设晋级门；条件 Pareto 扫描、`B3_CTRL_FDTA_MARGIN_SAM2L` 与盲测 `test35` ZIP 打包均按协议 **`NOT_TRIGGERED`**，未上传 CodaBench，未执行 `git commit/push`）。

## 1. 总结表 · DanceTrack `val25` 官方 TrackEval `COMBINED_SEQ`（25 段 / `25,508` 帧）

### Part A · 轻量跟踪器快慢 Pareto（复用冻结 S27 `B2_PAFPN_RT seed73` + S26 `YOLOX-X`）

| 条件 | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | val25 SAM2 帧占比 (Train 校准) | Override 次 | GPU 1 FPS / 显存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A0_B2_PAFPN_RT_FAST` | 60.246217 | 45.359015 | 80.322409 | 60.893389 | 89.699220 | 2109 | 0.000% (0.000%) | 0 | 19.124 FPS / 0.755 GiB |
| `A1_SMP_MARGIN_ONLY_CTRL` | 60.120159 | 45.173410 | 80.310702 | 60.569114 | 89.665464 | 2133 | 24.224% (12.066%) | 76 | 12.734 FPS / 4.417 GiB |
| `A2_B2_VG_FSCA_SAM2L` | 60.145807 | 45.238280 | 80.267465 | 60.577639 | 89.673903 | 2151 | 22.754% (11.600%) | 61 | 13.060 FPS / 4.463 GiB |

- **Stage A1 冒烟门 (`dancetrack0004`)**：`PASS`（`A2 = 61.669719` vs `A0 = 61.379665`, `+0.290054 HOTA`, 合并峰值显存 `4.463 GiB <= 18.0 GiB`, 6 卡推算 `0.0549h <= 1.5h`）。
- **Part A 晋级判定 (`part_a_decision.json`)**：`pass_gate = false`（`A2` 虽在更低触发占比 `22.754%` vs `24.224%` 与略高 HOTA `+0.025648` 上优于黑盒 `A1`，但相对未修改快基线 `A0` 净差 **`-0.100410 HOTA`**，且未在 `val25` 守住 `<= 15%` 触发预算上限）。条件 `5%/10%` Pareto 扫描与 `test35` 未触发。

### Part B1 · CVPR 2026 `Spongebobbbbbbbb/FDTA`（官方 `DanceTrack.pth` · 纯 RGB 无深度图推理）

1. **强制零泄漏切分审计 (`part_b1_split_decision.json`)**：
   - 官方 HF `DanceTrack.pth`（`789,476,548 B`, SHA-256 `8fed9a07ab281e1cc733aa3d89a5f22c06ad3985ae5be35ba184ca1ca8bc56c9`, `start_epoch: 11, global_step: 111749`）在 DanceTrack `val25` 上取得 **`64.638019 HOTA / 55.763865 AssA / 75.275916 DetA`**，严格落入干净 `train-only` 区间 `[63.0, 74.5]`，判定为 **`CASE_1_CLEAN_DANCETRACK_VAL25` / `CLEAN_TRAIN_ONLY`**。
2. **`FDTA_ORIG` 诊断计数（25,508 帧）**：`object_max_runnerup_competing_drops = 3688`、`object_max_runnerup_forced_newborn = 1433`、`late_newborn_births = 1475`、`post_gap_miss_tolerance_deletions = 1377`、`high_overlap_low_margin_frames = 12201`。

| 条件 | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | val25 SAM2 帧占比 (Train 校准) | Override 次 | GPU 1 FPS / 显存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_FDTA_ORIG` | 64.638019 | 55.763865 | 75.275916 | 69.837780 | 84.984544 | 2694 | 0.000% (0.000%) | 0 | 10.433 FPS / 0.717 GiB |
| `B1_FDTA_HUNGARIAN_CTRL` | **64.918709** | **56.315762** | 75.186366 | 69.837135 | 84.906373 | **2531** | 0.000% (0.000%) | 0 | 10.510 FPS / 0.717 GiB |
| `B2_FDTA_VG_HYGIENE` | 63.094282 | 53.068674 | 75.418061 | 66.247466 | 84.720717 | 3244 | 0.000% (0.000%) | 0 | 10.406 FPS / 0.717 GiB |
| `B3_FDTA_VG_FSCA_SAM2L` | 63.012350 | 52.933443 | 75.431061 | 66.151206 | 84.723826 | 3217 | 48.518% (11.500%) | 288 | 6.818 FPS / 4.430 GiB |

- **Part B1 晋级判定 (`part_b1_decision.json`)**：`pass_gate = false`（`winner = null`, `b3_ctrl_executed = false`, `promote_test35 = false`）。

## 2. 负结果机制归因（不作事后 `val25` 调参）

1. **简单指派对照 `B1_FDTA_HUNGARIAN_CTRL` 本身有效，但无需复杂外挂**：仅将官方 `object-max` 切换为上游自带 `hungarian`（0 额外参数），`B1` 即在 `val25` 上取得 **`+0.280690 HOTA / +0.551897 AssA / -163 IDSW`** 净改进。
2. **训练自由硬遮蔽（`B2_FDTA_VG_HYGIENE`）与端到端时空解码器存在机制冲突**：`B2` 触发了 `31,526` 次拥挤帧特征写入屏蔽与 `249` 次休眠表观余弦重连；但由于 `FDTA` 的 `History_motion_embedding` / `IDDecoder` 在训练期从未以高 IoU 硬掩码归零历史行（且原始 DETR embedding 未经重识别度量损失对齐），硬遮蔽削弱了近邻上下文、误重连抬高了切换（`IDSW 2694 → 3244`, `HOTA -1.543737`）。
3. **`train` 分布边距阈值向未见 `val25` 存在显著分布漂移**：Part A（`11.60% → 22.75%`）与 Part B1（`11.50% → 48.52%`）均严格只用 `train` 标定边距阈值；由于模型对已训练过的 `train` 序列边界更锐利，固定边距阈值在未见 `val25` 拥挤舞蹈中触发率放大 `2–4×`，超出 `<= 15%` 实时预算门。
4. **轻量快慢外挂的收益上限**：在强基线（`B2_PAFPN_RT 60.25` 与 `FDTA 64.92`）上仅靠局部 `<= 20` 帧几何重叠-盒子 IoU 仲裁，受 `0.15/0.20` 保守置换边际约束及 `YOLOX/DETR` 检出框精度本身限制，实际纠偏次数稀疏（Part A `61` 次、Part B1 `288` 次）且未能抵消碰撞窗误换风险。

## 3. 安全、完整核验与限制

- **硬件与环境安全**：`61/61` 次受保护启动全部运行于固定允许 UUID `{1,2,3,4,6,7}`，`0` 次触碰保留/隔离物理 GPU `0` 与 `5`；原 `mot-det` 主环境（`310` 包）前后哈希/清单全等；`FDTA` 隔离环境（`/media/imc/data/mot-data/envs/fdta`）与 `MultiScaleDeformableAttention sm_89` 扩展及模型权重共占用额外存储 **`7.257 GiB`**（`<= 30.0 GiB`）。
- **计算耗用与失败尝试披露**：流水线总墙钟 **`6.8153h`**（含前期失败重跑等待与串行校准），`61` 次 GPU 守卫累积 **`8.4806 GPUh`**（均远低于 `10.0h / 45.0 GPUh`）。完整保留 `s33_a1_part_a_cal`（`TypeError`）、`r1`（`s24_track.HIGH` 形状错误）、`r2`（`24.2%` 超预算校准已归档为 `calibration_overbudget_r2.json`）及 `r3`（`5%` 网格未达下界）。
- **确定性核验 (`report_verification.json`)**：`1,872/1,872` 单元格与原始 `pedestrian_detailed.csv` 一致（最大数值误差 `2.97e-06`），`175` 份独立条件-序列回执（含 `a1_fdta_audit` 合计 `200` 份主 `val25` 回执）均核验 `gt_read: false`（`val25` 全 `8` 组运行均在 `dancetrack0004` 通过 `200` 帧物理截断前缀一致检查）；`independent_reproduction = false`。
- **数据盘原始产物**：`/media/imc/data/mot-data/runs/s33_vg_fsca_fast_slow_and_fdta_sota_20261211`。

## 4. 工件索引

- [总表 `aggregate_metrics.csv`](aggregate_metrics.csv) · [逐视频 `per_sequence_metrics.csv`](per_sequence_metrics.csv) · [Part A 表 `part_a_pareto.csv`](part_a_pareto.csv) · [冲突案例 `conflict_case_samples.json`](conflict_case_samples.json)
- [Part A 校准 `part_a_calibration.json`](part_a_calibration.json) · [Part A 裁决 `part_a_decision.json`](part_a_decision.json) · [Stage A1 冒烟 `stage_a1_smoke.json`](stage_a1_smoke.json)
- [Part B1 零泄漏裁决 `part_b1_split_decision.json`](part_b1_split_decision.json) · [Part B1 校准 `part_b1_calibration.json`](part_b1_calibration.json) · [Part B1 裁决 `part_b1_decision.json`](part_b1_decision.json)
- [核验 `report_verification.json`](report_verification.json) · [守卫检查 `checks.json`](checks.json) · [工件哈希 `artifacts.json`](artifacts.json) · [协议快照 `protocol_snapshot.yaml`](protocol_snapshot.yaml)
- 独立只读审阅：[实验审计 `EXPERIMENT_AUDIT.md`](EXPERIMENT_AUDIT.md) · [主张边界 `CLAIMS_FROM_RESULTS.md`](CLAIMS_FROM_RESULTS.md)
