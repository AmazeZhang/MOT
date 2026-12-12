# S34 论文收官证据补齐与 S26–S34 核心资产二次备份报告

- **执行状态**：`COMPLETED`（所有 Stage A → E 已在预算内完成，GPU `0/5` 零触碰，`mot-det` `310` 包主环境零变更，未自动 `commit/push` 或上传 CodaBench）
- **资源消耗**：墙钟 **`1.542h`**（硬顶 `3.0h`） / GPU 卡时 **`4.827 GPUh`**（硬顶 `12.0 GPUh`） / 新增磁盘 **`3.560 GiB`**（含二次备份双压缩包，硬顶 `10.0 GiB`）
- **独立验证边界**：所有原始 TrackEval CSV、200 帧物理截断前缀、6 张 300-DPI 插图与 `tar -tzf / sha256sum -c` 备份自检均已完成；`independent_reproduction: NOT_RUN`。

---

## 1. Part 1A · `PAFPN_RT` (`train40`, `val25`, `seed 73`) 同底座 `2×2` 正交消融与 $K \in \{1, 3, 5\}$ 敏感性

| 条件 | 空间掩码 | 质量记忆 | 邻居数 $K$ | 参数量 | HOTA ↑ | AssA ↑ | DetA ↑ | IDF1 ↑ | IDSW ↓ | 高交叠 IDSW ↓ | ΔHOTA vs B1 |
|---|:-:|:-:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B1_PAFPN_RT (Baseline, K=0)` | ✗ | ✗ | 0 | 356,353 | 57.091 | 40.754 | 80.258 | 56.584 | 2309 | 1499 | `+0.000000` |
| `PAFPN_QMEM_ONLY_K0` | ✗ | ✓ | 0 | 356,482 | 57.483 | 41.406 | 80.116 | 57.288 | 2186 | 1458 | `+0.392812` |
| `PAFPN_MASK_ONLY_K3` | ✓ | ✗ | 3 | 356,482 | 59.128 | 43.970 | 79.816 | 59.764 | 2165 | 1426 | `+2.037191` |
| `PAFPN_B2_K1` | ✓ | ✓ | 1 | 356,482 | 58.182 | 42.293 | 80.337 | 56.889 | 2375 | 1499 | `+1.091433` |
| `B2_PAFPN_RT (Full, K=3)` | ✓ | ✓ | 3 | 356,482 | 60.246 | 45.359 | 80.322 | 60.893 | 2109 | 1383 | `+3.155684` |
| `PAFPN_B2_K5` | ✓ | ✓ | 5 | 356,482 | 58.899 | 43.328 | 80.368 | 58.813 | 2157 | 1444 | `+1.808250` |

## 2. Part 1B · 零重训统一 `seed 13` `STRICT_HIGH_EMIT` 标定口径（对比 S27 历史代理）

| 组别 | 条件 | 标定口径 | HOTA ↑ | AssA ↑ | DetA ↑ | IDF1 ↑ | IDSW ↓ | 高交叠 IDSW ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `seed13_legacy` | `B1_PAFPN_RT` | `S26_NON_STRICT_PROXY` | 56.937432 | 40.481400 | 80.382514 | 56.797086 | 2362 | 1570 |
| `seed13_unified` | `B1_PAFPN_RT` | `STRICT_HIGH_EMIT` | 56.937432 | 40.481400 | 80.382514 | 56.797086 | 2362 | 1570 |
| `seed13_legacy` | `B2_PAFPN_RT` | `S26_NON_STRICT_PROXY` | 59.472531 | 44.037017 | 80.619353 | 59.267973 | 2072 | 1384 |
| `seed13_unified` | `B2_PAFPN_RT` | `STRICT_HIGH_EMIT` | 59.472531 | 44.037017 | 80.619353 | 59.267973 | 2072 | 1384 |
| `3seed_legacy` | `B1_PAFPN_RT` | `s13_legacy+s37/73_strict` | 57.063538 +/- 0.115009 | 40.758151 +/- 0.278808 | 80.185588 +/- 0.241465 | 56.880439 +/- 0.345948 | 2319.00 | 1524.00 |
| `3seed_unified` | `B1_PAFPN_RT` | `ALL_STRICT_HIGH_EMIT` | 57.063538 +/- 0.115009 | 40.758151 +/- 0.278808 | 80.185588 +/- 0.241465 | 56.880439 +/- 0.345948 | 2319.00 | 1524.00 |
| `3seed_legacy` | `B2_PAFPN_RT` | `s13_legacy+s37/73_strict` | 59.607327 +/- 0.583293 | 44.344836 +/- 0.900626 | 80.435441 +/- 0.160661 | 59.715888 +/- 1.029425 | 2104.67 | 1393.33 |
| `3seed_unified` | `B2_PAFPN_RT` | `ALL_STRICT_HIGH_EMIT` | 59.607327 +/- 0.583293 | 44.344836 +/- 0.900626 | 80.435441 +/- 0.160661 | 59.715888 +/- 1.029425 | 2104.67 | 1393.33 |

## 3. Part 1C · 精确 `FLOPs / MACs` 与 `MOT17 / SportsMOT` GPU 1 `batch=1` 实测 FPS / VRAM

| 模型 | 评测范围 | 可训练参数 | 关联头 GFLOPs | 端到端 GFLOPs (GMACs) | GPU 1 纯计算 FPS | 含解码 FPS | 峰值显存 (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `YOLOX-X (800x1440)` | `DanceTrack_val25` | 98,995,378 | 0.0 | 790.2706 (395.1353) | 22.51 (S26) | — | 0.716 (S26) |
| `B1_PAFPN_RT (N=10, H=4)` | `DanceTrack_val25` | 356,353 | 0.136071 | 790.4919 (395.2460) | 19.64 (S26) | — | 0.755 (S26) |
| `B2_PAFPN_RT (N=10, H=4, K=3)` | `DanceTrack_val25` | 356,482 | 0.145075 | 790.5009 (395.2505) | 19.40 (S26) / 19.12 (S33) | — | 0.755 (S26) |
| `B2_PAFPN_RT_INDOMAIN (s73)` | `MOT17-11-FRCNN` | 356,482 | 0.145075 | 790.5009 (395.2505) | 17.657 | 15.360 | 0.756 |
| `B2_PAFPN_RT_Y2 (s73)` | `SportsMOT_Basketball_c011` | 356,482 | 0.145075 | 790.5009 (395.2505) | 4.533 | 4.379 | 1.656 |
| `B2_VIT_T40 (86M ViT + 423K)` | `DanceTrack_val25` | 423,042 | 225.6318 | 1015.9024 (507.9512) | 16.62 (S26) | — | 1.064 (S26) |
| `YOLOX_MOTIP_BASE_V2 (T=29)` | `DanceTrack_val25` | 18,628,672 | 2.4724 | 792.8283 (396.4141) | 16.95 (S28) | — | 0.824 (S28) |
| `FDTA (CVPR 2026, T=29)` | `DanceTrack_val25` | 65,478,135 | 4.3447 | 907.9902 (453.9951) | 10.433 / 10.510 (S33) | — | 0.717 (S33) |

## 4. Part 1D · 6 张 300-DPI 论文高清插图（总计 **`6.40 MB`** `<= 8.0 MB`）

| 文件名 | 路径 | 大小 (MB) | SHA-256 (前 12 位) |
|---|---|---:|---|
| `fig_vis_heatmap_comparison.png` | [`fig_vis_heatmap_comparison.png`](../../../docs/thesis_paper_pack/figures/fig_vis_heatmap_comparison.png) | 1.382 | `0d1a64f80fe3` |
| `fig_qualitative_dancetrack_crossover.png` | [`fig_qualitative_dancetrack_crossover.png`](../../../docs/thesis_paper_pack/figures/fig_qualitative_dancetrack_crossover.png) | 1.211 | `9dfa93089d98` |
| `fig_qualitative_mot17_11_crossover.png` | [`fig_qualitative_mot17_11_crossover.png`](../../../docs/thesis_paper_pack/figures/fig_qualitative_mot17_11_crossover.png) | 2.165 | `9688c8afc415` |
| `fig_failure_case_honest.png` | [`fig_failure_case_honest.png`](../../../docs/thesis_paper_pack/figures/fig_failure_case_honest.png) | 1.097 | `fef9e2e11e68` |
| `fig_pareto_efficiency_val25.png` | [`fig_pareto_efficiency_val25.png`](../../../docs/thesis_paper_pack/figures/fig_pareto_efficiency_val25.png) | 0.310 | `979febe5563a` |
| `fig_three_benchmark_gradient.png` | [`fig_three_benchmark_gradient.png`](../../../docs/thesis_paper_pack/figures/fig_three_benchmark_gradient.png) | 0.236 | `68d5f78b0175` |

## 5. Part 2 · 二次备份打包与全量校验（总计 **`3.412 GiB`**）

- **目录**：`/media/imc/data/mot-data/backups/thesis_convergence_20261212`
- **校验**：`tar -tzf` = `PASS`，`sha256sum -c SHA256SUMS.txt` = `PASS`，无 `.partial` 残留，S25 历史备份完好。

| 压缩包 | 文件数 | 原始大小 (GiB) | 压缩大小 (GiB) | SHA-256 |
|---|---:|---:|---:|---|
| `mot_thesis_s26_s33_core_must_keep_20261212.tar.gz` | 1508 | 1.230 | 1.121 | `7a01441238fb3b64a569e403cc37d56212ee3a9a9c214cdb55f86436b827f29e` |
| `mot_thesis_s26_s33_aux_sota_weights_20261212.tar.gz` | 5 | 2.479 | 2.291 | `fbe4fd4ee0eb8b3931c44c2bb92d1856c67abe3980825f430779101096fc9e1a` |

## 6. 确定性核验清单

| 检查项 | 状态 |
|---|---|
| `gpu_0_and_5_excluded` | **`PASS`** |
| `all_authoritative_gpu_launches_completed` | **`PASS`** |
| `base_mot_det_310_packages_unchanged` | **`PASS`** |
| `part1a_part1b_gt_read_false_and_200f_prefix` | **`PASS`** |
| `trackeval_csv_matches_bundle_exact` | **`PASS`** |
| `figures_total_size_under_8mb` | **`PASS`** |
| `backup_tar_tzf_and_sha256sum_pass` | **`PASS`** |
| `historical_s25_backup_untouched` | **`PASS`** |
| `resource_budget_within_hard_caps` | **`PASS`** |
