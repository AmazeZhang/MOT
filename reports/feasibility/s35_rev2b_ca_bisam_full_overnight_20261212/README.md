# S35-rev2b 实验报告：`CA-BiSAM v2b` 终局闭环结果（`STOPPED_AT_STAGE_B_GATE`）

> 状态：**`STOPPED_AT_STAGE_B_GATE`** · 决策：`NEGATIVE_STAGE_B_DEV8_GATE_NOT_MET_CLOSE_SAM21_YOLOX_ROUTE`
> 冻结协议：[s35_rev2b_ca_bisam_full_overnight_20261212.yaml](../../../manifests/protocols/s35_rev2b_ca_bisam_full_overnight_20261212.yaml) · 任务书：[S35_REV2B_CA_BISAM_FULL_OVERNIGHT_TASK.md](../../../docs/a2a/S35_REV2B_CA_BISAM_FULL_OVERNIGHT_TASK.md)

## 一页结论与资源汇总

- **总墙钟 / 总卡时 / 额外磁盘**：**`2.599h`**（上限 `9.0h`） / **`9.188 GPUh`**（上限 `45.0 GPUh`） / **`0.121 GiB`**（上限 `25.0 GiB`）。
- **Stage A0 预检 + 闭合双射单测**：`PASS`（`t_pos` 297 步 `pred_masks`/`obj_ptr` diff=`0.0`；闭合双射 3 组单测全过）。
- **Stage A1 对齐冒烟 (`dt0020`, GPU 1)**：PASS — `modal max(S0,S1)=53.459`, `S1_M3_ONLINE=61.195`, `M2 actions=4`, `M2 deleted=0`。

### Stage A1 (`dancetrack0020`) 实测结果
| Arm | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FPS | VRAM (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S0_SAM2_NATIVE_BASE` | 52.025 | 61.645 | 44.403 | 58.648 | 66.962 | 194 | 2.75 | 4.107 |
| `S1_CA_MEM_ONLINE` | 53.459 | 61.062 | 47.318 | 62.012 | 65.049 | 357 | 2.59 | 4.401 |
| `S1_M3_ONLINE` | 61.195 | 71.662 | 52.636 | 65.750 | 79.900 | 595 | 2.49 | 4.401 |
| `S2_CA_BI_ISLAND` | 53.793 | 60.996 | 47.955 | 62.532 | 64.866 | 368 | 1.61 | 8.275 |

### Stage B (`motion_dev8`, 8 段 / 7,565 帧) — `best=S1_M3_ONLINE (60.206)`, 判定：**FAIL (STOP)**
- 零重叠 `cal6` 标定锁定：`s0=S0_td050_tn030`, `s1=S1_nu055_r055`, `s2=S2_ds005_st045`。
| Arm | HOTA | DetA | AssA | IDF1 | MOTA | IDSW (HighOvl / AfterGap) | Mean FPS | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `S0_SAM2_NATIVE_BASE` | 56.443 | 71.289 | 45.098 | 59.029 | 78.949 | 618 (403 / 487) | 7.54 | 4.061 |
| `S1_CA_MEM_ONLINE` | 54.743 | 69.936 | 43.138 | 58.088 | 75.727 | 1822 (1162 / 867) | 7.40 | 4.438 |
| `S1_M3_ONLINE` | 60.206 | 78.982 | 46.048 | 60.515 | 85.775 | 2515 (1685 / 742) | 7.20 | 4.437 |
| `S2_CA_BI_ISLAND` | 53.794 | 69.726 | 41.795 | 56.436 | 75.564 | 1828 (1191 / 878) | 5.55 | 8.284 |
| `S3_RULE_CTRL` | 54.746 | 71.702 | 42.039 | 57.293 | 79.248 | 2089 (1409 / 884) | 5.53 | 8.284 |
| `S3_CA_BI_AMODAL` | 59.094 | 78.625 | 44.568 | 58.926 | 85.530 | 2502 (1725 / 757) | 5.45 | 8.293 |

### 科学归因与 `Round 2/2` 收口结论（100% 止损于盲测 `val25`/`test35` 前）
1. **持久 `SAM 2.1` 遮挡传播大幅拉升 `S0`**：相对 S35 v1 `S0 (49.841)`，本次 `S0` 完成 **`378`** 次持久重锁，推高至 **`56.443` HOTA (`+6.602`) / `45.098` AssA (`+9.232`) / `59.029` IDF1 (`+9.356`)**。
2. **`M1` 竞争记忆与 `cal6` 宽松 Re-ID 阈值在 `dev8` 引入过高分裂**：`cal6` 选中 `theta_nu=0.55, tau_reid=0.55` 后，`S1` 在 `dev8` 触发 **`596`** 次 DINOv2 Re-ID 与 **`1358`** 次 CoI 抑制，导致 `IDSW` 自 `618` 升至 **`1822`**（`dancetrack0033: 69.439 -> 52.863`、`dt0044: 194 -> 737 IDSW`），`S1` 净低于 `S0` `-1.700 HOTA`。
3. **`M2` 闭合双射零删轨（`m2_deleted_surviving_tracks=0`）仍受同类服饰限制**：在 `860` 个评估岛上执行 **`11` swap + `30` stitch = `41`** 次干预且零误删，改善极拥挤 `dancetrack0044`（`S1 31.120 -> S2 32.271`, `S1_M3 36.183 -> S3 37.562`），但受 `cal6` 宽松 `delta_swap=0.05` 影响在同类服饰长段（`dt0033: -5.358`）产生反伤，`S2` (`53.794`) 低于 `S1` `-0.948`，`S3` (`59.094`) 低于 `S1_M3_ONLINE` `-1.112`。
4. **`M3` 非模态框突破但 `AssA` 上限封死 `66.0` 门**：`12,292` 参数 `AmodalRefinerMLP`（仅在互斥 `motion_train32` 拟合，`occ_giou_loss 0.2254 -> 0.1460`）将 `S1` 推高 **`+5.463 HOTA / +9.046 DetA / +10.048 MOTA`** 至 **`S1_M3_ONLINE = 60.206`**（超过 Phase 1 `T2_TH040 = 57.572` `+2.634`），但仍低于 `66.0` 硬门槛 (`AssA = 46.048`)。依协议 `on_fail: STOP_BEFORE_VAL25_AND_CLOSE_SAM21_YOLOX_ROUTE` 停止，`val25` 与 `test35` 保持 **100% 未运行**。
