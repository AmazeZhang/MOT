# S36-rev2 实验报告：`ST-IDC` 解锁 + 未见 `val25` 六臂收口 + `test35` 打包（`COMPLETED_STAGE_C_AND_D_PASS`）

> 状态：**`COMPLETED_STAGE_C_AND_D_PASS`** · 决策：`PASS_ST_IDC_VAL25_BREAKTHROUGH_AND_TEST35_PACKAGED`
> 冻结协议：[s36_rev2_st_idc_unlock_and_test35_20261213.yaml](../../../manifests/protocols/s36_rev2_st_idc_unlock_and_test35_20261213.yaml) · 任务书：[S36_REV2_ST_IDC_UNLOCK_AND_TEST35_TASK.md](../../../docs/a2a/S36_REV2_ST_IDC_UNLOCK_AND_TEST35_TASK.md)

## 一页结论与资源汇总

- **总墙钟 / 总卡时 / 额外磁盘**：**`1.441h`**（上限 `4.5h`） / **`2.058 GPUh`**（上限 `20.0 GPUh`） / **`0.283 GiB`**（上限 `15.0 GiB`）。
- **S36 v1 只读复核与安全性**：`147` 项复用缓存与轨迹 SHA-256 零篡改；GPU `0/5` 零触碰（仅用 `[1, 2, 3, 4, 6, 7]`）；`mot-det` 310 包零变更。
- **Stage B 内部标定（`motion_train32 -> motion_dev8`）**：锁定阈值 `{'A3_KIN_LINK_CTRL': 0.35, 'A4_ST_IDC_LINK': 0.4, 'A5_ST_IDC_SPLIT_LINK': 0.45, 'a5_split_miou': 0.55, 'a5_split_nu': 0.45, 'a5_min_run': 2}`；全 `train40` 训最终 `ST-IDC`（`478338` 参数，`1400` 窗，`loss 0.3755 -> 0.1169`）。
- **Stage C `val25` 突破门**：`PASS` — 最佳 ST-IDC **`A5_ST_IDC_SPLIT_LINK = 68.548 HOTA`**（`ΔHOTA vs A2 = +1.576`, `ΔAssA vs A2 = +2.885`, 胜 `A3`: `True`）。

### 权威未见 `DanceTrack val25`（25 段 / 25,508 帧）六臂完整总评
| Arm | 延迟 | HOTA | DetA | AssA | IDF1 | MOTA | IDSW (HighOvl / AfterGap) | dt0004 FPS / VRAM | Causal Diff |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `A0_S0_PERSISTENT_SAM2` | 在线 0f | 64.057 | 75.321 | 54.694 | 67.921 | 83.645 | 1025 (640 / 794) | 12.14 / 2.170 | 0 |
| `A1_S0_RULE_CTRL` | 在线 0f | 64.310 | 75.763 | 54.797 | 68.105 | 84.417 | 1102 (705 / 805) | 12.12 / 2.170 | 0 |
| `A2_S0_M3_ONLINE` | 在线 0f | 66.972 | 79.447 | 56.616 | 68.863 | 87.504 | 1413 (937 / 821) | 11.93 / 2.170 | 0 |
| `A3_KIN_LINK_CTRL` | 近在线 <=60f | 68.533 | 79.188 | 59.471 | 71.790 | 87.524 | 1368 (920 / 784) | 11.93 / 2.170 | 0 |
| `A4_ST_IDC_LINK` | 近在线 <=60f | 68.439 | 79.007 | 59.436 | 72.423 | 87.523 | 1358 (912 / 776) | 11.88 / 2.170 | 0 |
| `A5_ST_IDC_SPLIT_LINK` | 近在线 <=60f | 68.548 | 79.182 | 59.501 | 72.153 | 87.519 | 1380 (926 / 788) | 11.84 / 2.170 | 0 |

### Stage B 内部 `motion_dev8` 标定汇总（零碰 `val25`）
| Internal Arm (`dev8`) | HOTA | DetA | AssA | IDF1 | MOTA | IDSW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A2_S0_M3_ONLINE` | 61.927 | 79.839 | 48.253 | 61.141 | 87.953 | 814 |
| `A3_KIN_LINK_CTRL` | 62.349 | 79.618 | 49.039 | 62.709 | 87.969 | 789 |
| `A4_ST_IDC_LINK` | 62.329 | 79.533 | 49.059 | 62.943 | 87.979 | 783 |
| `A5_ST_IDC_SPLIT_LINK` | 62.371 | 79.593 | 49.090 | 62.993 | 87.965 | 790 |

### Stage D 盲测 `DanceTrack test35` CodaBench ZIP 打包校验（绝不自动上传）
| Arm | ZIP 路径 | SHA-256 前 16 位 | 行数 | dt0003 Prefix Diff |
| --- | --- | --- | ---: | ---: |
| `A0_S0_PERSISTENT_SAM2` | `/media/imc/data/mot-data/submissions/s36_rev2/A0_S0_PERSISTENT_SAM2_test35.zip` | `258f25831a275c7f...` | 277287 | 0 |
| `A2_S0_M3_ONLINE` | `/media/imc/data/mot-data/submissions/s36_rev2/A2_S0_M3_ONLINE_test35.zip` | `9fc8cb215643d35b...` | 277287 | 0 |
| `A5_ST_IDC_SPLIT_LINK` | `/media/imc/data/mot-data/submissions/s36_rev2/A5_ST_IDC_SPLIT_LINK_test35.zip` | `30a323d6a8dc29ca...` | 277246 | 0 |
