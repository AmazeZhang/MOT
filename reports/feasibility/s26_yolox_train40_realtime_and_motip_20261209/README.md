# S26 权威报告：`train40 YOLOX-X` + 实时共享特征 `B2` + `YOLOX-VDA-MOTIP`

- **Run ID**: `s26_yolox_train40_realtime_and_motip_20261209`
- **终态裁决**: `COMPLETED_PROMOTION_GATE_NOT_MET`（结束时间 `2026-12-09T05:44:40.867792+08:00`，墙钟 `5.580h`，GPUh `26.346`）
- **Stage B 检测底座（`val25`）**: 最佳静态 `DetA = 82.595`（阈值 `0.45`，门禁 `PASS`）；GPU 1 纯检测速度 `22.51 FPS`（`44.42 ms/f`）

## `val25` 精度—速度—显存前沿总表（`25` 段 / `25,508` 帧）

| 条件 | HOTA | AssA | IDF1 | DetA | IDSW | 高交叠 IDSW | Det ms | Feat ms | Assoc ms | 总 FPS (GPU1) | 峰值显存 (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0_OCSORT_USEBYTE` | 54.547 | 37.666 | 54.349 | 79.341 | 2068 | 1379 | 44.01 | 0.00 | 1.21 | 22.11 | 0.716 |
| `B1_PAFPN_RT` | 56.937 | 40.481 | 56.797 | 80.383 | 2362 | 1570 | 44.23 | 1.06 | 5.62 | 19.64 | 0.755 |
| `B2_PAFPN_RT` | 59.473 | 44.037 | 59.268 | 80.619 | 2072 | 1384 | 44.01 | 1.06 | 6.48 | 19.40 | 0.755 |
| `YOLOX_MOTIP_BASE` | 13.977 | 2.404 | 5.342 | 82.095 | 201137 | 73286 | 43.98 | 1.03 | 8.84 | 18.57 | 0.822 |
| `YOLOX_VDA_MOTIP_OUR` | 15.253 | 2.869 | 6.437 | 81.858 | 198626 | 72207 | 43.99 | 1.03 | 10.13 | 18.13 | 0.823 |
| `B1_VIT_T40` | 57.656 | 41.896 | 58.619 | 79.640 | 2358 | 1568 | 44.20 | 9.66 | 5.57 | 16.83 | 1.064 |
| `B2_VIT_T40` | 59.371 | 43.818 | 59.017 | 80.766 | 2339 | 1540 | 44.11 | 9.64 | 6.43 | 16.62 | 1.064 |

## Stage D S27 晋级门裁决

- **总体状态**: `PROMOTION_GATE_NOT_MET` · 达标分支: `无`
- `track1_pafpn_rt` (`B1_PAFPN_RT` → `B2_PAFPN_RT`): `passed=False`, `HOTA=59.473` (`+2.535`), `AssA +3.556`, `wins=16/25`, `FPS=19.40`, `checks={'min_hota': False, 'hota_gain': True, 'assa_gain': True, 'fps': True}`
- `track2_yolox_vda_motip` (`YOLOX_MOTIP_BASE` → `YOLOX_VDA_MOTIP_OUR`): `passed=False`, `HOTA=15.253` (`+1.276`), `AssA +0.465`, `wins=19/25`, `FPS=18.13`, `checks={'min_hota': False, 'hota_gain': False, 'assa_gain': False, 'fps': True}`
- `track3_vit_train40` (`B1_VIT_T40` → `B2_VIT_T40`): `passed=False`, `HOTA=59.371` (`+1.714`), `AssA +1.922`, `wins=16/25`, `FPS=16.62`, `checks={'min_hota': False, 'hota_gain': True, 'assa_gain': False, 'fps': True}`
