# S37 终局实验报告：`Amodal-ST-SAM` 3 种子 × `D-FINE-X` 跨检测器普适冲顶 × `SportsMOT val45`（`COMPLETED_PARTIAL_OR_MIXED_GATES`）

- **资源消耗**：**`7.797h`**（上限 `9.5h`） / **`21.727 GPUh`**（上限 `45.0`） / **`7.634 GiB`**（上限 `30.0`），物理 GPU 严格限定 `[1, 2, 3, 4, 6, 7]`。

## 支柱 1：`DanceTrack val25` 冻结 `YOLOX-X` 三种子确认（`{13, 37, 73}`）
| Arm | HOTA (`mean ± std`) | DetA | AssA | IDF1 | MOTA | IDSW |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `A0_S0_PERSISTENT_SAM2` | 64.057 ± 0.000 | 75.321 | 54.694 | 67.921 | 83.645 | 1025.0 |
| `A1_S0_RULE_CTRL` | 64.310 ± 0.000 | 75.763 | 54.797 | 68.105 | 84.417 | 1102.0 |
| `A2_S0_M3_ONLINE` | 66.970 ± 0.007 | 79.447 | 56.613 | 68.863 | 87.501 | 1407.3 |
| `A3_KIN_LINK_CTRL` | 68.525 ± 0.083 | 79.177 | 59.464 | 71.990 | 87.520 | 1360.7 |
| `A4_ST_IDC_LINK` | 68.371 ± 0.092 | 79.062 | 59.280 | 72.294 | 87.518 | 1354.0 |
| `A5_ST_IDC_SPLIT_LINK` | 68.435 ± 0.171 | 79.242 | 59.263 | 71.841 | 87.510 | 1382.3 |

## 支柱 2：Apache 2.0 `D-FINE-X` `motion_dev8` 对决（`passed=False`，胜出 `D2_DFINE_X_M32_FT_960`, `D0=87.049 -> 78.727`）

## 支柱 3：`SportsMOT val45` 跨基准三层（`Objects365+COCO -> SportsMOT train45` 纯净精调）
| Arm (`Overall / Basket / Foot / Volley`) | Overall (`mean ± std`) | Basketball | Football | Volleyball |
| --- | --- | ---: | ---: | ---: |
| `SP_A0_PERSISTENT_SAM2` | 72.203 ± 0.000 | 75.106 | 67.944 | 74.552 |
| `SP_A1_RULE_CTRL` | 72.782 ± 0.000 | 75.780 | 68.316 | 75.349 |
| `SP_A2_M3_ZERO_SHOT_DANCE` | 77.081 ± 0.000 | 79.289 | 73.386 | 79.872 |
| `SP_A2_M3_INDOMAIN` | 77.316 ± 0.009 | 79.471 | 73.637 | 80.177 |
| `SP_A3_KIN_LINK_CTRL` | 78.069 ± 0.014 | 80.102 | 74.549 | 80.874 |
| `SP_A4_ST_IDC_LINK` | 78.630 ± 0.038 | 80.521 | 75.167 | 81.604 |
| `SP_A5_ST_IDC_SPLIT_LINK` | 78.571 ± 0.033 | 80.677 | 75.020 | 81.292 |
