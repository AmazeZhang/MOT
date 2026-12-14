# S39 实验报告：`SAM 3.1 Object Multiplex` + 即插即用 `12K M3` & `ST-IDC` (`DanceTrack`, `STOPPED_AT_STAGE_A1_DIAGNOSTIC`)

- **资源消耗**：**`0.118h`**（上限 `9.5h`） / **`0.121 GPUh`**（上限 `45.0`） / **`7.408 GiB`**（含新环境 `envs/sam31`，物理 GPU `[1]`）。
- **许可合规披露**：`Meta_SAM_License_User_Approved_Gated_Weights`；`sam3.1_multiplex.pt` SHA-256 = `0567debeec80ba4a...`；`sam3` commit = `e5c4f025d249`；`obj_ptr` exposed = `True`.

## Stage A1：`dancetrack0004` (`1,203` 帧) GPU 1 冒烟（触发止损门，按协议停止）
- **status**: `GATE_FAIL` | `peak_vram_gib=21.62` (`<= 22.0` PASS) | `fps=4.30` | `proj_6gpu_hours=0.724` (`<= 4.0` PASS) | `HOTA=59.504` (`>= 62.0` **FAIL**)
- **历史锚点核对**：`S36-rev2` 中同序列 `dancetrack0004` 上 `A0_S0_PERSISTENT_SAM2` 实测 `HOTA = 57.997`（`DetA = 78.687`, `AssA = 42.912`），`S39` 的 `M31_A0_NATIVE_SAM31` 已较其高 `+1.507 HOTA` / `+4.048 AssA`；但开放词提示 `person` 引入额外背景检出（`4,854` 预测框 vs `4,586` GT 框，`FP = 528`）致 `DetA = 75.667`。

### Stage A1 缓存只读诊断（零新 GPU 消耗，不替代 Stage A1 止损门结论）
| Condition (`dancetrack0004`) | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | Frag |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M31_A0_NATIVE_SAM31` | 59.504 | 75.667 | 46.960 | 63.072 | 82.338 | 22 | 528 | 260 | 117 |
| `M31_A1_RULE_CTRL` | 59.754 | 76.100 | 47.067 | 63.220 | 82.861 | 30 | 512 | 244 | 111 |
| `M31_A2_M3_ZERO_SHOT_SAM2` | 61.279 | 79.404 | 47.369 | 64.513 | 87.048 | 22 | 420 | 152 | 65 |
