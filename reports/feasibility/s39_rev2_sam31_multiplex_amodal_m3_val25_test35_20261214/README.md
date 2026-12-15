# S39-rev2 实验报告：校准版 `SAM 3.1 Object Multiplex` + 即插即用 `12K M3` & `478K ST-IDC` (`DanceTrack`, `STOPPED_AT_STAGE_A1_DIAGNOSTIC`)

- **资源消耗**：**`2.776h`**（上限 `9.5h`） / **`5.490 GPUh`**（上限 `45.0`） / **`0.215 GiB`**（新增运行与提交包磁盘，物理 GPU `[1, 2, 3, 4, 6, 7]`）。
- **许可与因果口径**：`Meta_SAM_License_User_Approved_Gated_Weights`；`SAM 3.1 Object Multiplex natively uses hotstart_delay=15 and recondition_every_nth_frame=16 (15-frame streaming confirmation buffer). Downstream M3 AmodalRefinerMLP is strictly 0-frame online and ST-IDC is strictly <=60-frame causal (verified by 200f vs 260f->200f truncation parity).
`

## Stage A1：密集人群显存压测与 `motion_dev8` 阈值校准（零 `val25` 窥探）
- **状态**：`GATE_FAIL` | 安全批大小 = `2` | 密集场景峰值显存 = `12.28 GiB`（`<= 22.0`） | `dev8` 最高峰值显存 = `14.10 GiB` | 6 卡 `train40+val25` 投影 = `1.357h`（`<= 4.0h`） | 胜出 `prob_thresh` = **`0.7`**（`dev8 M31_A0 HOTA = 31.993` vs 门控 `57.827` / `S36 A0 = 56.827`）

| `prob_thresh` | Arm | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | Peak VRAM (GiB) | FPS |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | `M31_A0_NATIVE_SAM31` | 31.871 | 37.151 | 27.864 | 32.178 | -5.634 | 2217 | 51838 | 31613 | 14.098 | 2.207 |
| 0.50 | `M31_A2_M3_ZERO_SHOT_SAM2` | 35.396 | 43.415 | 29.188 | 35.831 | 13.157 | 4118 | 43268 | 23043 | 14.098 | 2.207 |
| 0.60 | `M31_A0_NATIVE_SAM31` | 30.715 | 36.174 | 26.675 | 29.976 | -9.979 | 2352 | 53990 | 32850 | 14.101 | 2.156 |
| 0.60 | `M31_A2_M3_ZERO_SHOT_SAM2` | 33.989 | 42.215 | 27.744 | 33.254 | 9.332 | 4539 | 45066 | 23926 | 14.101 | 2.156 |
| 0.70 | `M31_A0_NATIVE_SAM31` | 31.993 | 36.518 | 28.484 | 31.850 | 1.496 | 2043 | 43177 | 34666 | 12.785 | 2.296 |
| 0.70 | `M31_A2_M3_ZERO_SHOT_SAM2` | 35.061 | 41.913 | 29.635 | 34.453 | 16.281 | 3784 | 36311 | 27800 | 12.785 | 2.296 |
