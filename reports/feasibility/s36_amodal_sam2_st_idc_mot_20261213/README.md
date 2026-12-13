# S36 实验报告：`Amodal-ST-SAM` 闭环结果（`STOPPED_AT_STAGE_A1_GATE`）

> 状态：**`STOPPED_AT_STAGE_A1_GATE`** · 决策：`NEGATIVE_STAGE_A1_VAL25_ONLINE_GATE_NOT_MET`
> 冻结协议：[s36_amodal_sam2_st_idc_mot_20261213.yaml](../../../manifests/protocols/s36_amodal_sam2_st_idc_mot_20261213.yaml) · 任务书：[S36_AMODAL_SAM2_ST_IDC_MOT_TASK.md](../../../docs/a2a/S36_AMODAL_SAM2_ST_IDC_MOT_TASK.md)

## 一页结论与资源汇总

- **总墙钟 / 总卡时 / 额外磁盘**：**`0.686h`**（上限 `8.0h`） / **`2.429 GPUh`**（上限 `36.0 GPUh`） / **`0.281 GiB`**（上限 `25.0 GiB`）。
- **Stage A0 预检与单测**：`PASS`（`S0` `t_pos` 297 步 mask/ptr diff=`0.0`；`ST-IDC` `~478338` 参数 + `260f->200f` 截断零误差；零启发式 `DINOv2`）。
- **Stage A1 未见 `val25` 在线门**：**FAIL (STOP)** — `A2_S0_M3_ONLINE = 66.972` (`+2.914` vs `A0`, `A1=64.310`, VRAM `<= 5.862 GiB`)。

### 权威未见 `DanceTrack val25`（25 段 / 25,508 帧）六臂对照结果
| Arm | 延迟 | HOTA | DetA | AssA | IDF1 | MOTA | IDSW (HighOvl / AfterGap) | dt0004 FPS / VRAM | Causal Diff |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `A0_S0_PERSISTENT_SAM2` | 在线 0f | 64.057 | 75.321 | 54.694 | 67.921 | 83.645 | 1025 (640 / 794) | 12.14 / 2.170 | 0 |
| `A1_S0_RULE_CTRL` | 在线 0f | 64.310 | 75.763 | 54.797 | 68.105 | 84.417 | 1102 (705 / 805) | 12.12 / 2.170 | 0 |
| `A2_S0_M3_ONLINE` | 在线 0f | 66.972 | 79.447 | 56.616 | 68.863 | 87.504 | 1413 (937 / 821) | 11.93 / 2.170 | 0 |
| `A3_KIN_LINK_CTRL` | — | SKIPPED | — | — | — | — | — | — | — |
| `A4_ST_IDC_LINK` | — | SKIPPED | — | — | — | — | — | — | — |
| `A5_ST_IDC_SPLIT_LINK` | — | SKIPPED | — | — | — | — | — | — | — |

### Stage A1 核心发现与守规停机交接（未见 `val25` 全新标杆已建立，盲测 `test35` 零触碰）
1. **零启发式 `DINOv2` 彻底解放未见 `val25` 在线天花板**：干净持久 `SAM 2.1` 基准 `A0_S0_PERSISTENT_SAM2` 即达 **`64.057` HOTA**（大幅超越 S30 `30.346` 与 Phase 1 `B2 = 59.607`）；严格在线 `A2_S0_M3_ONLINE`（`12,292` 参数 M3 仅在 `train40` 拟合，`dt0004` 实测 `11.93 FPS / 2.170 GiB`、`200f` 截断零误差）在 **`val25` 上实现 `25/25` 胜 `A0`（`+2.914 HOTA / +4.125 DetA / +1.922 AssA / +3.859 MOTA`）且 `25/25` 胜零参数解析 `A1`（`+2.661`）**，达到 **`66.972` HOTA**，大幅领先 CVPR 2026 **`S33_FDTA_HUNGARIAN` (`64.919`) `+2.053`**。
2. **唯一停机原因与残留瓶颈**：因协议 Stage A1 在线硬门槛设为 `>= 68.0`（实测 `66.972`，仅差 `1.028`），严守 `on_fail: STOP_AND_REPORT_VAL25_ANCHOR` 在解锁 Stage B 前停机，**未进入 Stage B/C/D**。CLEAR 诊断显示 `A2` 有 **`821 / 1413` (`58.1%`)** 为 `after-gap` 断轨切换（`AssA = 56.616`），与 `ST-IDC` (`A4/A5`) 目标完全契合。
3. **已完整冻存后续资产（仅耗 `0.686h / 2.429 GPUh`）**：`train40`（`40` 段）与 `val25`（`25` 段）完整 `S0` 遥测与 `256`-dim `obj_ptr` 缓存、以及 `m3_train32.pt` / `m3_train40.pt` 已保存于运行目录，等待研究端审阅后拍板是否签发修订解锁 **Stage B → C（零额外 `SAM 2.1` 前向直测 `ST-IDC` 冲刺 `70+`）**。
