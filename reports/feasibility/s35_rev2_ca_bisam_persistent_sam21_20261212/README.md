# S35-rev2 实验报告：持续传播 `SAM 2.1 + M1/M2` Stage A1 止损归因报告

> 状态：**`STOPPED_AT_STAGE_A1_GATE`**（Stage A0 与 `t_pos` 单测全过；Stage A1 `dancetrack0020` 验证修复 1–3 核心机制起效，但无 M3 模态框最高 **`53.459 HOTA < 56.0`** 硬门槛，依协议 **`on_fail: STOP_AND_REPORT_DIAGNOSTIC`** 在 Stage B/`val25`/`test35` 前停机归因；修复 4 `S1_M3_ONLINE` 随 Stage B 跳过）
> 规范：[experiment_reporting.md](../../../docs/experiment_reporting.md) · 冻结协议：[s35_rev2_ca_bisam_persistent_sam21_20261212.yaml](../../../manifests/protocols/s35_rev2_ca_bisam_persistent_sam21_20261212.yaml) · 任务书：[S35_REV2_CA_BISAM_PERSISTENT_SAM21_TASK.md](../../../docs/a2a/S35_REV2_CA_BISAM_PERSISTENT_SAM21_TASK.md)

## 一页结论

- **Experiment ID / 运行目录**：`s35_rev2_ca_bisam_persistent_sam21_20261212` / `/media/imc/data/mot-data/runs/s35_rev2_ca_bisam_persistent_sam21_20261212/`。
- **实际覆盖与算力消耗**：完成 Stage A0（含 GPU 1 上 `t=2..100` 共 `297` 对象步 `_batched_propagate_tracks` vs `sam.track_step` 数值等价单测）与 Stage A1（物理 GPU 1 上 36+ 拥挤舞者 `dancetrack0020` 跑通 `S0/S1/S2`，`2` 次协议允许的工程修复后完整收口）；**Stage B/C/D 按停机门槛跳过，盲测 `val25` 与 `test35` 保持 100% 未触碰**。总墙钟 **`0.855h`**（上限 `10.0h`）、总卡时 **`0.789 GPUh`**（上限 `48.0 GPUh`）、新增非符号链接磁盘 **`0.005 GiB`**（上限 `25.0 GiB`）。

| 冻结门槛（Stage A0 / A1） | 实测值 | 判定 | 证据位置 |
| --- | --- | --- | --- |
| Stage A0 `_batched_propagate_tracks` 等价性 (`t=2..100`, 297 步) | `pred_masks` & `obj_ptr` diff = **`0.0`**, logit diff `<= 9.09e-7` | **PASS** | `diagnostics.json` |
| Stage A1 显存 (`<= 18.0 GiB`, `dancetrack0020` GPU 1) | `S0 = 4.107`, `S1 = 4.401`, `S2 = 8.267 GiB` | **PASS** | `diagnostics.json` |
| Stage A1 投影 6 卡 `val25` 耗时 (`<= 1.5h/arm`) | 最慢 `S2 = 0.683h` | **PASS** | `stage_a1.json` |
| Stage A1 `M2` 非零干预 (`swapped + stitched > 0`) | `1 swap + 2 stitch = 3` (eval `89`) | **PASS** | `diagnostics.json` |
| **Stage A1 `max(S0, S1) >= 56.0 HOTA`** | **`S1 = 53.459`** (`S0 = 52.025`) | **FAIL (STOP)** | `aggregate_metrics.csv` |
| Stage B (`dev8`), C (`val25`), D (`test35`) | 未运行（完整归因停止） | **SKIPPED** | `aggregate_metrics.csv` |

---

## 核心实验对比（`dancetrack0020` 583 帧，无 M3 仅模态框）

| 版本与条件 ID | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FP | FN | 关键机理遥测 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| *(S35 v1 历史)* `S0_SAM2_NATIVE_BASE` | 48.589 | 60.529 | 39.478 | 52.889 | 66.387 | 163 | 1,984 | 4,634 | `births=128`, 3 帧停传 |
| *(S35 v1 历史)* `S1_CA_MEM_ONLINE` | 51.717 | 60.556 | 44.697 | 60.447 | 62.467 | 910 | 3,239 | 3,423 | `691` 次 LOST Re-ID |
| **S35-rev2 `S0_SAM2_NATIVE_BASE`** | **52.025** | **61.645** | **44.403** | **58.648** | **66.962** | 194 | 2,544 | 3,927 | **`+3.436 HOTA / +4.925 AssA`**, `76` 次持久 SAM2 重锁 |
| **S35-rev2 `S1_CA_MEM_ONLINE`** | **53.459** | 61.062 | **47.318** | **62.012** | 65.049 | 357 | 2,887 | 3,807 | **`+1.742 HOTA vs v1 / +2.621 AssA`**, IDSW `910->357` |
| **S35-rev2 `S2_CA_BI_ISLAND`** | **53.334** | 60.837 | 47.280 | 61.731 | 65.000 | 317 | 2817 | 3927 | 89 岛, 1 swap, 2 stitch |

---

## 精确数学归因：为何核心修复起效却仍止于 `53.46 < 56.0`？

1. **修复 1–3 均在机理层面起效**：持续传播单独将 `S0` 推高 **`+3.436 HOTA / +4.925 AssA`**（`76` 次原号重锁）；近程记忆 + 分层 `RELIABLE` 优先 + `Union-IoU CoI` 将 `S1` 推高至 **`53.459 HOTA / 47.318 AssA / 62.012 IDF1`**（相比 v1 降 `553` 次 IDSW）；广义 M2 成功触发 `1 swap + 2 stitch = 3` 次非零干预并降 `S1` IDSW `357->317`（净 `HOTA -0.125`）。
2. **模态框 `DetA ~ 61.1` 物理上限使得“无 M3 的 `S0/S1 >= 56.0`”几乎不可达**：在 36 名重度互遮舞者的 `dancetrack0020` 上，纯可见掩码框的 `DetA` 被物理封顶在 `61.1–61.6`（S35 v1 仅靠 M3 才将 `dt0020 DetA` 拉升 `+10.35` 至 `70.96`，`HOTA 60.54`）。按 $HOTA \approx \sqrt{\text{DetA} \cdot \text{AssA}}$，在 `DetA = 61.1` 下若要过 `56.0 HOTA`，`AssA` 必须达到 $56^2 / 61.1 = 51.3+$（高于 S35 v1 全配齐 `S3_CA_BI_AMODAL` 水平）；若纯按 S35 v1 M3 `DetA=70.96` 结合本次 `AssA=47.32` 作**未经实测的几何估算**约为 `~57.9`（因 Stage B 跳过，该组合尚未在 rev2 实测）。
3. **严格守规停机**：依 `AGENTS.md`（不准擅改冻结门槛、超出 `2` 次阶段修复即止损），已完整保留现场等待研究端裁决：由研究端拍板是否关闭 `Round 2/2` `SAM 2.1 + YOLOX-X` 路线并转向高上限范式，或显式修订协议将 `S1_M3_ONLINE` 纳入 Stage A1 解锁 Stage B/C。
