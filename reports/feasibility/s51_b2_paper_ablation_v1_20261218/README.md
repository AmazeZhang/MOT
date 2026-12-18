# S51 v1.1 VisRoute / B2 小论文补证

**FAILED / INCONCLUSIVE**。于 A0 停止。23 项静态文件锁通过，运行期资产锁未落盘。A1–D 均未启动，0 GPUh。没有 S51 TrackEval 分数，论文表 1 与表 4 暂无新增证据。 [冻结协议](../../../manifests/protocols/s51_b2_paper_ablation_v1_20261218.yaml) · [运行清单](run_manifest.json)

| 尝试 | 已完成的检查 | 停止原因 |
| --- | --- | --- |
| `r0` | 核对 23 个冻结哈希与 Git 原始字节 | 两份 S34 CSV 的工作区副本使用 CRLF，导致静态检查失败。原字节已保留，检出版本改为与提交完全一致。 |
| `r1` | `PASS_REPO_ONLY`，23/23 | A0 的资产检查命令缺少历史 S26 离线依赖路径，找不到 `einops`。 |
| `r2` | `PASS_REPO_ONLY`，23/23。恢复历史依赖搜索路径后，65 个缓存及 11 个历史锚点的校验代码执行至输出步骤。 | 服务器资产锁导出把 `numpy.int64` 交给 JSON 编码器，未生成 `asset_locks.json` 或 A0 验收凭据。 |

第二次兼容修复用完额度。正式尝试的 A0 验收未过，`r2` 中的全量资产哈希清单未写出。堆栈和执行源码记录了停止位置。 [失败堆栈](evidence/r2_asset_lock_failure.log) · [核验清单](checks.json)

停机后按用户要求单独验证导出修复。真实输入的 23 项静态锁、65 份缓存与 11 个历史锚点通过核验，资产锁成功写入并重新读取。输出的每轮 20,355 个拟合样本与三个历史种子精确一致。验证使用 0 GPUh，未读取 `val25` GT，未新增正式尝试。 [验证摘要](evidence/exporter_validation/engineering_validation.json) · [验证版资产锁](evidence/exporter_validation/asset_locks.json)

| 冻结范围 | 计划 | 完成 |
| --- | ---: | ---: |
| A1 工程冒烟 | 12 步 | 0 |
| B 学习拟合 | 7 组 | 0 |
| B 标定 / val25 闭环 | 189 次 / 175 段 | 0 / 0 |
| C 必选 CPU 公开基线 | 2 组 × 25 段 | 0 |
| D 官方 TrackEval | 9 组总体 / 225 段 | 0 / 0 |

训练拟合、预测和官方评分均未开始。A0 仅读取 `train40` GT 做哈希核验，`val25` GT 未打开。历史锚点只用于核验来源，未计作 S51 新运行。仅做 CPU 核验，未探测任何 GPU。同族只读审阅确认停机凭据和覆盖一致。 [计划与实际覆盖](evidence/coverage.csv) · [完整性审阅](EXPERIMENT_AUDIT.md) · [主张边界](CLAIMS_FROM_RESULTS.md)

用户选择本次范围止于导出修复验证。S51 v1.1 保留停机裁决。若后续修订任务获批，正式尝试从 A0 开始。 [任务书](../../../docs/a2a/S51_B2_PAPER_ABLATION_TASK.md)
