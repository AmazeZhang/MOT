# S42 首轮服务器回传复核

2026-12-15 · 研究端核对 `bcf2e07`。依据[服务器原始报告](../../reports/feasibility/s42_association_value_v1_20261215/README.md)、[执行审计](../../reports/feasibility/s42_association_value_v1_20261215/EXPERIMENT_AUDIT.md)和[实际下发的 24 维 v1 协议](../../manifests/protocols/s42_association_value_v1_20261215.yaml)。原始报告及尝试保持不变。

## 结论

A 工程检查通过。B 完成训练后，首个 NEW 对照在逐行检查时中止。服务器回传时未封存 B 预测，也未为新增的 11 个条件运行 TrackEval。故没有 VALUE 的表现可供判断。维持第一轮未决，不淘汰假设，不升级多种子、完整验证或盲测。既有 73.5 test35 记录不变。

| 检查对象 | 可核验证据 | 限制 |
|---|---|---|
| [文件清单](../../reports/feasibility/s42_association_value_v1_20261215/artifacts.json) | 本地 13 项齐全，10 项字节直接匹配，3 项 CSV 在内存还原 CRLF 后长度与 SHA-256 一致。5 份 S42 源码直接匹配 | 无本地服务器专有缓存、原始轨迹、模型或任务日志，未独立重跑 TrackEval |
| [阶段 A](../../reports/feasibility/s42_association_value_v1_20261215/evidence/stage_a_summary.json) | MIX 共 78,549 行，五个锚点各五项浮点和四项计数差全零。M3/MIX 另有逐段检查，K3/K4/K5 对齐历史聚合 | 使用共享初始模型验证 0012 的 7 × 81 块前缀一致性。训练后的一致性仍待检 |
| [训练曲线](../../reports/feasibility/s42_association_value_v1_20261215/evidence/training_curves.csv) | 36 行数值有限。三头各 12 轮，197,375 候选边，386 步/轮，合计各 4,632 步、2,368,500 次样本暴露。E、S、V 首末 MSE 分别为 0.127301→0.050326、0.134487→0.057308、0.041403→0.024488 | 标签分别为 y、sign(U)、U/h，数值不可横比。没有开发集泛化证据 |
| [阶段 B](../../reports/feasibility/s42_association_value_v1_20261215/report.json) | 报告记载 DET/MK3/MK4/MK5 已输出。最终汇总及逐段 CSV 分别为 0/16、0/128 行，gate 为空，ORACLE 和同状态诊断未执行 | 5 个旧锚点已在 A 做回放。零覆盖仅指 B 的完整交付 |
| 资源和尝试 | 服务器记载 0 GPUh。[尝试表](../../reports/feasibility/s42_association_value_v1_20261215/evidence/attempts.json)记录了 A 合成测试失败、A 修复通过、B 中止 | 第三个逻辑尝试对应物理目录 attempt_002_failed_stage_b。report.json 起止差 104.294646 秒，起点等于 A 摘要时间，wall_seconds 383.265 等于 A 自身耗时。整轮累计耗时需用原始日志核算，不能据此重置预算 |

## 停因与建议

[生成器](../../scripts/s42_decoders.py#L52)把各端点转成 Python float 再减。[校验器](../../scripts/s42_run.py#L401)先用 float32 相减，最后转 float。本地抽取实际生成函数和高度断言，用标准库模拟 float32 舍入。令 y1 = 256 + 2⁻¹⁵，y2 = 800，生成高度为 543.9999694824219，旧校验高度为 544.0。差 0.000030517578125，超过 0.000001。先转换两端点后精确对齐。这验证了错误机制，服务器指出的 0012 第 855 帧仍需用原始数据核对。

**建议仅追加一次兼容修复**，将宽高检查统一成端点先转换再相减，保持 1e−6、框和所有科学参数不变。原协议修复额度已用完。用户已在复核后明确授权该次修复，原报告不作任何追改。

[现有 B 入口](../../scripts/s42_run.py#L331)会重新生成四组对照并训练三头，导出路径也与原报告相同。不能直接重启。优先在新尝试目录核验并只读复用 A、四组输出、E/S/V 权重、scaler_stats.npz 和训练曲线。缺件先请求原件。新增预测全部通过行级不变量和训练后前缀一致性后，封存 128 个文件，再评 11 个新条件，与 5 个锚点合并，最后才进行 GT 诊断。沿用原 8 项门槛，回传后强制停机。

## 获批后的交接

[004 增补任务](../a2a/S42_STAGE_B_RESUME_004_TASK.md)和[v1.1 协议](../../manifests/protocols/s42_stage_b_resume_004_v1_1_20261215.yaml)已准备。对比 bcf2e07，本地执行代码只改变第 401–402 行。5 个脚本通过语法编译，按二进制单精度舍入模拟两轴宽高、1 像素下限和 1e−4 故意错误，旧误差复现、新检查通过、故意错误被拒。尚未在服务器执行，必须在原环境用实际 NumPy 和缓存再次验证。服务器负责实现隔离恢复入口，不能把修正后的原入口直接当成续跑脚本。
