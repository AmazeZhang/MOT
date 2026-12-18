# S51 v1.2 · VisRoute 邻框消融与同检测流对照的工程重试

## 身份与决定

2026-12-18，`s51_b2_paper_ablation_v1_2_20261218`。[版本协议](../../manifests/protocols/s51_b2_paper_ablation_v1_2_20261218.yaml)与其锁定的[父协议](../../manifests/protocols/s51_b2_paper_ablation_v1_20261218.yaml)共同定义本轮。[v1.1 回传](../../reports/feasibility/s51_b2_paper_ablation_v1_20261218/README.md)在 A0 停止，r0–r2 保留，未产生新预测或分数。v1.2 只修订执行与留档，不重新选择模型。设计冻结，服务器运行环境与命令尚待锁定。仅在用户下发后执行，提交和推送不代表训练已启动。

[父任务](S51_B2_PAPER_ABLATION_TASK.md)第 2–4 节的科学条件、验收、留档与失败规则继续适用。本页替代其版本、路径、静态检查入口、尝试编号及实现状态。有冲突先记录并停止。遵守 [AGENTS](../../AGENTS.md)、[任务规范](../experiment_task_contract.md)和[报告规范](../experiment_reporting.md)。

## 科学设计与停止规则

同一冻结 S26 train40 YOLOX-X 缓存，独立闭环。K=3 对 K=0 只改变是否允许邻框内容与相对几何。沿用固定的[序列清单](../../reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/input_splits.json)、5 段 640 帧尾段、27 组 STRICT_HIGH_EMIT 标定、从头训练 6 轮末权重、历史验证集暴露披露和 S34 严格重标 s13 加 S27 s37/73 参照。只用训练 GT 拟合和标定，锁定所有预测前不得读取 val25 GT。

- A 部分仍以 TrackEval COMBINED_SEQ 的 K=3 减 K=0 为准。三种子均值 ΔHOTA ≥ +0.50 点、ΔAssA ≥ +0.80 点，且同至少两个种子的两项差值均为正，才支持使用邻框的整体收益。数值未达则报告完整 K=0 并收窄为组合结论，证据缺失为 INCONCLUSIVE。只做本轮，不调 K。
- B 部分核对四配置三种子排序与描述性交互。C 部分比较同流公开跟踪器。二者均不能替代 A 部分。保留逐种子、逐视频、负例、附带身份损害和不确定性，不作三种子显著性推断。不扩到 test35 或其他库。

## 从 A0 开始

记录本次领取时间、HEAD、工作区差异、两份协议和入口脚本哈希。不得回退到历史提交。仓库根目录执行下列 CPU 检查，保存输出与退出码。保证 S34 两份表的字节与冻结提交一致，出现差异留证，不更新锁放行。

```sh
export CUDA_VISIBLE_DEVICES=''
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/scripts:/media/imc/data/mot-data/third_party/FDTA:/media/imc/data/mot-data/runs/s26_yolox_train40_realtime_and_motip_20261209/python_deps${PYTHONPATH:+:$PYTHONPATH}"
/home/imc/anaconda3/envs/mot-det/bin/python -B scripts/s51_v12_check_handoff.py
/home/imc/anaconda3/envs/mot-det/bin/python -B -m unittest discover -s tests -p test_s51_retry.py
```

仓库检查仅为 PASS_REPO_ONLY。服务器沿用 S34 离线依赖路径，核实 einops 及全部依赖版本，禁止联网装包。服务器负责集成启动器与下游阶段，记录真实命令、源码、版本、解析配置、依赖和资产锁。资产检查入口为 `scripts/s51_common.py <attempt绝对路径>`，需使用同一 CPU 环境。由该入口创建全新 stage_a0，禁止预建该子目录或复用旧收据。新入口未在服务器实跑。正式运行根目录为 `/media/imc/data/mot-data/runs/s51_b2_paper_ablation_v1_2_20261218`，尝试目录为其下的 `attempts/r3`，兼容重试顺次 r4、r5。禁止覆盖既有目录。以本次实际时间起算并在所有尝试间累计。

| 阶段 | 需要完成的操作与证据 | 通过后 |
|---|---|---|
| A0 | 复核父协议 23 项文件锁及新增锁，重新生成并读回 65 份缓存、11 个锚点的资产清单，对照已验证的清单内容，确认每轮 20,355 样本。保存 resolved_protocol、preflight、asset_locks、正式运行快照与锁。 | A1 |
| A1 | 服务器先完成 GPU 安全检查与授权资源预算估计。使用现有 worker 的 smoke 入口，物理 1、K0 s73，12 步、356482 参数、4 键、梯度并集及两项对齐误差 ≤ 1e−6。保存 smoke、峰值与预测总成本。 | 通过且在预算内进入 B |
| B | 使用 worker 的 fit 入口。K0 × 13/37/73，QMem、Spatial 各 × 13/37。7 次拟合各 40,710 步、122,130 样本曝光，189 次标定，175 段盲态推理与 200 帧前缀检查。按臂和种子隔离。 | C |
| C | CPU 上集成 OC_SORT 仓库 BYTETracker、OCSort 原生默认配置共 50 段，按父任务处理可选基线。缺少必选基线记录缺项，禁止宣称 C 完成。封存全部已有预测与哈希。 | 盲锁完整后 D |
| D | CPU 一次正式 TrackEval，核对 CLEAR、原始全精度锚点和覆盖，9 组总体及 225 行逐段为必选目标，缺项显式列出。 | R |
| R | 按[模板](../templates/report_bundle/README.md)交付全精度表、学习曲线、判门、样例、审阅及哈希。更新进度、索引和交接。 | 停止 |

服务器仍须实现并锁定调度、GPU 核验、公开基线、评分与报告集成。长任务使用持久日志或 tmux。物理 0、5 禁止使用和探测。每次 GPU 尝试前核对允许物理 1/2/3/4/6/7 的 PCI、UUID、分配与逻辑映射，单进程单 UUID。硬件异常或非有限状态立即停机保留证据。CPU 步骤禁用 CUDA。

全轮上限 4 h、14 GPUh、10 GiB 新增、保留 50 GiB 空闲、90 人分钟含 20 分钟收尾预留。新额度最多两次无语义兼容修复，保存失败、修复差异和新尝试，重新从 A0 验证，不得通过改变训练或评测条件解决故障。若失败不可修、超预算或缺证，转 R 并明确未运行项，禁止静默重评。报告目录为 `reports/feasibility/s51_b2_paper_ablation_v1_2_20261218/`，不得写入 v1.1 目录。服务器不得自动提交、推送或上传。
