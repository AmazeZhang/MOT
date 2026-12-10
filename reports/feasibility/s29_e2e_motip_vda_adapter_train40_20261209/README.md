# S29 · 全联合 MOTIP 与零初始化 VDA-Adapter

执行状态 `COMPLETED_STAGE_E`。双臂固定末轮、三条件双协议共6×25段评测和GPU1画像已完成，停在Stage E。完整性审阅为`WARN`，结果到主张判断为`no`，均为同家族暂定审阅；未独立复现实验。

用户授权协议v2：全部条件 det/newborn=0.50/0.50，主hungarian@0.30、副object-max@0.20。S16历史64.520来自0.30/0.60，仅作背景；本轮+0.8门使用同阈值ZERO_FT实测值。修订发生于任何S29基线科研指标或长训结果出现前。

| 条件 | 协议 | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E2E_MOTIP_OFFICIAL_ZERO_FT | hungarian_030 | 59.632421 | 47.876182 | 74.570751 | 63.562952 | 84.956562 | 2842 | 6086 | 24942 |
| E2E_MOTIP_OFFICIAL_ZERO_FT | objectmax_020 | 60.655713 | 49.487430 | 74.630529 | 64.618487 | 84.984988 | 2776 | 6087 | 24943 |
| E2E_MOTIP_BASE_FT | hungarian_030 | 62.253267 | 52.410901 | 74.278855 | 66.528015 | 84.563487 | 2928 | 7375 | 24452 |
| E2E_MOTIP_BASE_FT | objectmax_020 | 62.850833 | 53.412831 | 74.294662 | 67.210810 | 84.512854 | 2998 | 7397 | 24474 |
| E2E_MOTIP_VDA_FT | hungarian_030 | 62.551039 | 52.714771 | 74.534041 | 66.706727 | 84.339634 | 2993 | 7326 | 24940 |
| E2E_MOTIP_VDA_FT | objectmax_020 | 62.042159 | 51.900816 | 74.481982 | 66.044347 | 84.340967 | 2976 | 7333 | 24947 |

主协议数值晋级门 `NOT_MET`。VDA−BASE HOTA `+0.297773`、AssA `+0.303870`、DetA `+0.255185`；VDA−同口径ZERO HOTA `+2.918619`。
逐视频胜/平/负 `13/0/12`，中位数 `0.178283`，最差 `dancetrack0058` `-14.501590`。本轮3项主要阈值未过门，决定为`NO_PROMOTION / STOP_CURRENT_VARIANT`；不进入S30。


副协议object-max下VDA相对BASE为`-0.808674 HOTA / -1.512015 AssA`。主协议总IDSW `2928→2993`、高交叠IDSW `1854→1959`、缺口后IDSW `1248→1285`，不能将小幅总体提点解读成身份切换改善。两臂共享初始化、样本、步数及共享参数学习率匹配；VDA额外增加参数和辅助损失，本轮检验的是整包改动。

GPU1画像中Adapter增加约`2.929 ms/frame`，两次测量的CPU预处理相差约`5.845 ms/frame`。因此测得VDA总FPS略高不能支持计算更快的主张，也不能与排除预处理的历史FPS直接相减。未做额外测速或调参重跑。

[完整性审阅](EXPERIMENT_AUDIT.md) · [主张边界](CLAIMS_FROM_RESULTS.md)。审阅直接核对了1,404个指标单元，原始TrackEval详细CSV因输出精度最多相差约`2.96e-6`点，计数完全一致。大checkpoint哈希引用执行端核验；审阅没有重新训练、推理或评测。

完整性范围：原生六卡BF16训练、同一初始化和片段日程，新增478,785参数（实际原模型59,141,664的0.8096%），仅加外观残差，框/坐标无直接改写或quality缩放。首个elastic rendezvous启动前SIGSEGV尝试已保留，静态启动修复1/2，两臂都用相同FP32 MSDA算子桥接。

本轮仅seed13、复用val25；没有test35、SportsMOT、多seed、上传或自动commit/push。辅助可见性标签是几何代理与合成遮挡。配对事件是独立闭环描述，不能证明单一机制或把未发生切换当作正确恢复。

[完整精度总体](aggregate_metrics.csv) · [逐序列](per_sequence_metrics.csv) · [曲线](learning_curves.csv) · [效率](efficiency_frontier.csv) · [诊断](diagnostics.json) · [运行锁](runtime_lock.json) · [检查](checks.json) · [工件](artifacts.json)

原始产物 `/media/imc/data/mot-data/runs/s29_e2e_motip_vda_adapter_train40_20261209`。当前资源取自各UUID守卫预留卡时与总墙钟，包含启动/退出和先前工程阶段，详见manifest。

下一步：研究端仅复核本轮负结果与已有证据，决定是否另立新假设。本轮不追加诊断、改阈值、S30、多seed、test35或SportsMOT，不自动commit/push。

资源：自动执行于2026-12-10 05:59:49停止，总墙钟`9.174h`、`45.822 GPUh`。训练峰值BASE约19.599GiB、VDA约21.330GiB。全部4轮权重、12份逐rank完整训练日志、原始轨迹和决策样本已保留；报告曲线为阶段性抽样导出，完整逐步日志在数据盘。
