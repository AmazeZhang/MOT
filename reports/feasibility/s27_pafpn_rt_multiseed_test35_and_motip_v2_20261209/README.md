# S27 · PAFPN_RT 三种子确认与 test35 打包

执行状态 `COMPLETED`，停止于 Stage E。Part 1 完成 8 组 val25、7 份 test35 ZIP；Part 2 两臂各100步后未过 CE 门，未启动长训或 val25。独立完整性与结论审阅尚未运行。

官方 test35 按用户授权采用 **35 段 / 38,551 帧**，原协议38,448帧已在任何S27 CUDA结果前修订。提交包为 `READY_NOT_SUBMITTED`，没有线上分数。

Part 1 数值确认门 `PASS`。B2相对B1三种子均值差 HOTA `+2.543789` / AssA `+3.586686`；HOTA正增量 `3/3`。B2均值 `59.607327`，样本标准差 `0.583293`。

| 条件 | seed | 复用 | HOTA | AssA | DetA | IDF1 | IDSW | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0_KALMAN_MATCHED | NA | False | 54.269892 | 37.227306 | 79.432160 | 54.171959 | 2558 | 4263 | 16827 |
| B0_OCSORT_USEBYTE | NA | True | 54.546791 | 37.665862 | 79.341197 | 54.349467 | 2068 | 6664 | 14354 |
| B1_PAFPN_RT | 13 | True | 56.937432 | 40.481400 | 80.382514 | 56.797086 | 2362 | 4325 | 16676 |
| B1_PAFPN_RT | 37 | False | 57.162648 | 41.038972 | 79.916185 | 57.260448 | 2286 | 4435 | 16652 |
| B1_PAFPN_RT | 73 | False | 57.090533 | 40.754080 | 80.258065 | 56.583782 | 2309 | 4330 | 16709 |
| B2_PAFPN_RT | 13 | True | 59.472531 | 44.037017 | 80.619353 | 59.267973 | 2072 | 4214 | 16739 |
| B2_PAFPN_RT | 37 | False | 59.103233 | 43.638477 | 80.364561 | 58.986301 | 2133 | 4222 | 16735 |
| B2_PAFPN_RT | 73 | False | 60.246217 | 45.359015 | 80.322409 | 60.893389 | 2109 | 4391 | 16692 |

逐视频三种子平均差胜/平/负 `17/0/8`，中位数 `1.152397`，最差 `dancetrack0014` `-4.097321`。官方总体为TrackEval COMBINED_SEQ，未用逐段平均替代。

GPU1效率沿用核验过的S26 seed13 B1/B2记录，B2 `19.397015 FPS`。纯运动匹配控制本轮实测 `21.669825 FPS`。均为排除磁盘图像解码的同步batch1计算边界，未对新seed分别测速。

MOTIP v2末20步平均身份CE为 YOLOX_MOTIP_BASE_V2: 3.974651 / YOLOX_VDA_MOTIP_OUR_V2: 3.973358，均高于1.20。等参、共享初始化、模块梯度和物理截断检查通过。该结果只支持本次100步验收未过门，不能证明长训必然失败，也不能定位单项修复的因果作用。

两项兼容性限制须保留。seed13为S26复用，其标定代理使用非严格发射；新seed按S27明确要求使用STRICT_HIGH_EMIT标定，所有正式推理均严格发射。val25有多轮既往暴露，三seed重复不能当作新数据集确认。事件案例只描述独立闭环CLEAR差异，未记录同状态分数与合法边掩码，不宣称机制因果。

[完整精度总体](aggregate_metrics.csv) · [逐段](per_sequence_metrics.csv) · [门槛与配对差值](decision.json) · [效率](efficiency_frontier.csv) · [曲线](learning_curves.csv) · [诊断](diagnostics.json) · [验收](checks.json) · [工件](artifacts.json)

本轮资源 `1.487h / 5.296 GPUh`，新增数据 `7.265 GiB`，GPU0/5未进入任何CUDA环境。大型权重、缓存、完整日志位于 `/media/imc/data/mot-data/runs/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209`；提交包位于 `/media/imc/data/mot-data/submissions/s27`。

下一步仅复核本报告与七份提交包，补完整性和结论审阅后由研究端裁决。未启动新路线、SportsMOT或线上上传；未自动commit/push。
