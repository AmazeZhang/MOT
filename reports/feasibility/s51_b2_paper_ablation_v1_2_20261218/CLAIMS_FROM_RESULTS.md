# S51 v1.2 论文主张边界

三项论文问题的只读复核总判定为 **PARTIAL**，同族审阅，暂定。邻框整体增量达到冻结门。范围为复用的 DanceTrack val25、冻结 S26 检测与特征、三个配对种子及固定训练标定配方。 [冻结门](evidence/gates.csv) · [数值复算](evidence/technical_replay.json)

## A · 邻框整体增量通过

| 种子 | ΔHOTA | ΔAssA | ΔIDF1 | ΔIDSW |
| --- | ---: | ---: | ---: | ---: |
| 13 | +1.946 | +2.618 | +2.461 | −169 |
| 37 | +1.450 | +2.012 | +1.768 | −172 |
| 73 | +2.914 | +4.251 | +3.322 | −75 |
| 三种子均值 | +2.103 | +2.960 | +2.517 | −138.67 |

在该配方下，允许使用三个重叠邻框时，三种子的 HOTA 和 AssA 均提高。K=0 为本轮独立训练，K=3 来自 S34 重标 seed 13 与 S27 seed 37、73 的全精度锚点，训练和推理都使用各自配置。比较涉及邻框内容与相对几何的组合。高交叠 IDSW 平均减少 85，逐视频 HOTA 胜、平、负为 18、0、7。九个例子来自独立闭环的 CLEAR 对齐，在线关联分数未保留。 [逐种子和逐视频差值](evidence/paired_k3_minus_k0.csv) · [病例](cases.jsonl)

## B · 四配置均值排序通过，正向交互未复现

四配置均值按 Shared-Base、VisRoute-QMem、VisRoute-Spatial、VisRoute 递增，HOTA 和 AssA 的逐种子排序均仅 2/3 保持。seed 37 的 VisRoute-Spatial 为 59.629 HOTA，高于 VisRoute 的 59.103。HOTA 和 AssA 的描述性交互均值分别为 −0.559、−0.992 点。各配置的损失、增强和邻框行为随配置共同变化，四配置表用于描述整体组合。 [表 4 数据](ablation_2x2_and_k0_3seed.csv) · [交互与排序](diagnostics.json)

## C · 同检测流的指标比较通过

同一冻结 S26 检测流上，VisRoute 平均 HOTA 比记录的原生默认 ByteTrack 高 10.424 点，比原生 OC-SORT 高 4.344 点，AssA 和 IDF1 也更高。VisRoute 平均原始 IDSW 多 356.67 和 418.67。VisRoute 使用学习及标定后的关联器与 PAFPN 特征，两个公开基线使用框与分数及原生默认配置。 [表 1 数据](public_tbd_same_det.csv) · [实现与阈值](evidence/public_baselines_config.json)

研究端回填表 4 的配对增量、各配置逐种子数据与均值，移除正向交互表述。表 1 标明同输入检测流、原生默认实现及 IDSW 差异。结果只覆盖复用的 val25，三个种子采用描述性汇总。之后归档 S51，服务器停在 R。
