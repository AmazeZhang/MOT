# S49 公开论文检索记录

2026-12-17 · 关键词 `multi-object tracking memory assignment long-term`，2024–2026，六个接口每源上限 1 篇，另以题名和机制专题检索。仅在项目本地整理实验信息。以下是接口实际回传及手动查阅的候选，不是系统综述。

## 多库接口结果

| 来源 | 标题与链接 | 年份 | 作者 | 场合 | 接口引用计数 | 筛选 |
|---|---|---:|---|---|---:|---|
| Crossref | [Transformer-based Multi-Object Tacking Long-term and Short-term Memory](https://doi.org/10.1109/iccece65250.2025.10984843) | 2025 | Zihao Yang, Yi Zhuang | ICCECE | 1 | 仅元数据，长短记忆背景 |
| arXiv | [Awesome Multi-modal Object Tracking](https://arxiv.org/abs/2405.14200v2) | 2024 | Chunhui Zhang 等 | arXiv | 0 | 多模态综述，非核心 |
| OpenReview | 未返回匹配 | | | | | 不能证明无相关稿件 |
| DBLP | 解析失败 | | | | | 无可用条目 |
| OpenAlex | 限流及连接中断 | | | | | 无可用条目 |
| Semantic Scholar | 限流 | | | | | 无可用条目 |

## 专题检索核对

| 文献 | 年份 | 相关点 | 核对层级 |
|---|---:|---|---|
| [LiAM-SAM](https://arxiv.org/html/2609.28078v1#S4) | 2026 | 生命周期与长期锚 | 摘要及比较表 |
| [SAM3RL](https://arxiv.org/abs/2610.19931) | 2026 | 学习记忆控制 | 摘要 |
| [SAM2Dual](https://arxiv.org/abs/2608.18640) | 2026 | 双记忆融合 | 摘要 |
| [Competitive Memory Readout](https://arxiv.org/abs/2608.22064) | 2026 | 竞争记忆检索 | 摘要 |
| [Calibrating Track-Query Updates](https://arxiv.org/abs/2610.38494) | 2026 | 邻居校准 | 摘要 |
| [SAM2Long](https://mark12ding.github.io/project/SAM2Long/asset/images/paper.pdf) | 2025 | 多路径推理 | 原文方法段 |
| [DAM4SAM](https://arxiv.org/abs/2411.17576) | 2025 | 干扰物记忆 | CVPR 论文摘录 |
| [SAM2MOT](https://arxiv.org/abs/2504.04519) | 2025 | 分割驱动 MOT | 摘要 |
| [VLA-ReID](https://arxiv.org/abs/2607.17157) | 2026 | 全局检测关联 | 摘要 |
| [Track-OPD](https://acceptodds.com/papers/iclr2027-60185) | 在投稿件 | 未来后果蒸馏 | 仅镜像，原站需浏览器验证 |
| [Interval Bound Propagation](https://arxiv.org/abs/1810.12715) | 2018 | 上下界工具 | 检索补充的早期方法 |

## 检索总结

已知相近方法包括记忆准入、长短记忆融合、干扰物检索、传播校准及未来关联监督。本项目把问题缩小至写入时是否能识别不同目标独立改变读取状态所导致的空间归属不稳定。没有充分证据声称首创。详细比较、可证伪假设及适用范围见[研究备忘录](docs/research/s49_direction_20261217.md)。

### 接口错误原文

首次在受限环境下查询及联网重试的错误记录如下。引用计数仅为返回值。

```text
[arxiv] Error on query 'multi-object tracking memory assignment long-term': HTTPSConnectionPool(host='export.arxiv.org', port=443): Max retries exceeded with url: /api/query?search_query=%28all%3Amulti-object+tracking+memory+assignment+long-term%29+AND+submittedDate%3A%5B202401010000+TO+202612312359%5D&sortBy=relevance&sortOrder=descending&max_results=1 (Caused by NewConnectionError('<urllib3.connection.HTTPSConnection object at 0x1062792e0>: Failed to establish a new connection: [Errno 8] nodename nor servname provided, or not known'))
[dblp] Error on query 'multi-object tracking memory assignment long-term': HTTPSConnectionPool(host='dblp.org', port=443): Max retries exceeded with url: /search/publ/api?q=multi-object+tracking+memory+assignment+long-term&format=json&h=1&f=0 (Caused by NewConnectionError('<urllib3.connection.HTTPSConnection object at 0x106c071c0>: Failed to establish a new connection: [Errno 8] nodename nor servname provided, or not known'))
[open_alex] Error on query 'multi-object tracking memory assignment long-term': HTTPSConnectionPool(host='api.openalex.org', port=443): Max retries exceeded with url: /works?search.semantic=multi-object+tracking+memory+assignment+long-term&filter=publication_year%3A2024-2026&sort=relevance_score%3Adesc&page=1&per-page=1 (Caused by NewConnectionError('<urllib3.connection.HTTPSConnection object at 0x108c5c280>: Failed to establish a new connection: [Errno 8] nodename nor servname provided, or not known'))
[semantic_scholar] Error on query 'multi-object tracking memory assignment long-term': HTTPSConnectionPool(host='api.semanticscholar.org', port=443): Max retries exceeded with url: /graph/v1/paper/search?query=multi-object+tracking+memory+assignment+long-term&offset=0&limit=1&fields=title%2Cauthors%2Cyear%2Cabstract%2CcitationCount%2Curl%2Cvenue%2CpublicationDate%2CexternalIds&year=2024-2026 (Caused by NewConnectionError('<urllib3.connection.HTTPSConnection object at 0x10a1532e0>: Failed to establish a new connection: [Errno 8] nodename nor servname provided, or not known'))
[crossref] Error on query 'multi-object tracking memory assignment long-term': HTTPSConnectionPool(host='api.crossref.org', port=443): Max retries exceeded with url: /works?query=multi-object+tracking+memory+assignment+long-term&offset=0&rows=1&filter=from-pub-date%3A2024%2Cuntil-pub-date%3A2026&sort=relevance&order=desc (Caused by NewConnectionError('<urllib3.connection.HTTPSConnection object at 0x107f17280>: Failed to establish a new connection: [Errno 8] nodename nor servname provided, or not known'))
[dblp] Error on query 'multi-object tracking memory assignment long-term': Expecting value: line 1 column 1 (char 0)
[open_alex] HTTP 429; retrying in 300s (attempt 2/4)
[open_alex] HTTP 429; retrying in 14s (attempt 3/4)
[open_alex] HTTP 429; retrying in 300s (attempt 4/4)
[open_alex] Error on query 'multi-object tracking memory assignment long-term': ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
[semantic_scholar] HTTP 429; retrying in 3s (attempt 2/4)
[semantic_scholar] HTTP 429; retrying in 6s (attempt 3/4)
[semantic_scholar] HTTP 429; retrying in 12s (attempt 4/4)
[semantic_scholar] Error on query 'multi-object tracking memory assignment long-term': 429 Client Error:  for url: https://api.semanticscholar.org/graph/v1/paper/search?query=multi-object+tracking+memory+assignment+long-term&offset=0&limit=1&fields=title%2Cauthors%2Cyear%2Cabstract%2CcitationCount%2Curl%2Cvenue%2CpublicationDate%2CexternalIds&year=2024-2026

```
