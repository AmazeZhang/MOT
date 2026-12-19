# 项目进展日志

本日志用于 Git 审查和阶段交接。只记录已经执行并核验的工作；计划、工程 smoke 指标和正式研究结果必须明确区分。后续工作按时间追加，不覆盖失败记录。

## 2026-11-10：仓库、环境和数据准备

### 已完成

- 将仓库同步到 `ed98b38`，远程使用 `git@github.com:AmazeZhang/MOT.git`。
- 写入 GPU 安全规则：物理 GPU 0 永久保留给 Ubuntu 图形界面，项目任务只能显式选择物理 GPU 1–7。
- 建立 `mot-core`：Python 3.10、PyTorch 2.6.0+cu124、torchvision 0.21.0+cu124、NumPy 1.26.4、SciPy 1.13.1。
- 使用 `PYTHONNOUSERSITE=1` 隔离服务器已有的用户级 Python 包。
- 在物理 GPU 1 上通过矩阵反传、GRU 反传和 CUDA NMS 验收。
- 将 DanceTrack train/val 下载到 `/media/imc/data/mot-data`，固定数据 revision `a0ba42ac690c41e9850a20e76a0b9450a6fb6a47`。
- 三个 ZIP 完整性和 SHA256 检查通过；解压后 train 为 40 段/41,796 帧，val 为 25 段/25,508 帧。
- 数据结构、连续帧号、图像尺寸和 GT 基本约束检查通过，0 个错误。

### 验收与产物

- 本机环境摘要：`local/environment/setup-summary.md`（Git 忽略）。
- 可提交依赖锁：`configs/environments/locks/`，包含 `mot-core`、`mot-det`、`mot-eval` 的完整 `pip freeze` 快照。
- GPU 验收：`local/environment/gpu_smoke.json`（Git 忽略）。
- 可提交数据清单：`manifests/datasets/dancetrack.yaml`。
- 完整数据校验：`/media/imc/data/mot-data/manifests/dancetrack_validation.json`。

### 限制

- 本阶段只证明环境和数据可用，没有产生训练或方法效果结果。

## 2026-11-10：工程结构与 TrackEval

### 已完成

- 落地 `src/`、`scripts/`、`configs/`、`manifests/`、`tests/`、`third_party/` 和 `local/` 的职责边界。
- 固定官方 TrackEval commit `12c8791b303e0a0b50f753af204249e622d0281a`，建立独立 `mot-eval` 环境。
- 保存 NumPy 标量别名兼容补丁；补丁不改变指标公式。
- 修复该固定 commit 的 CLI 对 `SEQMAP_FILE`、`OUTPUT_FOLDER` 两个路径参数的列表解析问题。
- 建立完美跟踪、一次漏检、身份交换三个 MOTChallenge 格式人工例并加入自动测试。

### 验收与产物

- 自动测试：`1 passed`。
- 人工例结果：完美例 HOTA/AssA/IDF1 为 1；漏检例 HOTA/AssA 为 0.5；交换例 IDSW 为 2。
- TrackEval 来源与补丁：`manifests/upstreams/trackeval.yaml`、`manifests/upstreams/patches/`。
- 本机结果：`local/evaluation/trackeval_sanity.json`（Git 忽略）。

### 限制

- 人工例只验证指标与适配器行为，不代表真实跟踪性能。

## 2026-11-10：OC-SORT、检测环境和 50 帧闭环

### 已完成

- 核对 OC-SORT 历史，固定论文时代 commit `bb2f6867a41082558d95ab47a854a3918de7831b`，避开 2026 Python tracker 重构。
- 建立独立 `mot-det` 环境，未编译当前流程不需要的 YOLOX C++ COCO 扩展。
- 从作者 Hugging Face 仓库 revision `6487fc12a2fe13db44506592324cea83270f5812` 下载 DanceTrack YOLOX/ByteTrack 权重。
- 权重 SHA256 为 `b8d1afba08f801f3fe2cb122faf3fc9af6c7856405a0da94cf91cdd5eb9b3321`；894 个模型张量以 strict 模式加载，缺失/多余键均为 0。
- 在物理 GPU 1 上完成单帧 FP32 推理和 CUDA NMS。
- 对 `dancetrack0027` 第 1–50 帧完成图像→YOLOX→固定检测 CSV→OC-SORT→缓存重放→TrackEval 闭环。
- GPU 0 拒绝测试通过。

### 验收与产物

- 固定检测：333 个；tracker 输出：296 行。
- 缓存重放的帧号和轨迹 ID 完全一致；序列化框最大误差约 `5e-6`，小于登记容差 `1e-5`。
- 50 帧 GT 子集 TrackEval：HOTA 76.38、AssA 71.583、IDF1 82.78、MOTA 86.944、IDSW 3。
- 运行摘要：`/media/imc/data/mot-data/runs/g1_ocsort_smoke_dancetrack0027_f1-50_20261110/summary.json`。
- 可提交配置与 provenance：
  - `configs/environments/mot-det.yaml`
  - `manifests/upstreams/oc_sort.yaml`
  - `manifests/weights/dancetrack_bytetrack.yaml`
  - `manifests/detections/ocsort_yolox_dance_smoke50.yaml`
  - `scripts/run_ocsort_smoke.py`

### 限制

- 以上指标来自单个 train 序列的前 50 帧，只是工程 smoke test，不是论文基线或研究结果。
- Hugging Face 权重与 OC-SORT Google Drive 文件是否完全相同、权重训练范围是否只包含 train，尚未完成独立核验；在此之前正式 val 主张保持阻断。
- 全序列检测缓存、三次重复性和完整 train/val 基线尚未运行。

## 2026-11-10：完整单序列基线与重复性

### 已完成

- 使用物理 GPU 1 对 `dancetrack0027` 完整 403 帧执行 FP32 YOLOX 检测，生成不可覆盖的原图坐标检测缓存。
- 从固定缓存运行 OC-SORT；直接运行与首次缓存重放的帧号和轨迹 ID 一致，最大框差约 `2.60e-6`。
- 新增 CPU-only `scripts/replay_ocsort_cache.py`，验证缓存 schema、帧范围、重复 det ID、框尺寸和分数，并拒绝覆盖旧输出。
- 从同一个检测缓存独立重放 OC-SORT 三次；三份 tracker 文件逐字节一致。
- 使用完整 403 帧 GT 和固定 TrackEval 评测该序列。
- 新增空检测输入测试，确认论文版 OC-SORT 的 `None` 会跳过时间推进，而形状 `[0,5]` 的空数组会正常推进 `frame_count` 和轨迹年龄。
- 生成第 1、100、200、300、403 帧叠加图并人工抽查；GT、固定检测和 tracker 框没有整体偏移或重复缩放。
- 从 OC-SORT Model Zoo 的官方 Google Drive 下载 `ocsort_dance_model.pth.tar`，与 Hugging Face `bytetrack_model.pth.tar` 完成逐字节比较。

### 验收与产物

- 固定检测：3,431 个；空检测帧：0；tracker 输出：3,082 行。
- 检测缓存 SHA256：`81e29bdfbbae5255d3ac9628fba0ee1311f4d356a03be56a5c25e80172cc1564`。
- 三次独立重放共同输出 SHA256：`a9d82dbc5e53c4b03a0e57d78c88ee7d53a01e0ab8ec4daf135f4ba04d5022a1`。
- 完整序列 TrackEval：HOTA 68.453、DetA 81.052、AssA 57.916、IDF1 72.284、MOTA 88.273、IDSW 13。
- 空帧语义自动测试：`1 passed`；原始 baseline 重放显式使用 `upstream_none`，未来研究接口必须单列 `advance_empty`。
- 可视化目录：`/media/imc/data/mot-data/runs/g1_ocsort_baseline_dancetrack0027_full_20261110/artifacts/overlays/`。
- 官方 Google Drive 与 Hugging Face 权重均为 792,835,731 bytes，SHA256 同为 `b8d1afba08f801f3fe2cb122faf3fc9af6c7856405a0da94cf91cdd5eb9b3321`，`cmp` 逐字节一致，894 个模型张量全部相等。
- 运行摘要：`/media/imc/data/mot-data/runs/g1_ocsort_baseline_dancetrack0027_full_20261110/summary.json`。
- 可提交 provenance：`manifests/detections/ocsort_yolox_dance_dancetrack0027_full.yaml`。

### 限制

- 这是一个 train 序列的完整闭环验收，不代表 DanceTrack val 总体基线，更不是新方法结果。
- 该序列没有自然空检测帧；空帧差异已由合成单元测试确认，但尚未在真实序列事件中触发。
- 权重等价性已解决。官方训练说明支持“DanceTrack train set”，但 checkpoint 内没有嵌入数据 manifest；正式报告必须保留此 provenance 限制。

## 2026-11-10：完整 train 固定检测与 G1 基线

### 已完成

- 新增 `scripts/export_dancetrack_split.py`：模型只加载一次，每段重新初始化 tracker；缓存、tracker 和摘要逐段原子落盘，支持已完成段哈希验签后续跑，拒绝覆盖、残缺成品和遗留 `.partial`。
- 新增 `scripts/validate_ocsort_split_replay.py` 与 `scripts/write_dancetrack_seqmap.py`，分别负责全 split 的 CPU 固定缓存重放和确定性 seqmap 生成。
- 使用 `CUDA_VISIBLE_DEVICES=1` 在物理 GPU 1 上一次完成全部 40 段 train 推理；物理 GPU 0 未使用，运行后 GPU 1 已释放。
- 对 40 个序列逐一校验图像连续性和尺寸、缓存与 tracker SHA256、设备字段和总计数；没有残留 `.partial`。
- 使用固定缓存在 CPU 上重放 40 段 OC-SORT，并逐行比较直接输出与重放输出的帧号、ID 和重建 XYXY。
- 使用固定 TrackEval commit 对全部 40 段 train GT 做 HOTA、CLEAR 和 Identity 评测。
- 运行 `experiment-audit` 独立语义审计；reviewer 因账号 usage limit 未返回判断，已按规则记录为 `REVIEW_UNAVAILABLE`，没有由执行者自行替代为 PASS。

### 验收与产物

- 完整 train：40 段、41,796 帧、355,231 个固定检测、331,420 行 tracker 输出、0 个自然空检测帧。
- 检测核心推理共 1,241.67 秒；端到端墙钟 4,180.65 秒。设备记录统一为物理 GPU 1 / `CUDA_VISIBLE_DEVICES=1` / 进程内 `cuda:0`。
- `dancetrack0027` 回归：批量缓存与原单序列缓存逐字节相同；批量 tracker 与原直接输出逐字节相同。
- 正式缓存重放：40/40 段、331,420 行的帧号和 ID 完全一致；最大 XYXY 误差 `3.9e-5` 像素，小于固定容差 `1e-4`。
- 两次 `1e-5` 尝试在 `dancetrack0015` 停止，观察误差分别为 `1.4e-5`（XYWH）和 `1.5e-5`（重建 XYXY）；失败目录保留。全量 `1e-3` 探针只用于定界，不作为正式验收。
- train TrackEval 总体：HOTA 62.203、DetA 85.665、AssA 45.212、IDF1 61.779、MOTA 93.945、IDSW 1,796。
- 低 HOTA/AssA 重点序列为 `dancetrack0044`、`dancetrack0012`、`dancetrack0037`；最高 IDSW 序列前三为 `dancetrack0044`、`dancetrack0020`、`dancetrack0012`。
- 主运行：`/media/imc/data/mot-data/runs/g1_ocsort_train_baseline_20261110/`。
- 正式重放：`/media/imc/data/mot-data/runs/g1_ocsort_train_replay_validation_1e-4_20261110/`。
- 可提交 provenance：`manifests/detections/ocsort_yolox_dance_train.yaml`。
- 可提交轻量证据：`reports/baselines/g1_ocsort_train_20261110/`，包含官方总体摘要、精简逐序列指标、缓存/tracker 哈希索引和重放验收索引。
- 审计状态：`EXPERIMENT_AUDIT.md`、`EXPERIMENT_AUDIT.json`；独立语义 verdict 不可用，确定性文件/哈希/范围检查已完成。
- 验证命令：新脚本 `py_compile` 通过；`tests/test_ocsort_empty_frame_semantics.py` 为 `1 passed`；`PYTHONPATH=src tests/test_trackeval_sanity.py` 为 `1 passed`；YAML/主 JSON 解析和 `git diff --check` 通过。

### 限制

- 这些是完整 **train** 基线诊断，不是 val 指标、泛化结果或新方法提升。
- 当前只有一个确定性 detector/tracker 配置，没有随机种子研究；高 DetA、低 AssA 只支持“关联是主要诊断方向”，不证明任何待实现方法有效。
- `1e-4` 是原图像素 XYXY 的重放数值容差；正式结果的帧号和 ID 是精确一致，不应把容差描述为身份层面的近似。
- 独立 `experiment-audit` reviewer 因 usage limit 不可用，完整性接受状态保持 unavailable；不得表述为独立审计 PASS。
- checkpoint 没有内嵌训练数据 manifest，仍需保留上游 provenance 限制。

## 2026-11-11：冻结的一次性 val G1 基线

### 已完成

- 在查看 val 指标前写入 `configs/baselines/ocsort_dancetrack_g1.yaml` 和 `manifests/protocols/g1_dancetrack_val_freeze_20261111.yaml`，冻结权重、FP32 非融合检测、输入尺寸、检测/NMS、OC-SORT、空帧语义、TrackEval 和一次性查看规则。
- 冻结时配置 SHA256 为 `d967afa287e783b2004f6e313f76148f56ebd433b98b2a28dc5744099ef2b768`，协议 SHA256 为 `21c2336a409d61816ce5c821a4c9b10a4d104493b62db7a78c926f9d3ba0957b`；结果导出后复核未变化。
- 使用物理 GPU 1 一次完成 25 段 val 固定检测和直接 OC-SORT；没有工程失败、重试或结果后调参。物理 GPU 0 未使用，运行后 GPU 1 已释放。
- 对全部缓存、tracker、段摘要及其 SHA256 做完整审计；随后在 CPU 上从固定缓存独立重放并比较每一行帧号、ID 和原图 XYXY。
- 使用冻结的 TrackEval commit 和配置只运行一次完整 val 指标评测。
- 对照固定 OC-SORT 源码中的 `GET_STARTED.md`、`MODEL_ZOO.md` 和默认参数：tracker 默认参数一致，指标落在官方记录范围；同时保留运行精度/融合路径不同的限制。

### 验收与产物

- 完整 val：25 段、25,508 帧、238,084 个固定检测、202,711 行 tracker 输出、0 个自然空检测帧。
- 检测核心推理共 758.85 秒；整段墙钟 2,760.03 秒。设备记录统一为物理 GPU 1 / `CUDA_VISIBLE_DEVICES=1` / 进程内 `cuda:0`。
- 产物审计为 25/25 缓存、tracker 和段摘要全部存在且哈希匹配，无 `.partial`；缓存共 16,582,629 bytes，tracker 共 12,682,155 bytes。
- CPU 重放为 25/25 段、202,711 行帧号和 ID 精确一致；最大 XYXY 误差 `3.2e-5` 像素，小于冻结的 `1e-4` 容差。
- val TrackEval 总体：HOTA 52.059、DetA 77.400、AssA 35.130、IDF1 51.623、MOTA 87.265、IDSW 1,936。
- 上游文档给出的 HOTA 范围为 52.1--52.6，Model Zoo 为 HOTA 52.1、IDF1 51.6、AssA 35.3、MOTA 87.3、DetA 77.2；本次结果按展示精度复现该范围。上游命令示例使用 FP16+fuse，本次冻结运行使用 FP32+unfused，因此不能声称命令路径或输出逐比特相同。
- 主运行：`/media/imc/data/mot-data/runs/g1_ocsort_val_baseline_20261111/`；正式重放：`/media/imc/data/mot-data/runs/g1_ocsort_val_replay_validation_1e-4_20261111/`。
- 可提交 provenance：`manifests/detections/ocsort_yolox_dance_val.yaml`；可提交轻量证据：`reports/baselines/g1_ocsort_val_20261111/`。
- 验证结果：全部项目 YAML 可解析；4 个 val 主证据哈希、2 个冻结哈希、25 段产物索引、25 段重放索引和 26 行逐段/总体指标投影交叉检查通过；相关脚本 `py_compile`、`git diff --check` 通过；两项既有 pytest 各为 `1 passed`。

### 限制

- 这是冻结配置下的 G1 验证参考基线，不是新方法结果，也不证明 Flow Matching 或任何候选预测器有效。
- 当前只有一个确定性 detector/tracker 配置，不是随机种子研究，也不能支持 DanceTrack val 之外的鲁棒性主张。
- 逐序列 val 指标只为透明报告，不得用于方法、超参数或序列特定规则选择；后续失败归因和设计选择必须先在 train 内完成。
- checkpoint 没有嵌入训练数据 manifest；虽然权重与上游官方文件逐字节相同，正式报告仍需保留 provenance 限制。
- 独立语义审计此前因 reviewer usage limit 为 `REVIEW_UNAVAILABLE`；确定性哈希、范围与重放检查通过不等于独立审计 PASS。

## 2026-11-11：G2 train-only 检测缺失恢复事件提取

### 已完成

- 在派生统计前冻结 `manifests/protocols/g2_train_failure_attribution_20261111.yaml`，SHA256 为 `a825161d9800180559012b2b2cee5117e744e8d2aac31d1e2739d01a7dee6645`；只选用 G1 train 已登记的 `0012`、`0020`、`0037`、`0044`，未读取 val 做阈值或样本选择。
- 新增 `src/mot_research/analysis/failure_events.py` 和 `scripts/analyze_g2_failure_events.py`，提取同一 GT 连续有标注、检测一对一匹配短时不可用、随后重新匹配的有界事件；端点 tracker ID 分为身份改变、身份保持对照和无法判定。
- 检测候选固定为分数严格大于 0.6，GT--检测及 GT--tracker 的诊断匹配阈值固定为 IoU 0.5，缺失长度固定为 1--30 帧；这些事件不是官方 TrackEval IDSW 事件标签。
- 使用种子 20261111 从身份改变与身份保持事件各抽 20 个；不足时保留全部的规则已预先冻结，本次两层均无短缺。
- 新增 `scripts/render_g2_event_overlays.py`，为 40 个抽样事件生成同一裁剪区域的缺失前、缺失段首尾和重新出现后审阅图，并记录逐图 SHA256。
- 全阶段设置 `CUDA_VISIBLE_DEVICES=`，只用 CPU；物理 GPU 0 未使用。

### 验收与产物

- 四段共提取 797 个有界事件：身份改变 53、身份保持 112、端点无法判定 632。已判定端点中的身份改变比例为 53/165（32.1%），但这是刻意选择的困难 train 序列，不是总体失败率。
- 分段事件数：`0012` 为 168、`0020` 为 334、`0037` 为 89、`0044` 为 206；对应身份改变数分别为 16、12、10、15。
- 身份改变组的缺失长度中位数为 2 帧，身份保持组为 1 帧；这里只是描述统计，事件来自相同视频和身份，不能作为独立样本推断。
- 邻居框重叠代理在身份改变/保持组均为 100%；历史 ID 污染代理分别为 96.2%/89.3%。它们在两组都高度常见，不能据此声称是失败原因。
- 40 张审阅图均生成并哈希；4 张先用于渲染/坐标抽查，随后 40 张全部由 Codex 逐图审阅并记录可见性、候选类型、端点身份观测、画面模式和置信度。该记录不是人类专家标注，也不是因果真值。
- 事件审计通过：797 个 event ID 唯一，时序与缺失长度约束成立；20+20 样本可由冻结种子重建；4 段 GT、检测和 tracker 源文件哈希匹配，检测/tracker 哈希与 G1 train 凭证一致。
- 首轮合成测试为 `3 passed`；后续候选竞争用例加入后为 `4 passed`。分析和渲染脚本 `py_compile` 通过。分析环境为 `mot-eval`，渲染环境为已验收的 `mot-det`（OpenCV 4.10.0、SciPy 1.13.1）。
- 原始运行：`/media/imc/data/mot-data/runs/g2_train_failure_attribution_20261111/`；可提交轻量凭证：`reports/diagnostics/g2_train_failure_attribution_20261111/`。

### 限制

- “无一对一匹配检测”不等于原始候选池完全没有框；拥挤时可能是候选竞争。报告保留原始最佳 IoU，后续必须单列候选缺失与匹配竞争。
- 框重叠仅是公开几何代理，不是真实遮挡标注；代理共现不能建立因果关系。
- 632 个事件因一个或两个端点没有 tracker 匹配而无法判定，不能从主对照中静默删除；它们已完整计数并保留在数据盘。
- 这是 train-only 探索性诊断，未改变 tracker，也没有产生新方法、性能提升或 val 结论。

## 2026-11-11：G2 候选竞争分解与固定样本视觉审阅

### 已完成

- 在逐帧分解前冻结 `manifests/protocols/g2_candidate_contention_addendum_20261111.yaml`，SHA256 为 `193caf3552f33d9399ee3721e7c02cec3d9770b060365541fc39e445f698e867`；它引用父事件哈希并明确是事后探索性补充，不回改父协议。
- 新增 `scripts/analyze_g2_candidate_contention.py`，对每个父事件缺失帧重新执行相同的一对一匹配，并强制断言目标仍未匹配。
- 若没有 score > 0.6 且目标 IoU≥0.5 的原始候选，记为 `no_raw_candidate`；若存在候选但一对一分配后目标未匹配，记为 `candidate_contention`。
- 逐图审阅固定的 20 个身份改变和 20 个身份保持样本；`manual_review.csv` 明确记录 reviewer 为 Codex，并保留 5 个低置信度失败片段和 4 个低置信度对照片段。

### 验收与结果

- 797 个事件全部保留：385 个 `contention_only`、305 个 `absence_only`、107 个 `mixed`；共 2,367 个缺失帧，其中候选竞争 1,291 帧，原始候选缺失 1,076 帧。
- 身份改变事件中 45/53（84.9%）包含候选竞争；身份保持对照中 97/112（86.6%）包含候选竞争。两组都高度常见，候选竞争的存在不能单独解释身份改变。
- 固定 20+20 样本中，身份改变为 12 contention-only、4 mixed、4 absence-only；身份保持为 17 contention-only、3 absence-only。抽样没有 mixed 对照，但这是冻结抽样的结果，不能事后补选。
- Codex 视觉审阅中，失败/对照的目标可见性分别为：clear 4/4、partial 11/14、not-visually-resolvable 5/2。样本按 outcome 分层且来自 4 个困难视频，不能据此估计总体比例或统计显著性。
- 两组都以密集重叠、相似外观交叉、快速姿态变化或龙道具遮挡为主，没有出现可作为单一失败原因的清晰视觉分界。
- 分解审计通过：797 个父 event ID 一一对应，2,367 个逐帧分类与缺失长度总和一致，协议/父事件/GT/检测哈希匹配；运行全程 CPU，未使用物理 GPU 0。
- 原始运行：`/media/imc/data/mot-data/runs/g2_candidate_contention_20261111/`；轻量凭证：`reports/diagnostics/g2_candidate_contention_20261111/`。

### 限制

- 候选竞争是使用 GT 的诊断分类，线上 tracker 不知道候选属于哪个 GT；存在 IoU≥0.5 候选不等于检测身份正确或实际可关联。
- Codex 视觉审阅不是人类专家标注；`primary_visual_pattern` 只描述画面现象，不是遮挡、检测或运动的因果标签。
- 20+20 抽样为了对照而按 outcome 分层，不能用于估计真实事件发生率；同一视频和身份内的事件也不是独立样本。
- 结果继续反对直接跳到 Flow Matching：当前失败与成功都受到候选竞争和密集交互影响，尚未隔离纯运动预测的可改善空间。

## 下一步

## 2026-11-11：G2 D2 当前 GT 位置首轮关联反事实

### 已完成

- 初版协议 `g2_d2_gt_position_first_association_20261111.yaml` 在结果产生前冻结，但错误要求 CPU replay tracker 文本逐字节等同 GPU 直接输出。
- 前两次启动均未产生 D2 结果：第一次因误用不含 `filterpy` 的 `mot-eval` 环境停止；第二次在 `dancetrack0012` 后因初版过严验收停止，`.partial` 均自动删除。
- 未修改初版协议，新增替代协议 `g2_d2_gt_position_first_association_v2_20261111.yaml`，SHA256 为 `4f193c6ae3f3049a48c7a5ac4fec7a725a82dba1dc50f6092f1a0409d9776923`。唯一协议修正是沿用 G1 已接受的帧号/ID 精确一致、原图 XYXY 误差≤`1e-4`；D2 反事实定义和阈值未改。
- 新增 `src/mot_research/analysis/d2_first_association.py` 与 `scripts/analyze_g2_d2_first_association.py`，旁路捕获 OC-SORT 首轮关联输入/输出。
- 对每个已判定事件独立复制同一基线帧状态，只把缺失前原 track 的预测 XYXY 替换为当前 GT XYXY；检测池、分数、其他 track、速度/方向代价、Hungarian、阈值、二次匹配和生命周期均不变，oracle 结果不写回。

### 验收与结果

- 165 个已判定父事件全部适用：目标正检测存在，且缺失前原 track 在重新出现帧仍存活；632 个 unresolved 父事件按冻结协议不进入 D2。
- 四段 CPU 基线重放的帧号和 track ID 全部精确一致，最大 XYXY 误差 `8.0e-6`，小于 `1e-4`；对应 reference tracker 哈希与 G1 train 凭证一致。
- 所有事件中，基线首轮正匹配为 112/165，GT 位置 oracle 为 132/165；新增可恢复 22，受损 2。这里只是独立首轮关联计数，不是净跟踪性能。
- 53 个身份改变事件：基线正匹配 1，oracle 正匹配 23，22 个新增可恢复（41.5%），30 个仍未恢复。
- 112 个身份保持对照：基线正匹配 111，oracle 正匹配 109；2 个原本正确的事件被 oracle 全局分配破坏，另有 1 个基线/Oracle 均未正匹配。
- 22 个可恢复失败按候选类型为 contention-only 15、mixed 4、absence-only 3；它们的缺失长度中位数为 2 帧。
- 30 个 oracle 未恢复失败中，正检测全部被其他 track 占用；原 track 24 次未匹配、6 次匹配错误检测，且 25/30 的全局匹配对集合没有因理想位置框改变。
- 这表明完美当前位置对部分事件有明显首轮关联空间，但多数剩余失败已受历史身份和全局竞争约束，不能仅靠更强单轨运动预测解决。
- 原始运行：`/media/imc/data/mot-data/runs/g2_d2_first_association_v2_20261111/`；轻量凭证：`reports/diagnostics/g2_d2_first_association_v2_20261111/`。

### 限制

- GT 当前框是推理时不可用的特权信息；D2 只估计机制空间，不是方法。
- oracle 决策不写回，未测量后续轨迹状态、ID 恢复持续时间或 TrackEval 指标；不得把 22 个事件写成 22 个闭环修复。
- 保留了基线速度方向项和全局 Hungarian，因此两个成功事件被破坏；这是隔离“只改位置框”的真实副作用，不应事后删除。
- 没有同时做 D1 历史修正或 D3 检测位置修正，也没有读取 val。

## 下一步

1. 优先冻结并实现 D1 历史对应诊断：针对 D2 未恢复的 30 个失败，确认正检测被哪个 GT/track 占用，并只纠正用于关联的历史身份对应，不改检测坐标或生命周期。
2. D1 需要同时报告对 112 个成功对照的副作用；不能只在失败事件上运行或只保留改善案例。
3. 随后独立实现 D3：只替换已有一对一正检测的坐标为 GT 框，保持检测数量、分数和身份缺失不变，以分离观测定位误差。
4. 当前证据支持先做一个最小确定性运动接口，但不支持直接上 Flow Matching：D2 仅覆盖 41.5% 的失败首轮关联空间，且多数未恢复事件属于其他 track 抢占正检测。

## 2026-11-11：D2 结果到主张审查门

### 已完成

- 在继续 D1/D3 前执行 `result-to-claim` 审查，并将结果写入 `CLAIMS_FROM_RESULTS.md` 与 `findings.md`。
- 新鲜 GPT-5.6-Sol reviewer 给出 `partial`、中等置信度判断；由于是同模型家族，接受状态仅为 provisional，不等同独立审稿通过。
- 本地 trace 位于 `.aris/traces/result-to-claim/2026-11-11_run01/`，包含请求、原始响应、reviewer 元数据和事件记录；`.aris/` 按设计不提交 Git。
- 项目既有的文件哈希、范围、重放和计数交叉检查通过；通用 canonical evidence checker 未能定位，已明确记录为 `tool_unresolved`，没有用项目自检替代语义审查。

### 结论与约束

- 当前只支持有边界的陈述：D2 在冻结的困难 train 事件中暴露 22/53 的当前位置首轮关联空间，但 30/53 仍被历史/全局竞争约束，并对 2/112 成功对照产生副作用。
- 当前不支持 learned uncertainty、Flow Matching、可部署恢复、闭环身份恢复或 HOTA/AssA/IDF1 改善。
- 审查路线为补充实验：先做相同事件/对照上的 D1、D3 和竞争 track 成本/间隔分解；随后才决定是否进入确定性、Gaussian、MDN，再决定是否值得做 Flow Matching。

## 2026-11-11：G2 D1 历史对应诊断与完整性审计

### 已完成

- 在任何 D1 结果产生前冻结 v1 协议 `g2_d1_history_correspondence_20261111.yaml`，SHA256 为 `9ec265b63d80b9140c2de3cf378094dad71bacdc677420a220ff783dbe3870a1`。
- v1 保持基线配对不变，只按过去 30 帧最近 GT 映射观测重标接收正检测的 track。结果为失败组新增正确 0/53、成功对照被语义指标判坏 92/112。
- 一致性审计发现，这 92 个对照的 owner 全部来自 `after_frame-1` 的 gap 内污染观测；v1 把污染观测反当成 track 真身份，方向与预期相反。因此完整保留 v1 运行并标为 failed operationalization，不将其解释为历史污染因果证据。
- 查看 v1 控制失败后，单独冻结探索性替代协议 `g2_d1_clean_gap_history_v2_20261111.yaml`，SHA256 为 `a3cd7c82c47cc7dd30b0199f7c0fea5dd6e2a8a613282ab2b84ef8ccc266fcca`；协议明确记录事后设计，不伪装成独立预注册确认。
- v2 在 `before_frame` 基线更新后复制目标 track；gap 每帧使用相同 Kalman `predict` 后 `update(None)`，阻止任何 gap 检测写入副本；在 `after_frame` 只替换该目标的预测框、速度和 previous observation，检测池、其他 track、求解器、阈值和基线状态不变，结果不写回。
- 两次正式运行均显式设置空 `CUDA_VISIBLE_DEVICES`。现场快照显示物理 GPU0 为 413 MiB/0%，GPU1--7 均为 18 MiB/0%；但 raw summary 未保存运行时环境，因此只能把原始设备声明视为命令/现场记录，不能说已由结果文件独立认证。

### v2 验收与结果

- 165/165 事件适用；四段 replay 帧号/track ID 精确一致，最大 XYXY 误差 `8.0e-6`，低于冻结 `1e-4`。
- 124/165 个事件的目标 track 在 gap 内收到至少一次检测更新；104/165 至少一次更新的一对一 GT owner 为其他身份。总共移除 242 次更新，其中 212 次映射到其他 GT、30 次无法映射。
- 53 个身份改变事件：基线首轮正匹配 1，v2 仍为 1；新增正确 0、受损 0。严格表述应为“新增首轮正确 0/53”，不是所有 53 个都从错误变正确失败。
- 112 个身份保持对照：基线首轮正匹配 111，v2 为 105；1 个新增正确、7 个被破坏。
- D2 仍未恢复的 30 个失败，v2 新增恢复 0；但其中只有 9 个存在可清除的目标 gap 更新，21 个没有受到非零历史干预。
- 只有 12/53 个失败存在目标 gap 更新，41/53 的 clean 与 baseline 预测完全相同；全局首轮配对在失败组仅改变 2/53，在对照组改变 8/112。
- 锚点审计：165 个 `before_frame` tracker 端点全部满足冻结父匹配；164 个 tracker 观测与目标正检测 IoU≥0.99。`dancetrack0012:gt4:f106-108` 的最近观测映射到 GT9，与 GT4 正检测 IoU 为 0.616；按协议保留，且配对变化为 0、既不恢复也不受损。
- 原始运行：`/media/imc/data/mot-data/runs/g2_d1_history_correspondence_20261111/` 与 `/media/imc/data/mot-data/runs/g2_d1_clean_gap_history_v2_20261111/`；轻量凭证位于同名 `reports/diagnostics/` 目录。

### 完整性审计

- 新鲜 reviewer 对全部源文件和原始表执行对抗式审查，并独立 CPU 内存重放：重建 797 个父事件与 contention 分类、165 个 D1 事件，通过 3,795 个 v1 字段比较和 2,640 个 v2 字段比较；检查 48,726 行 replay，所有帧/ID 精确一致。
- Verdict 为 `WARN`，same-family/provisional。未发现假 GT、自归一化活动指标、幽灵结果、数字不符、静默删样本或隐藏负效应。
- WARN 原因：v2 是看过 v1 后的探索性替代；“清理历史”仅指抑制目标 gap 更新，覆盖不足以支持一般历史因果结论；一个锚点身份不干净；原始运行元数据不完整。
- 冻结 v2 协议还承诺报告关联总分 margin，但当前 CSV 只有 IoU、像素变化和配对变化。这是明确的协议/输出偏差；原协议和原运行保持不变，后续只能以单列 addendum 补充。

### 限制与下一步

- D1 v2 只说明窄的 gap-update 抑制没有修复所选失败；不能声称历史无关，也不能把对照受损写成闭环轨迹受损。
- 先补 D1 总关联分 margin addendum，并在后续运行中保存命令、设备、源码与 `seqinfo.ini` 哈希。
- 然后冻结并执行 D3：只替换已有目标正检测的坐标为 GT 框，保持数量、分数和身份缺失不变。
- D3 完成前不进入 learned predictor；即使进入，也先做确定性、Gaussian、MDN，再依据闭环证据决定是否实现 Flow Matching。

## 2026-11-11：D1 总关联分 margin addendum

### 已完成

- 为补齐 D1 v2 冻结协议承诺但原 CSV 漏记的总关联分，单独冻结 `g2_d1_score_margin_addendum_20261111.yaml`，SHA256 为 `ca0a778d82a67e6d1eaceba7e6f97d230072148e20e6d95bec8494c0296ead71`。该 addendum 不修改父协议、父运行或事件集合。
- 新增 `scripts/analyze_g2_d1_score_margin_addendum.py`，独立重放相同 165 个事件，并逐事件断言父 D1 的匹配、IoU、预测变化、正检测 owner、恢复/受损和配对变化全部一致。
- 记录上游 OC-SORT 活动首轮分数 `IoU + detection-score-weighted velocity-direction consistency`，不归一化；同时记录最终 `IoU≥0.3` 接受、快捷路径 `IoU>0.3`、最佳其他 track 和最佳 eligible 竞争 margin。
- 新运行保存完整 argv、Python/NumPy、空 `CUDA_VISIBLE_DEVICES`、OC-SORT commit，以及脚本、helper、上游源码、四段 `seqinfo.ini`、GT、检测、baseline、父结果和协议哈希。

### 验收与结果

- 165/165 父事件精确复现；四段 baseline replay 帧号/ID 精确一致，最大 XYXY 误差 `7.85e-6`，低于 `1e-4`。
- 165 个事件帧在 baseline/clean 两侧均没有触发一对一 IoU 快捷路径，全部进入全局 Hungarian 分数路径。
- 53 个身份改变事件：目标总分提高 11、相同 41、降低 1；获得门控 3、丢失门控 0；配对集合改变 2，但新增首轮正确仍为 0。
- 53/53 失败事件的正检测都有至少一个 IoU-eligible 竞争 track。clean 后 52/53 的目标分数仍低于最佳 eligible 竞争者；唯一正 margin 是原本就首轮正确的事件。
- D2 未恢复的 30 个事件：目标分数提高 9、相同 21；3 个获得门控、2 个改变配对集合，但 30/30 相对最佳 eligible 竞争者的 clean margin 仍为负，中位数 `-0.2871`，范围 `[-0.6387, -0.0421]`。
- 112 个成功对照：分数提高 31、降低 81，1 个丢失门控。这是局部分数描述，不是闭环轨迹损害。
- 原始运行：`/media/imc/data/mot-data/runs/g2_d1_score_margin_addendum_20261111/`；轻量凭证：`reports/diagnostics/g2_d1_score_margin_addendum_20261111/`。
- 运行时 `CUDA_VISIBLE_DEVICES` 已在原始 `runtime.json` 记录为空；结束后物理 GPU0 仍为 413 MiB/0%，GPU1--7 为 18 MiB/0%。

### 独立完整性审计

- 新鲜 same-family reviewer verdict 为 provisional `WARN`，WARN 仅来自继承的 train-only、四困难序列、事后探索性范围；实现、数字、lineage、哈希和 replay 检查全部通过。
- reviewer 独立重放比较 5,610 个父字段和 5,610 个 addendum 字段，所有数值差异为 0；捕获 324 个上游 Hungarian 矩阵、151,784 个元素，addendum 原始分数与求解器负代价逐元素 bitwise 相等。
- 轻量 `outcome_summary.csv` 的每一格、四段 48,726 行 tracker replay、所有输入/源码/seqinfo 哈希均复核通过；没有假 GT、自归一化、幽灵指标、漏事件或事后筛选。

### 解释边界与下一步

- margin 结果与强分数竞争一致，但不能说竞争因果决定失败；Hungarian 优化全局矩阵，且有两个成功对照在目标 pairwise margin 为负时仍正确分配。
- D2 未恢复事件中仍只有 9/30 受到非零 D1 干预；addendum 关闭的是测量缺口，不会把 D1 升级为确认性或闭环证据。
- D1 现阶段交付闭合。下一步冻结 D3 检测坐标修正协议，继续使用相同 165 个事件和成功对照。

## 2026-11-12：G2 D3 已有检测坐标修正

### 已完成

- 在任何 D3 结果产生前冻结 `g2_d3_gt_detection_coordinate_20261111.yaml`，SHA256 为 `b68621e82337abc9c2663c44d06a5edf1d98487fa19533c5337d9651f08567fb`。
- 新增 `src/mot_research/analysis/d3_detection_coordinate.py` 和 `scripts/analyze_g2_d3_detection_coordinate.py`。每个事件独立复制当前首轮检测矩阵，只把已有 target-positive detection 的 XYXY 换成当前目标 GT；ID、分数、数量、顺序、其他检测和所有 tracker 输入保持不变。
- D3 决策不写回；同时保存 raw IoU+方向总分、门控、最佳 eligible 竞争者 margin、快捷路径、全局配对变化、完整 argv/环境和输入/源码/seqinfo 哈希。
- 使用空 `CUDA_VISIBLE_DEVICES` 在 CPU 上完成；raw `runtime.json` 记录为空。结束后物理 GPU0 为 413 MiB/0%，GPU1--7 为 18 MiB/0%。

### 验收与结果

- 165/165 事件适用；四段 baseline replay 帧号/ID 精确一致，最大 XYXY 误差 `7.85e-6`，低于 `1e-4`。
- 53 个身份改变事件：基线首轮正匹配 1，D3 为 15；新增正确 14、受损 0。目标分数提高 34、降低 19；门控新增 2、丢失 1；17 个事件改变全局配对集合。
- 112 个成功对照：基线首轮正匹配 111，D3 为 105；新增正确 1、受损 7。完美目标检测坐标仍可能通过全局分配产生副作用。
- D2 未恢复的 30 个失败中，D3 新增正确 9；对应分数提高 22、降低 8，12 个改变全局配对集合。
- D2 新增正确 22、D3 新增正确 14，交集 5，D2-only 17、D3-only 9，并集 31。其余 22 是“二者都没有新增正确”：其中 21 个在二者后仍首轮错误，1 个原本就首轮正确。
- 165 个 baseline/D3 事件均未触发一对一 IoU 快捷路径，全部进入全局 Hungarian 路径。
- 原始运行：`/media/imc/data/mot-data/runs/g2_d3_gt_detection_coordinate_20261112/`；轻量凭证：`reports/diagnostics/g2_d3_gt_detection_coordinate_20261112/`。

### 完整性审计

- 新鲜 same-family reviewer verdict 为 provisional `WARN`；WARN 来自四个预选 train 视频和解释边界，非数字或实现错误。
- 独立核验 165 次替换均只改变一个检测的 XYXY；检测分数/顺序/其他行、序列化 tracker 状态和全部原始关联输入逐字节不变。
- 6,435 个原始 CSV 单元格差异为 0；324 个活动求解矩阵、48,726 行 baseline replay 和 40 项 provenance/hash 检查通过；四段 GT 与归档 zip 成员逐字节一致。
- 原运行没有记录实际选择的 assignment backend 或 `lap` 版本；审计环境为 `lap 0.5.12`，不能反推原运行版本。后续运行必须补记。
- D2/D3 只能称为不相同的独立首轮 headroom，不得称为互补因果机制；31/53 只是 separate-counterfactual 集合并集。

## 2026-11-12：D1/D2/D3 结果到主张门

### Verdict

- 新鲜 `result-to-claim` reviewer 判定：对“运动/分布不足是主导可行动原因”这一预期主张为 `no`，置信度 medium；这是未建立 dominance，不是证明假设为假。
- 最强可辩护结果仅为：四个预选 DanceTrack train 视频的 165 个 resolved 自然 gap 事件上，D2/D3 分别提供 22/14 个新增首轮正确，交集 5；D1 窄 gap-update 抑制新增 0，但只实际干预 12/53 个失败。
- C4 保持 `NOT_SUPPORTED_BY_PROVENANCE`；learned uncertainty、闭环恢复、HOTA/AssA/IDF1 和一般化均无支持。

### 路由与停止条件

- 最小确定性 motion interface：有条件 GO，仅作为 B1 等价后的小规模 P1 工程探索。
- Gaussian：HOLD，等 P1 的自然闭环结果可信后再做同编码器对照。
- MDN 与 Flow Matching：当前 NO-GO，不得因 oracle headroom 直接启动。
- 下一步先对 21 个 D2/D3 后仍首轮错误事件冻结两个窄诊断：方向代价消融，以及真正同时注入 D2+D3 的组合反事实；它们必须与当前 separate-counterfactual 并集分开报告。
- 随后冻结 train/dev 视频划分并完成 B0/B1 等价，再在完整自然 dev 视频上测固定检测、官方指标、恢复持续性、对照副作用和延迟；同时保留简单 observation/association comparator。
- 若确定性预测只改善误差/oracle 而不改善真实选择或闭环身份稳定，停止扩大运动模型；若简单观测/关联对照解释收益，转向该机制。
- Gaussian/MDN 只改善 best-of-K 或预测分数而不改善闭环时，不得升级分布建模主张；FM 在相同预算/延迟下不优于 MDN 时，放弃 FM 作为核心贡献。

### 审查状态

- D1、D1 addendum、D3 均有 same-family provisional `WARN` 完整性审查和确定性独立重放；早期 D2/G2 语义完整性接受仍 unavailable。
- generic `evidence_check.py` 仍无法解析；项目专用哈希/重放检查不能替代该 generic precheck。
- result-to-claim 本身为 same-family/provisional，trace 保存在本地 `.aris/`。

## 2026-11-12：G2 最终诊断 D4/D5

### 已完成

- 在任何结果产生前分别冻结 D4 方向代价消融和 D5 同时 D2+D3 协议，SHA256 为 `ab329426deffcefcb50d38803fc78481cb03402194650041d04d34d8955dad7b` 与 `e47a740857929815e01bdc9a3af66b4ba4cb79d52cd138af5d72ccb747adf6fd`。
- 新增 `scripts/analyze_g2_final_counterfactual.py`。D4 只把首轮方向权重从 0.2 设为 0；D5 同时把 intended track 与已有 positive detection 的 XYXY 设为当前 target GT。两个作业独立、原子落盘，失败会保留独立 `.failed/failure.json`，互不删除结果。
- 两项使用空 `CUDA_VISIBLE_DEVICES` 并行执行，未暴露任何 CUDA 设备；物理 GPU0 结束后仍为 413 MiB/0%，GPU1--7 均为 18 MiB/0%。

### 验收与结果

- 两项均覆盖 165/165 事件与预注册的 21 个 baseline/D2/D3 均负失败；四段 baseline replay 帧号/ID 精确一致，最大 XYXY 误差 `7.85e-6`，低于 `1e-4`。
- D4：53 个失败中新增正确 0、破坏 0；112 个成功对照中新增正确 0、破坏 3。21 个焦点失败新增正确 0。该结果只否定“全局去掉方向项即可修复”的窄操作，不证明方向或历史无关。
- D5：53 个失败从 1 个正匹配变为 53 个，新增正确为 52；112 个对照新增正确 1、破坏 0；21 个焦点失败全部变为正匹配。
- D5 的 intended pair IoU 对全部 165 个事件都是按定义构造出的 1。它只证明在把已知正确 pair 两侧设为同一 GT 框后，保留的方向项与全局分配没有阻止该 pair；不得表述为可实现恢复上界、D2/D3 因果协同或模型收益。
- 原始运行：`/media/imc/data/mot-data/runs/g2_d4_direction_cost_ablation_20261112/` 与 `/media/imc/data/mot-data/runs/g2_d5_joint_d2_d3_20261112/`；轻量凭证在对应 `reports/diagnostics/` 目录。
- 运行明确记录 `lap.lapjv 0.5.12`、NumPy 1.26.4、SciPy 1.13.0、空 CUDA 可见性和 OC-SORT commit。相关 8 个事件分析测试通过；全仓组合测试另有两个既有环境失败：`mot-eval` 缺 `filterpy`，且直接运行未加载 TrackEval NumPy 兼容层。这两项不冒充本轮通过。

### 完整性审计与限制

- 新鲜 GPT-6.1-Sol ultra same-family reviewer 给出 provisional `WARN`；实现、数值和重放通过，WARN 来自四个预选 train 视频、632 个 unresolved 父事件未进入、D5 构造优势和冻结时间只能由可变 mtime/自记录时间相符而不能独立证明。
- reviewer 独立复现 D4/D5 全部 15,180 个 CSV 单元、489 个求解矩阵/231,063 个元素、48,726 行 baseline replay、797 个父事件、contention 输出和 52 项输入哈希；最大数值差为 0。
- G2 计划中的最终窄诊断至此关闭。它没有改变 C4 dominance verdict=`no`，也不授权直接开始 Gaussian、MDN 或 Flow Matching。

### 精确下一步

1. 冻结视频级 train/dev 划分，把已检查的四个视频视为开发证据，不再用于无约束选择。
2. 建立 B0 原始 wrapper 与 B1 研究接口，并证明关闭研究功能时逐帧/逐 ID 等价。
3. 从一开始加入 GPU1--7 异步作业结构、GPU0 硬拒绝、独立状态/日志/checkpoint、原子结果和只聚合 PASS 作业。
4. 运行最小确定性 P1：自然完整 dev 视频、固定检测、真实闭环写回、官方指标、gap 后身份持续性、对照副作用、延迟和简单 observation/association comparator。

## 2026-11-12：冻结 motion 划分与 B0/B1 等价

### 已完成

- 冻结 `manifests/splits/dancetrack_motion_train_dev_v1_20261112.yaml`，SHA256 为 `dd0b7fefd353532e04fb36206c7a1cf624cc661054b198653173f23e320926ff`。
- 四个已检查 G2 困难视频显式作为 motion-dev anchors；从其余 36 段按 `SHA256("20261110:<sequence>")` 升序取前四段，最终 motion-train/dev 为 32/8。
- 新增 split validator，验证 40 段全集覆盖、无交集、成员 hash、选择规则、GT/seqinfo、帧数和首/中/末帧逐字节重复。motion-train 为 34,231 帧，motion-dev 为 7,565 帧，sentinel duplicate group 为 0，官方 val 未读取。
- 新增 `FirstRoundAssociationAdapter`：只在单次 update 内接管首轮 association，输入只读、进程内串行、`finally` 恢复上游符号；二轮、旧观测重匹配、KF/ORU 和生命周期不改。
- 在任何等价结果产生前冻结 `b0_b1_motion_dev_equivalence_20261112.yaml`，SHA256 为 `c529f253de741b65998364477739fc463111b0b24ca401cb9767a2a6b777d171`。

### 验收与产物

- 全部 8 段、7,565 帧完成直接 B0 与 B1-off 独立重放，共 73,479 行 tracker 输出和 7,565 次 B1 首轮调用。
- B0/B1 frame/track ID 精确一致，原图 float64 XYXY 逐元素完全一致；两者与登记 G1 输出的 frame/ID 精确一致，最大序列化 XYXY 误差 `7.85e-6 < 1e-4`。
- CPU-only 运行记录空 `CUDA_VISIBLE_DEVICES`、`lap.lapjv 0.5.12` 和固定 OC-SORT commit；物理 GPU0 未使用。
- split、adapter 和既有事件分析测试累计 `12 passed`；新增源码 `py_compile` 通过。
- 原始运行：`/media/imc/data/mot-data/runs/b0_b1_equivalence_motion_dev_20261112/`；轻量凭证：`reports/baselines/b0_b1_equivalence_motion_dev_20261112/`。

### 限制与下一步

- motion-dev 中四段是刻意选择的困难诊断视频，只能作为开发证据；检测器也可能见过官方 train。正式泛化仍需锁定方法后使用官方 val。
- 本阶段只证明 B1 关闭研究功能时不改变 B0；尚未验证 P1 模型、研究分数、训练、状态写回或指标提升。
- 下一步建立 GPU1--7 异步运行层和失败隔离，然后登记并启动最小 P1 数据/训练 smoke test；GPU0 继续硬拒绝。

## 2026-11-12：GPU1--7 异步作业层

### 已完成

- 新增 `src/mot_research/experiments/async_queue.py` 与 `scripts/experiment_queue.py`，提供异步 launch/status/wait/aggregate、独立 attempt、原子 JSON 状态和 artifact 哈希。
- manifest 只接受物理 GPU1--7，GPU0 立即拒绝；同一并发批次禁止重复 GPU，job 无权自行设置 `CUDA_VISIBLE_DEVICES`。启动前保存 GPU inventory，并默认拒绝已有 compute process 的选中 GPU。
- 每个 job 使用独立 `stdout.log`、`stderr.log`、`resolved_job.json`、`status.json` 和 `artifacts.partial`。成功原子改名为 `artifacts/`；失败保留为 `artifacts.failed/`；重试只能新建编号 attempt。
- aggregate 只选择每个 job 最新 PASS attempt，失败、运行中和缺失 job 单列，不因部分成功伪造完整结果。

### 端到端验收

- 工程 smoke 同时启动 GPU1 PASS、GPU2 预期 FAIL、GPU3 PASS 三个独立进程；这些作业不创建 CUDA 张量，只核对映射与故障隔离。
- GPU2 非零退出后，GPU1/GPU3 均独立 PASS；失败日志和 metrics 保留在 `artifacts.failed/`，两个成功结果在各自 `artifacts/`。
- 聚合器只收录 GPU1/GPU3，并明确列出 GPU2 `latest_state=FAIL`。物理 GPU0 始终未暴露；结束快照仍为 GPU0 413 MiB/0%，GPU1--7 18 MiB/0%。
- queue、adapter、split 与事件测试累计 `15 passed`，新增源码 `py_compile` 通过。
- 原始运行：`/media/imc/data/mot-data/runs/async_queue_smoke_20261112/`；轻量记录：`reports/engineering/async_queue_smoke_20261112/`。

### 限制与下一步

- 这是调度与故障隔离验收，不代表训练稳定性、速度、显存或方法效果；GPU 标签被正确隔离，但 smoke 未申请 CUDA tensor。
- 下一步冻结 P1 样本契约，先做数据构建/严格在线性检查和极小样本过拟合；这些通过后才用 GPU1--7 异步启动正式 seed/job。

## 2026-11-12：P1 严格在线运动样本

### 已完成

- 在任何 P1 样本结果产生前冻结 `manifests/protocols/p1_motion_samples_v1_20261112.yaml`，SHA256 为 `9348f0b551daef54492e393be787a29cbb154dfc564bbfaf9824d8b2331c3690`。
- 新增 `motion_samples.py` 和 `build_p1_motion_samples.py`：按帧顺序先发出目标样本、再把当前匹配检测追加到历史，确保当前/未来检测不会进入输入；每个历史来自过往 GT 匹配的真实检测框，长度 8、至少 2 个观测、最大 gap 31 帧。
- 状态固定为 `[cx/W, cy/H, log(w/W), log(h/H)]`，监督目标为当前 GT 状态及其相对最后观测检测状态的 delta。训练对应使用 GT--检测 Hungarian IoU `>=0.5`，首轮检测池保持 score `>0.6`。
- 规范化统计只用 32 段 motion-train 拟合，8 段 motion-dev 复用且不重新拟合；官方 DanceTrack val 未读取。

### 验收与产物

- motion-train 为 266,854 个样本，其中 261,069 个目标帧存在当前正检测、5,785 个不存在；motion-dev 为 80,458 个样本，其中 75,668/4,790 个分别存在/不存在当前正检测。
- train/dev 样本键交集为 0；全部历史帧严格早于目标，至少两个有效历史，记录的 frame gap 与最后历史帧一致，状态有限且 sample key 唯一。状态编解码最大绝对误差为 `2.22e-15 < 1e-10`。
- 两个独立原子构建目录的 summary、normalization、input hashes、NPZ SHA256 和数组内容哈希完全一致；按缺失 IoU 的 `NaN==NaN` 语义逐数组比较也完全一致。train/dev 内容哈希分别为 `2d5c8b35546f18d66f306f771eabb294cdca4d93f1e628fc0b946b9385aec711` 和 `e055e17ce0dc2e24bf2fd899ed24a266359aecd34f78f33d3f1ac8828e68d141`。
- 新增 motion 样本、split、adapter 和 queue 相关测试共 `10 passed`；构建脚本与 helper `py_compile` 通过。两次构建均使用空 `CUDA_VISIBLE_DEVICES`，物理 GPU0 结束快照仍为 413 MiB/0%。
- 原始目录：`/media/imc/data/mot-data/runs/p1_motion_samples_v1_20261112/` 与 `/media/imc/data/mot-data/runs/p1_motion_samples_v1_repeat_20261112/`；轻量凭证：`reports/data/p1_motion_samples_v1_20261112/`。

### 限制与精确下一步

- GT 只用于监督目标和训练期历史对应，但这些历史是 GT 对齐的检测观测，不是 tracker 自身闭环关联出的历史；四个 G2 困难视频还是有意选择的 dev anchors。样本数量与数据可重复性不是预测质量或跟踪提升。
- 下一步实现最小确定性 GRU（固定输入/损失/seed），先在极小训练子集做过拟合 smoke，验证 batch、mask、归一化、checkpoint 和 GPU 队列真实 CUDA 路径；通过后才启动少量 seed 的 motion-train 训练与完整 motion-dev 离线误差/自然闭环对照。

## 2026-11-12：P1 确定性 GRU 真实 CUDA 过拟合 smoke

### 已完成

- 新增最小 `DeterministicMotionGRU`：每个有效历史观测输入四维 motion-train 规范化状态和 `log1p((target_frame-history_frame)/fps)`，先压紧左填充有效项再送入单层 GRU，输出规范化四维 delta。
- 新增稳定 SHA256 sample-key 子集选择、训练入口和三项单测，覆盖子集确定性、padding 值不影响输出、delta 规范化与 target state 重建。模型/P1 数据/队列相关组合测试为 `13 passed`；此前六个现有相关测试文件组合为 `19 passed`。
- 在结果前冻结 `p1_deterministic_overfit_smoke_20261112.yaml`，SHA256 为 `b9c339caf5fdf29a0d0368c6917358ec1be01dcf6b6f2f7517b8372391003aa9`；源码、样本、规范化、128 样本选择、seed、800 步优化和 acceptance 均预先登记。

### 验收与产物

- 队列在物理 GPU1 启动一个独立作业，进程记录 `CUDA_VISIBLE_DEVICES=1`、`cuda:0`、单一可见设备、PyTorch 2.6.0+cu124/CUDA 12.4 和 NVIDIA GeForce RTX 4090 D；GPU0 没有暴露，结束快照仍为 413 MiB/0%。
- 初始 normalized MSE 为 `0.7186536193`，800 步后为 `0.0001083946`，final/initial 为 `0.0001508301`；分别通过预冻结的 `<=0.05` 与 `<=0.1` 阈值。
- checkpoint 重载后的 128 个预测与保存前最大绝对差为 0；作业 return code 0，四项预期 artifact 齐全，aggregate 为 1/1 PASS。
- 原始队列与 checkpoint：`/media/imc/data/mot-data/runs/p1_deterministic_overfit_smoke_20261112/`；轻量凭证：`reports/engineering/p1_deterministic_overfit_smoke_20261112/`。checkpoint SHA256 为 `e0638947d69ab72f98e43f1dc7e36f050d3e4c6379bfbbece035d966b9db2814`，不进入 Git。

### 限制与精确下一步

- 训练和评估刻意使用同一 128 样本，这只证明实现管线和模型容量可用，不能说明 motion-dev 泛化、关联改善、闭环身份稳定或跟踪指标提升。
- 下一步先冻结完整 motion-train 训练和 motion-dev 离线评价：少量独立 seed 分配到 GPU1--3，并与零 delta、最后速度外推等无学习 comparator 在相同样本上比较。只有 dev 误差、gap 分层和 seed 稳定性达到预注册门槛，才把预测接入 B1 做自然闭环；否则停止扩大模型。

## 2026-11-12：P1 三 seed 离线预测可行性门

### 冻结设计与执行

- 在任何完整训练或 motion-dev 模型结果前冻结 `p1_deterministic_offline_v1_20261112.yaml`，SHA256 为 `5f918470aac7220073744d947e939ecb754cf7072756b9028168b51523057aea`。
- 三个固定 seed `20261112/13/14` 分别使用物理 GPU1/2/3，训练完整 266,854 个 motion-train 样本 10 epoch；无 dev 早停、无最佳 checkpoint/seed 选择。GPU0 未暴露，结束快照仍为 413 MiB/0%。
- 完整 80,458 样本 motion-dev 同时评价 learned GRU、零 delta 和最后两观测恒速度；保存逐样本预测、整体/序列/gap/当前正检测存在性指标。三个作业均 return code 0、artifact 齐全并独立 PASS。
- 预注册门要求：平均宏 MSE 比最佳对照 `<=0.98`、每个 seed 不差于最佳对照、gap2--31 平均 MSE 比 `<=0.95`、宏 IoU 下降不超过 0.005、seed MSE 相对极差 `<=0.10`；五项必须全部通过。

### 聚合停止与透明修正

- 原聚合器在写 summary 前安全停止，因为它要求不同进程独立计算的 comparator 整棵 JSON 字典 bitwise 相等。定位到的差异只有 IoU mean/median 浮点叶，最大为 zero delta `3.33e-16`、恒速度 `2.22e-16`；结构、计数、非浮点字段和定义一致。
- 在读取 learned gate 结果前冻结 `p1_deterministic_offline_v1_1_aggregation_addendum_20261112.yaml`，SHA256 为 `773024f3e9f10f363ef03b89da07ba1425db347d97742b26698b9e09e76e890d`。它只允许 comparator 浮点叶绝对误差 `<=1e-12`，结构/计数仍精确，learned 分支不改，原五项阈值不变。
- 审计确认技术修正忠实；但“结果前未检查 learned 分支”和冻结先后只能由自记录与可变文件时间支持，无法事后独立认证，因此保留 chronology WARN。

### 离线结果

- 决策为 `GO_TO_NATURAL_CLOSED_LOOP`，五项条件全部通过。三个 learned 宏 MSE 为 `1.380908/1.385514/1.383229`，最佳零-delta 为 `1.510670`；均值比值 `0.915631`，三个 seed 各自在 8/8 序列上更低。
- gap2--31 learned 平均 MSE `12.047239`，零 delta `13.015015`，比值 `0.925642`；learned 宏 IoU `0.850501`，零 delta `0.843628`，差 `+0.006873`；seed 相对极差 `0.003330`。
- 不利分层必须保留：650 个 gap16--31 样本上，MSE 比零 delta改善约 9.28%，但三个 seed IoU 均更低，平均差 `-0.008110`。motion-dev 又以 gap1 为主（75,428/80,458），不能写成所有长 gap 一致改善。
- 原始队列：`/media/imc/data/mot-data/runs/p1_deterministic_offline_v1_20261112/`；原始 summary：`/media/imc/data/mot-data/runs/p1_deterministic_offline_v1_summary_20261112/`；轻量凭证：`reports/feasibility/p1_deterministic_offline_v1_20261112/`。

### 完整性审计与精确下一步

- `experiment-audit` 新鲜 same-family reviewer 给出 provisional `WARN`。它独立核验 347,312 个 target state 对原始 GT 最大误差 0、40 个 GT 对归档一致、全部 80,458 个 dev 预测键/目标、50 项 provenance/artifact、120 项 GT/seqinfo/检测哈希和所有指标；独立复算最大差 `3.33e-16`，五项门全部复现。
- WARN 原因是 GT 对齐历史、4/8 已选困难 anchor、gap16--31 IoU 退化、没有闭环官方指标和冻结 chronology 不能独立认证；不存在伪造 GT、自归一化或 phantom result 发现。
- 当前只支持“通过冻结离线开发门并获准做自然闭环”。不支持关联/身份恢复、HOTA/AssA/IDF1、部署收益、统一长 gap 改善、正式泛化或扩展 Gaussian/MDN/FM。
- 下一步冻结 B1 自然闭环协议：使用 tracker 自身历史、固定检测、三个 seed 全部运行；同时保留 B0 和可实现简单 comparator，评价官方 HOTA/AssA/IDF1、gap 后身份持续性、成功对照副作用和延迟。针对 gap16--31 预注册单独安全门；不选择最佳 seed。

## 2026-11-12：已完成实验的本地复盘与后续排程修订

### 完成内容

- 基于 `bcbd572` 的代码、冻结协议、轻量结果与既有审计，复盘 G1/G2、B0/B1-off、P1 样本与三 seed 离线结果；新增 `docs/experiment_review_20261112.md`。
- 结论：保留整体研究问题，下一轮仅做 P1 自然闭环，复用现有三个 checkpoint；暂缓 Gaussian/MDN/FM 和 24 组矩阵，不继续扩展泛化的 oracle 诊断。
- 建议最小 6 个方法级运行：B0/KF、同接口零位移、同接口恒速各一次，P1 三 seed 各一次，全部覆盖现有 8 段 motion-dev。这是待冻结的下一轮建议，不是已执行实验或新训练结果。
- 补充真实历史契约、首轮预测框替换边界、共同事件分母、长 gap 安全评价及结果分支。明确确定性闭环失败并不逻辑上否定概率模型，但当前证据不足以直接扩大模型复杂度。
- 更新 README 入口、手册执行顺序和研究监管入口；澄清实际 P1 hidden=64/MSE/三 seed 与初始草案配置的区别。创新台账 C1–C5 未升级，历史冻结协议及结果未改写。

### 验证证据

- 按 P1 `source_hashes.yaml` 重新计算本地 9 个协议/配置/代码 SHA256，9/9 匹配。
- 从已提交 `gate_summary.json` 复算 MSE 三 seed 均值 `1.3832172289519844`、对照比值 `0.9156314457034193`、gap2–31 比值 `0.9256415991645001`、宏 IoU 差 `0.006872605823983857`、seed 相对极差 `0.003329592132010729`，与轻量摘要一致。
- 阅读 D2/D3/D5 outcome CSV、B0/B1 逐视频表及样本/模型/指标/接口实现；保留 D2、D3 对成功对照的损伤和 gap16–31 IoU 退化，未将首轮 oracle 匹配计数写成持续身份恢复。
- 对本次五份新增/更新入口与复盘文档检查 36 个本地 Markdown 链接，全部存在；`git diff --check` 通过。此次仅改文档，没有新增 CUDA 作业或重新运行训练/TrackEval。

### 限制与精确下一步

- 本次未访问服务器，未读取原始 NPZ/checkpoint/全量预测，因此不是既有审计的独立复现；哈希一致不能认证冻结时间。已有审计的 provisional WARN 保留。
- 下一步起草并冻结 `P1 natural closed-loop v1`：填实真实历史规则、数值增益/副作用/长 gap/延迟门、6 个主运行和预算；随后实现并验收启用路径，在 motion-dev 上执行。完整结果揭晓前固定决策规则，暂不用官方 val 调参。
- 服务器仍使用 `/home/imc/yzy/MOT`，大型产物保存在 `/media/imc/data/mot-data`；未来 CUDA 作业显式排除物理 GPU0，启动前重新检查 GPU1–7 占用。
- 修改留在本地工作树，未创建 Git commit 或 push。

## 2026-11-12：P1 自然历史首轮替换接口 smoke

### 实现与冻结

- 新增 `natural_motion_policy.py` 与 `run_p1_natural_closed_loop.py`：按稳定 tracker ID 保存真实匹配检测历史，只在完整帧更新结束后追加；轨迹删除即清理，重生使用新 ID。新轨迹出生时，上游没有填写 `last_observation`，因此以更新后新 KF 状态唯一匹配同帧高分检测；歧义或无法映射时不猜测并计数。
- 空/单观测、gap>31、NaN/Inf 或非法预测均保留原 KF 首轮框并显式计数。替代框只传入首轮 `associate`，不写回 KF 状态；方向项、阈值、旧观测重匹配、第二轮和生命周期保持上游实现。
- 首轮请求改用显式数据集帧号，避免上游 `None` 空检测帧不递增内部 `frame_count` 时压缩真实 gap；`None` 帧不重复追加旧观测。motion-dev 8 段当前均无整帧检测缓存为空，但该边界已用真实 OC-SORT 测试覆盖。
- 在运行结果前冻结工程协议 `p1_natural_closed_loop_interface_smoke_v1_20261112.yaml`，SHA256 为 `f77a2a65f5d9a6c58915ca0debaacb47d3a8ad7983e8522aa5cc73847eb93b74`。固定 `dancetrack0012` 1--200 帧和 seed 20261112 checkpoint；该 seed 仅因编号最小用于接口验收，不做优选。

### 验收与环境记录

- `mot-core` 的 adapter/natural-policy 测试为 `7 passed, 2 skipped`（按环境设计无 FilterPy）；`mot-det` 为 `9 passed`，含真实 OC-SORT upstream 逐元素等价、出生检测记录和空帧真实时间轴测试。脚本 `py_compile`、YAML 解析和 `git diff --check` 通过。
- attempt_001 在执行 tracker 前因 `mot-det` 缺 PyYAML 失败；失败日志/状态保留，未覆盖。补装并声明 `PyYAML==6.0.2`，同步 `mot-det.yaml` 与完整 pip lock 后，新建 attempt_002。
- 启动前 GPU0 有图形界面进程；GPU1--7 无 compute process。attempt_002 仅暴露物理 GPU1，并记录进程 `cuda:0`、PyTorch 2.6.0+cu124/CUDA 12.4；GPU0 未使用。
- attempt_002 工程门全部通过：200 帧/200 次首轮调用，2,560 个 tracker rows 中 2,516 个 eligible 且实际替换，44 个因历史不足回退；记录 2,060 个真实观测和 17 个出生观测，17/17 唯一映射，unresolved/ambiguous/非有限/非法预测均为 0。
- tracker-only 延迟在固定 20 帧 warm-up 后，180 帧 p50 `4.7521 ms`、p95 `7.0502 ms`、mean `5.1281 ms`。这不含检测器，且尚未与其它方法做同协议比较。
- 原始队列：`/media/imc/data/mot-data/runs/p1_natural_closed_loop_interface_smoke_v1_20261112/`；轻量记录：`reports/engineering/p1_natural_closed_loop_interface_smoke_v1_20261112/`。checkpoint、1,945 行 tracker 输出及逐帧调用日志均留在数据盘，不进入 Git。

### 边界与精确下一步

- 该结果仅证明自然历史启用路径的时序、映射、数值和运行契约可用；没有读取 GT、没有计算 HOTA/AssA/IDF1，也不能说明关联或身份改善。
- 下一步在完整结果揭晓前实现共同分母的恢复/持续/损伤评价，并冻结六个主运行的完整协议与数值决策门；随后才运行 8 段 motion-dev 的 B0/KF、零位移、恒速和三个 learned seed。Gaussian/MDN/FM、gap>=16 次要回退和官方 val 仍暂停。
- 本阶段修改尚未 commit 或 push。

## 2026-11-12：P1 闭环共同恢复事件分母

### 定义与实现

- 新增 `closed_loop_events.py` 与 `build_p1_closed_loop_event_set.py`，在任何完整候选方法输出产生前，只用 motion-dev GT、固定检测和已登记 B0 定义共同事件；候选方法不能按自身失败重选分母。
- 事件固定要求：GT 连续可见，gap 前有 IoU>=0.5 的全局一对一正检测，随后 1--31 帧无正检测，再出现正检测，且 B0 在 gap 前有匹配 tracker。重现成功定义为方法自己的 gap 前 ID 在 after 帧接回；持续成功定义为该 ID 从 after 起连续 5 个 GT 可见帧保持，边界不足 5 帧单列右删失。
- gap 分层固定为 1、2--3、4--7、8--15、16--31；另保留四段困难 anchor/其余四段和 B0 success-control/recovery-failure/censored 分层。方法 gap 前无匹配按共同事件失败记录，不从分母删除。
- 在计算事件数前冻结 `p1_closed_loop_common_events_v1_20261112.yaml`，SHA256 为 `ddbd280e57119aa030b99b9e8c0d893c34fd86836cde3a637b3454b3d34c47aa`；官方 val 与候选方法输出均未读取。

### 构建结果与边界

- 固定事件共 831 个：anchor 604、non-anchor 227；gap1/2--3/4--7/8--15/16--31 分别为 398/264/118/34/17。另有 254 个因 B0 gap 前无匹配排除，8 个因 gap>31 排除。
- B0 在重现帧接回 gap 前 ID 为 159/831。连续 5 帧持续性可评价 780 个，其中 B0 成功 81、失败 699；51 个右删失。后续所有方法必须使用同一 831 个 event ID，并分别报告 reconnect 与 persistence。
- gap16--31 只有 17 个，B0 reconnect 和 persistent success control 都为 0。该层无论均值如何都标记小样本/安全性不确定；完整协议只能预注册与简单对照的观察性不退化条件，不能宣称普遍长 gap 安全。
- 事件模块测试在两个环境均通过；组合结果分别为 `mot-core 10 passed, 2 skipped`、`mot-det 12 passed`。成功 events CSV SHA256 为 `25c2602e9f5f2a6352b9bef3fc6ffdff0879b68016f0c06359c46b1ec867d2fc`。
- 第一次构建在事件计算后因 summary 中将 Python `False` 拼成 `false` 而失败，`.failed` 完整保留；修正后使用新目录 retry1 成功，未覆盖失败证据。原始成功目录：`/media/imc/data/mot-data/runs/p1_closed_loop_common_events_v1_retry1_20261112/`；轻量记录：`reports/data/p1_closed_loop_common_events_v1_20261112/`。

### 精确下一步

- 实现对固定 event CSV 的逐方法评价和官方 TrackEval 八段聚合入口，先用 B0 自评复现 159 reconnect、81/780 persistence 和已登记 TrackEval 基线作为验收。
- 验收通过后，再冻结六个主运行、最小 HOTA/AssA 增益、DetA/harm/长 gap/延迟限制和只揭晓一次的预算；随后才启动完整闭环。当前没有完整新方法指标，Gaussian/MDN/FM 与官方 val 仍暂停。

## 2026-11-13：P1 自然闭环六方法完整实验

### 冻结设计与执行

- 在完整方法结果揭晓前冻结 `p1_natural_closed_loop_v1_20261113.yaml`，SHA256 为 `48c69f27aac2da9eac6c69314a4bba1616280895cc08cd78c566ed7c7a982534`。固定 B0、零 delta、恒速和三个既有 learned seed，覆盖 motion-dev 全部 8 段/7,565 帧，不重新训练、不挑 seed、不使用官方 val。
- 新增共同事件评价、官方 TrackEval API 评价和一次性门聚合入口。B0 验收先精确复现 831 个事件、159 次 reconnect、81/780 次 persistence，以及登记的八段 TrackEval 基线。
- B0/zero/CV 在独立 CPU 原子目录执行；learned seed `20261112/13/14` 分别只暴露物理 GPU1/2/3 并映射到进程 `cuda:0`。所有 tracker、评价和聚合作业均 PASS，GPU0 未暴露。

### 官方指标与恢复结果

- B0 HOTA/AssA 为 `50.059599/31.662792`；零 delta 为 `47.664771/28.677977`；恒速为 `51.056654/32.623675`。
- 三个 learned seed HOTA 为 `49.052182/49.205286/49.555429`，AssA 为 `30.296771/30.460473/30.866921`。均值相对 B0 为 HOTA `-0.788633`、AssA `-1.121403`，相对恒速为 `-1.785689/-2.082287`。
- 固定 699 个 B0 persistence failures 上，zero/CV/learned 的恢复数为 `22/23/19/17/17`；固定 81 个 B0 success controls 上损伤数为 `23/20/21/20/19`。三个 learned seed 的恢复减损伤均为负。
- 17 个 gap16--31 事件上所有方法 persistence success 都为 0；该层样本小且没有 B0 成功对照，不能把共同为零解释成长 gap 安全。
- Learned 三次运行最大分序列 tracker-update p95 为 `10.9287/10.5127/11.0010 ms`，均低于 15 ms；出生映射 `342/345/346`，无 unresolved/ambiguous、非有限或非法预测。

### 决策、审计与记录

- 冻结门最终 `NO_GO`：16 项中 8 项失败。失败项包括相对最强对照的 HOTA/AssA、seed 胜出、最差 seed 安全、恢复增益、恢复减损伤和 harm 限制；通过的方向性/DetA/延迟/数值等检查不能覆盖主指标失败。
- fresh same-family `experiment-audit` 为 provisional `WARN`，原因是选定开发范围、仅 17 个长 gap 事件和可变本地 chronology；未发现伪造 GT、归一化欺诈、phantom result、漏报运行或干预泄漏。审计独立重建 831 个事件、4,986 个方法事件结果，重跑六个 TrackEval 并复现全部 16 项门。
- `result-to-claim` 给出 `claim_supported=no`、`route=pivot`、`confidence=high`。离线预测门通过没有转化为稳健自然闭环身份关联；不进入 Gaussian、MDN、FM 或官方 val。
- 原始 tracker：`/media/imc/data/mot-data/runs/p1_natural_closed_loop_v1_20261113/`；learned 队列：`/media/imc/data/mot-data/runs/p1_natural_closed_loop_v1_learned_20261113/`；评价：`/media/imc/data/mot-data/runs/p1_natural_closed_loop_v1_evaluation_20261113/`；聚合：`/media/imc/data/mot-data/runs/p1_natural_closed_loop_v1_summary_20261113/`。
- 轻量报告：`reports/feasibility/p1_natural_closed_loop_v1_20261113/`。大文件、checkpoint、逐帧输出仍只在数据盘，不进入 Git。本阶段尚未 commit 或 push。

### 精确下一步

- 先冻结一个有界、前瞻的机制诊断：在相同 B0 历史与候选集上并列 KF、zero、恒速和全部 learned seed，记录中心/尺寸误差、IoU、正确候选是否存在、门控、竞争者排名、Hungarian 配对及其与闭环 harm 的关系。
- 恒速必须保留为强简单对照。只有诊断识别出可区分且可行动的机制时，才允许最多一个只用 motion-train 的确定性修正；若没有机制或修正再次失败，停止/转向 learned-motion 分支。

## 2026-11-13：P1 同 B0 状态机制诊断与分支停止

### 冻结设计与执行

- 新增纯分析模块、3 个单测和 `analyze_p1_common_state_mechanism.py`。在任何全量诊断结果产生前冻结 `p1_common_state_mechanism_v1_20261113.yaml`，SHA256 为 `48e431925f92212583e3182b0498122f17364b5855be0ec367f93329df11622a`。
- 诊断固定使用既有 831 个共同事件，只在登记的重新出现帧旁路评价 B0/KF、zero、恒速和三个 frozen learned checkpoint。六方法共享同一 B0 live tracks、真实检测历史、检测候选、方向项、门控和 Hungarian backend；替代结果不写回 tracker/KF/history。
- 预注册四类 learned 相对恒速劣势：目标 IoU `>=0.01`、归一化中心误差 `>=0.005`、过门率 `>=0.02`、即时正匹配率 `>=0.02`，均要求至少两个 seed 同向。无触发时直接停止 learned-motion 分支；只有触发后事件级复核才可能授权最多一次修正。
- 唯一一次完整运行 CPU-only，`CUDA_VISIBLE_DEVICES` 为空，未使用任何 GPU。输出原子写入 `/media/imc/data/mot-data/runs/p1_common_state_mechanism_v1_20261113/`。

### 结果

- 831 × 6 = 4,986 个 event-method 行完整；829 个事件对所有方法共同 applicable，两个事件的预期 B0 track 已死亡并对所有方法保留。829 个共同事件全部具有可用历史，五个替代方法都实际应用预测。
- B0/CV/三个 learned 的目标 IoU 均值分别为 `0.625057/0.522368/0.617239/0.617172/0.615925`；归一化中心误差为 `0.015774/0.022220/0.016212/0.016217/0.016266`。
- CV 过门/即时正匹配为 `692/509`；三个 learned 为 `771/555`、`774/562`、`768/559`。三 seed 均在 601/829 个事件上同时比 CV 有更高目标 IoU，至少两个 seed 更高的事件为 628/829；三 seed 均匹配而 CV 失败为 81 个，反向为 28 个。
- learned 相对 CV 的四个注册“劣势”为 `-0.094411/-0.005988/-0.095296/-0.059912`，一致劣势 seed 数全部为 0，四项均不触发。负值意味着 learned 在这些同状态单步聚合量上优于 CV。
- 该结果没有推翻自然闭环 `NO_GO`。相反，它形成单步更好、实际闭环更差的反转，但不能据此因果归因为反馈/history/lifecycle。B0 的 575 个即时首轮正匹配中只有 158 个 reconnect，说明即时匹配不能替代闭环身份指标。

### 审计与结果路由

- fresh same-family `experiment-audit` 为 provisional `WARN`，只因选定开发范围、单步边界、17 个长 gap、描述性 outcome join 和可变 chronology。审计独立重放 7,565 帧/73,479 tracker rows，逐字节复现八段 B0，并以零差异复现 4,986 行/189,468 个 CSV 单元；749 次事件帧旁路均未改变 tracker/KF/history，831 次 GT 读取均在六方法输出固定后发生。
- 未发现假 GT、预测自归一化、phantom result、漏事件或 writeback。原始 CSV SHA256 为 `d08df0baec806d732fa04b463d073b0d0b9bb6ac5b3954fa1249fae77354a73e`，summary 为 `d2e9d4138701de0105750cf0d6e836bb5164068358ac5a0cf65df9d73b4a998c`。
- `result-to-claim` 给出 `claim_supported=no`、`route=pivot`、`confidence=high`。当前获准确定性修正数为 0；不允许 Gaussian、MDN、FM 或 official val。不能将“注册劣势未触发”写成“反馈/history 机制不存在”。
- 轻量记录：`reports/diagnostics/p1_common_state_mechanism_v1_20261113/`；本地 audit/claim trace 位于被忽略的 `.aris/traces/`。大体积 replay 和逐事件 CSV 留在数据盘。

### 精确下一步

- 按冻结规则关闭当前 learned-motion 分支，不放宽阈值、不事后选择 subgroup 或 seed、不追加一个无机制依据的修正。
- 下一阶段不是继续 P1 诊断，而是进行研究路线选择：从与当前负结果正交的新问题中选择候选，先建立文献/provenance 和最小可证伪协议再运行。
- 若未来重新研究 feedback/history/lifecycle，必须作为单独授权的新分支和新冻结协议，且不得声称本轮已识别该机制。
- 当前修改尚未 commit 或 push；Git 中不包含 checkpoint、raw replay 或逐事件大文件。

## 2026-11-13：自然闭环与机制诊断结果的本地复盘

### 完成内容

- 本地初始为 `57d4aa2`、工作树干净。发现 GitHub 已有新增实验后，以 `git pull --ff-only` 快进同步至 `1e94b52`；未创建新 commit 或 push。
- 阅读六方法自然闭环、同 B0 状态机制诊断的冻结协议、轻量结果、既有审计和相关事件/诊断代码，新增 `docs/experiment_review_20261113.md`。
- 同意停止当前冻结 GRU 首轮框替换分支，保留 KF 与恒速双对照；明确单步 learned 优于 CV 不等于优于 KF，更不等于闭环收益。无触发是注册诊断的结果与资源停止规则，不是运动学习/概率模型/FM 被普遍否定。
- 记录干预范围与诊断范围的差异、内部首轮匹配与输出 reconnect 的差异、两种 gap 定义不同，以及恒速成功对照损伤 20/81 的限制。
- 更新 README、验证路线、研究监管入口与当前状态的同步说明，避免重复执行已完成闭环/机制诊断。未改代码、冻结协议、阈值或历史实验结果。

### 验证证据

- 两个新增实验协议 SHA256 与轻量结果一致；机制审计 Markdown/JSON 与记录哈希一致，共 4/4。
- 从闭环 `gate_summary.json` 重算三 seed HOTA/AssA/IDF1/DetA 均值，与记录一致。HOTA 相对 B0/CV 为 `-0.7886331538/-1.7856887400` 点；AssA 为 `-1.1214034223/-2.0822867506` 点。
- 由 81 个 B0 成功事件与恢复/损伤计数，推算固定 780 个可评价事件的持续成功数：B0=81、zero=80、CV=84、learned=79/78/79。该推算仅核对摘要算术，不是重新从 tracker 输出评价。
- 检查本次新增/更新文档的本地 Markdown 链接均存在，`git diff --check` 通过。仅文档修改，未运行训练或 CUDA 作业。

### 限制与精确下一步

- 本次未访问训练服务器、未读取完整逐事件 CSV/预测/checkpoint、未重跑 TrackEval；原始产物复现依据既有 same-family provisional WARN 审计。哈希与摘要复算不能替代独立全量复现。
- 下一步做一轮有边界的研究问题选择与窄范围先例核查，比较少数候选的可观察输入、竞争解释、最小可证伪实验和成本，再选择一个新分支。关联干预与损伤控制只是待审候选，尚无新方法或创新结论。
- 当前 P1 停止判定保留，不追加 P1 修正、Gaussian/MDN/FM 或 official-val 运行。本次文档修改留在工作树，未创建 commit 或 push。

## 2026-11-13：停止 P1 后的研究路线选择建议

### 完成内容

- 使用 hypothesis-generation 的证据/假设/竞争解释/区分实验框架，完成 17 条机制导向网页检索，保存查询边界和原始来源链接于 `docs/research_route_proposal_20261113.md`。
- 对比继续运动生成、观测可靠性、关联改动收益/损伤学习三类路线；优先建议第三类的有限可行性试验，不声称其已具备创新或有效性。
- 核查 Learning to Track、MARLMOT、DeconfuseTrack、UTrack 相关方法段落；TrackTrack、Sentinel、OATrack 的索引材料明确显示自适应关联、分解混淆、状态保护已有先例。将各源的全文/片段访问等级与限制写入文档。
- 形成 R1 草案：KF/CV 可执行匹配提案、完整分歧分量、同状态双分支短程标签、在线特征轻量选择；主要区分未来身份监督、即时标签与简单规则/减少干预次数的竞争解释。
- 建议先 200 个 fit 样本的工程与标签验证，再视信号决定扩至最多 20,000 个分量和完整闭环。24/8 训练内划分、H=10、预算与开发门均为待冻结建议，不是已执行或已预注册设置。
- 在创新台账登记未获支持的候选 R1，新增 README 入口；当前 P1 停止状态和 C1–C5 状态保持。

### 验证与限制

- 文献结论仅引用原始论文、作者/会议页面、出版社/PMC 索引；未向搜索引擎发送项目原始数据或结果数值。
- 检索不是穷尽的新颖性检查；部分 2026 论文直接全文受访问限制，本次未检查官方代码。已有风险/决策学习先例意味着“添加门控”不足以支持新贡献。
- 新方案、README 和创新台账中的 26 个本地 Markdown 链接检查通过；文档查询清单为 17 条，与本轮检索记录一致；`git diff --check` 通过。
- 本阶段仅提出方法与实验设计，未连接服务器、未构建分支标签、未安装新环境、未训练或启动 GPU 作业；没有新增研究结果。
- 下一步为 R1 阶段 A 的全文/代码差异核查、冻结最小标签协议和 200 样本双分支验收；先判断标签及可学习性，再决定是否进入完整方法研发。不自动恢复 P1 或开展概率模型。
- 新增产物与入口留在本地工作树，未创建 Git commit 或 push。

## 2026-11-18：R1 阶段 A 同状态双分支工程验收

### 完成内容

- 在已同步的 `f5c88f0` 工作树上阅读 R1 路线和现有 OC-SORT 首轮接口；核查 Learning to Track、Event-aware Learning、DeconfuseTrack 等原始来源，发现“未来事件监督”和“分解混淆关联”均有明确先例。将可确认差异及访问限制写入 `docs/r1_stage_a_literature_and_protocol_20261118.md`，不作新颖性结论。
- 在读取本轮标签前冻结 `manifests/protocols/r1_stage_a_20261118.yaml`，SHA256 `b698941dbbea9a34c3c9b5e6b9f3cb4952941736c143fcfb6af964f3eacd6562`。原 32 段 motion-train 固定拆为 24 fit / 8 calibration；fit 排名前四为 `0087/0098/0072/0001`。原 motion-dev 与官方 val 未读取。
- 新增整分量切换模块 `src/mot_research/analysis/r1_components.py`、CPU 回放器 `scripts/run_r1_stage_a.py` 和相关测试。A0 为原 B0/KF 首轮关联，A1 仅切换一个完整分歧分量到同状态恒速提案；后续 9 帧均回到 B0。用 `t−1` 的 GT—输出锚点产生 10 帧身份正确数的正/负代理标签。
- 第一次调用 `mot-core` 因缺少 `filterpy` 在首帧失败，现场留在 `/media/imc/data/mot-data/runs/r1_stage_a_20261118.failed/`。改用已有 `mot-det` 环境重试，成功目录为 `/media/imc/data/mot-data/runs/r1_stage_a_20261118_retry1/`；没有安装新依赖或覆盖失败现场。
- 使用 `PYTHONNOUSERSITE=1`、`CUDA_VISIBLE_DEVICES=''`、单线程 BLAS/OMP 完成 4 段 CPU 回放。物理 GPU 0 及其他 GPU 均未使用；未训练模型。

### 验证与产物

- 四段共 4,112 帧，A0 父轨迹逐帧与发现阶段输出完全一致；所有已执行分量的一对一匹配、A0 未来分支完全一致、父状态字节不变检查通过。
- 从 219 个满足完整窗口的分歧分量中按冻结哈希每段取最多 50 个，共执行 164 个（50/50/50/14）。另有 6 个尾部窗口不足 10 帧而排除。代理净标签正 34、负 48、零 82；受益锚点 43、受损锚点 58。四段均有正负例，达到预定的阶段 A 探索性工程门。
- 本次总墙钟约 35.49 秒，进程峰值 RSS 458,884 KiB。原始逐样本 JSONL、逐段摘要、输入哈希和设备记录均在上述数据盘成功目录；协议与代码在 Git 工作树中。
- `PYTHONPATH=src:scripts` 下 13 项分量合法性、身份标签、首轮适配器及自然历史回归测试通过；`git diff --check` 通过。第三方 OC-SORT 的 NumPy 标量转换产生 4 条既有弃用警告。
- 新鲜同系列 `experiment-audit` 为 provisional `WARN`，记录在 `docs/audits/r1_stage_a_20261118/`。审阅重算四个 JSONL 的计数、排序、标签算术、GT 可见性和 12 个输入哈希均一致；未发现假 GT、自归一化或虚构结果。

### 限制与精确下一步

- 审计指出 164 个动作中有 64 个分量没有任何 `t−1` 可锚定的分量内目标，且这 64 个净标签全为零；真正至少覆盖一个分量内锚点的为 100 个。所有 164 个虽有某些 GT 锚点，但不应称为 164 个直接受监督的动作。分支逐帧输出框未归档，审计不能独立重算每个标签。
- 结果是四段 fit 视频、一次确定性工程 smoke、自定义短程代理；不说明选择器可学习、闭环有效、HOTA/AssA 改善或研究新颖性。协议本轮仍未提交，Git 尚不能独立证明其冻结时间。
- **下一步：** 先把分量内锚点覆盖率、不可评价动作处理及每视频上限写进阶段 B 的新冻结协议，完成 Event-aware Learning 等近邻全文/源码比较，并预先固定留出集评判门和预算；然后才可扩样、训练线性选择器与即时标签/简单规则对照。本轮不启用 GPU、不恢复 P1、未创建 commit 或 push。

## 2026-11-18：R1 阶段 B 训练内留出诊断与停止

### 完成内容

- 在标签运行前固定 `manifests/protocols/r1_stage_b_20261118.yaml`，SHA256 `6b601deb6e5aebe3d1cc7449170c00367505b4d5c1dca25cc2a36eba3bb43fde`：24 fit / 8 留出沿用阶段 A，逐帧最多一个分量、每段最多 600、全局最多 20,000，H=10；零分量内锚点动作保留并单列；25% 同覆盖率比较与八项阶段 C 门槛预定。
- 补读 Event-aware Learning 与 DeconfuseTrack 正文相关方法段落，补充到 `docs/r1_stage_a_literature_and_protocol_20261118.md`。近邻已经使用模拟 tracker、事件监督和分解式关联，本轮不宣称 R1 新颖性；可核对源码不足的限制也明确写出。
- 新增 `scripts/run_r1_stage_b_labels.py`，在固定检测缓存上对 32 段 motion-train 执行真实 B0 状态与单分量 CV 动作的成对回放，同时记录未来 10 帧/当前帧标签、分量内锚点覆盖率和仅来自当前/过去的 13 个特征。每视频按哈希抽存 5 组成对分支的完整输出，便于独立重标。
- 新增 `scripts/analyze_r1_stage_b.py`，仅在 24 fit 段拟合归一化、Ridge 净收益和 Logistic 损伤模型；对八段留出按视频固定 25% 覆盖比较未来标签、即时标签、简单 IoU 差值与 20 个固定随机种子。没有调参搜索或留出阈值调整。
- 32 段共 34,231 帧，1,519 个原始分歧分量，12 个窗口尾部排除，1,426 个候选帧均执行（fit 1,106、留出 320）；931 个动作有分量内 GT 锚点，495 个无。标签采集墙钟 374.03 秒，峰值 RSS 458,884 KiB。使用现有 `mot-det` 的 CPU，`CUDA_VISIBLE_DEVICES=''`，GPU0 和其他 GPU 均未使用。

### 结果与核验

- 留出 320 个候选中，各方法按视频共选择 83 次：未来标签线性 +168、即时标签线性 +60、简单 IoU 规则 +239、20 种随机选择均值 +18.85（均为重叠短窗口的身份正确帧数差之和，不是完整闭环指标）。未来方法的受益/受损锚点 35/12，简单规则 51/18。
- 阶段 C 八项预定检查中六项通过、两项失败：未来方法相对简单规则的每动作净差为 `−71/83≈−0.8554`，未达到 `+0.1`；仅在 1/8 段留出视频严格胜过简单规则，未达到 6/8。**阶段 C 门槛 FAIL；不运行自然闭环。** 逐视频数字、口径和路径见 `docs/r1_stage_b_report_20261118.md`。
- 原始 JSONL、逐段摘要与审计分支存档：`/media/imc/data/mot-data/runs/r1_stage_b_labels_20261118/`；模型/排序/门槛：`/media/imc/data/mot-data/runs/r1_stage_b_linear_20261118/analysis.json`。协议、脚本及报告留在 Git 工作树，数据与分支输出未放入仓库。
- 新鲜同系列 `experiment-audit` 为 provisional `WARN`，见 `docs/audits/r1_stage_b_20261118/`。审阅独立核对 1,426 行标签、96 个输入哈希、拟合权重、八段方法及门槛；抽存的 160 组成对分支重新用原始 GT 标注，未来/即时标签均 0 差异。未发现会逆转门槛失败的错误。
- 阶段 B 两脚本编译检查通过；阶段 A 相关 13 项分量、标签和适配器回归测试此前通过。`git diff --check` 通过。

### 限制与精确下一步

- 这是固定动作集与线性模型的一次内部留出诊断；83 个被选择动作的窗口可能重叠，不能将净帧数相加解释为在线同时干预的收益。8 段留出仍来自已使用的 motion-train，且部分视频仅有十多个候选。未触碰 motion-dev 或官方 val。
- 1,266 组未抽存逐帧分支输出，需重跑才能独立重标；运行摘要的代码/依赖版本未嵌入，但本次报告单列脚本 SHA256。没有第三方源码级完整新颖性认证。
- **下一步：** 按原 R1 停止规则关闭当前“未来标签线性选择器→完整闭环”路线，不扩大到 MLP、不放宽门槛、不事后挑视频。保留分量动作和成对标签基础设施；下一轮先基于当前失败原因与文献近邻重新选择研究问题并冻结独立协议。本轮未创建 Git commit 或 push。

## 2026-11-18：同步远端并独立复核 R1 阶段 B 证据（分析轮）

### 完成内容

- `git pull --ff-only origin main`：`f5c88f0` → `62bad22`（1 个提交，17 个文件，+1353/−4），同步后工作树干净。
- 通读新增的阶段 A 先例核查、阶段 B 报告、两份实验完整性审阅、两份冻结协议，以及 `scripts/run_r1_stage_b_labels.py`、`scripts/analyze_r1_stage_b.py`、`src/mot_research/analysis/r1_components.py` 与新增测试。
- 本副本运行在 Windows，`/media/imc/data/mot-data/` 不可访问；未连接服务器、未读取原始运行目录、未重跑实验。

### 验证证据

- 复核协议与脚本哈希：本机直接计算的 SHA256 与记录不一致；按 LF 规范化（去除 `\r`）后四个文件全部与记录吻合——阶段 A 协议 `b698941dbbea…`、阶段 B 协议 `6b601deb6e5a…`、`run_r1_stage_b_labels.py` `7de6b3bc3115…`、`analyze_r1_stage_b.py` `188dbc169cd7…`。原因是本机 `core.autocrlf=true` 且仓库没有 `.gitattributes`，检出时 LF→CRLF；文件内容本身未变，但 Windows 检出下脚本内的协议哈希自检会失败。
- 按阶段 B 协议八项门槛与报告逐视频表复算：未来标签选择器 `+168/83`、简单 IoU 规则 `+239/83`、即时标签 `+60/83`、随机 `+18.85/83`；逐动作净差 `−71/83 = −0.8554`，严格胜出 `1/8`；八项检查六 true、两 false，与报告一致。
- 追加稳健性检查（只使用报告表中的逐视频汇总，不接触原始标签）：按选中数加权、以 8 段视频为重采样单位自助抽样 20,000 次（seed 20261118），逐动作净差均值 `−0.835`，95% 区间 `[−1.537, −0.061]`，`P(差 ≥ +0.1) ≈ 1.1%`；逐一剔除单段视频后仍在 `−0.57` 到 `−1.05`。`dancetrack0023` 占未来选择器 `+168` 的 55.4%、占 83 个选中动作的 32.5%，但门槛失败不是该视频单独造成的。
- 本机测试：`tests/test_r1_components.py` 3/3 通过；`tests/test_r1_stage_a_label.py` 因 `scripts/run_r1_stage_a.py` 顶层 `import resource`（Unix-only）在 Windows 无法收集；其余测试依赖外部 OC-SORT 检出与 TrackEval，未运行。

### 限制与精确下一步

- 复核范围仅限 Git 内协议、脚本、报告与逐视频汇总；1,426 行标签、`analysis.json`、1,266 组未存档分支无法在本副本独立重算，审阅中的输入哈希只能与 LF 规范化内容比对。
- 自助检查是对已发布汇总的二次分析，不替代原始标签重算；短窗口重叠、固定 25% 覆盖率与 8 段留出的解释限制不变。
- 未修改协议、门槛、结果或既有文档，仅追加本条目；未创建 Git commit 或 push。
- **下一步：** 先决定新研究问题（台账要求有独立机制依据），决定前不扩大 R1、不放宽门槛、不事后挑视频。若要恢复跨平台可复现性，建议新增 `.gitattributes`（`* text=auto eol=lf` 或按类型指定）、在运行摘要中写入代码与依赖版本，并把 `resource` 导入改为平台保护；这些改动需另行确认后执行。

## 2026-11-18：DiffuTrack 全文核查与候选路线削减

### 完成内容

- 读取用户提供的 `s41598-026-50731-8.pdf`（Scientific Reports 16:19960，13 页）全文，核对方法、消融、诊断与局限。
- 该文即创新台账已登记的 DiffuTrack：MDM 用条件扩散在 4D 归一化框状态上生成多假设（L=8、DDIM 10 步），关联代价为 `1 − (1/S)Σ IoU(样本, 检测)`（Eq. 10），再与时间感知外观原型代价融合后做匈牙利分配。
- 结论：此前设想的 M2“解析混合 → 期望 IoU 打分”在机制上与该文 Eq. 10 相同（蒙特卡洛期望 IoU），不能作为方法创新；DiffMOT 亦已覆盖扩散运动预测。本轮未修改任何协议、门槛或结果。

### 关键读法与限制

- 该文未隔离“打分通道”：表 10 中纯生成输出与融合输出的 AssA 同为 50.1，差异在 DetA（75.4 vs 80.8）；表 11 显示 fallback 续轨触发于 31.6% 轨迹、平均 2.7 帧、73.9% 再关联；作者正文亦称 continue-under-uncertainty 是主要通路。故“更宽支撑集改善关联打分”未被直接证据隔离。
- 组件消融基线是 KF+CE（DanceTrack val 48.5 HOTA / 35.1 AssA），不是 OC-SORT（test 55.1 / 38.0），MDM 的 +9.7 HOTA 是对弱基线测得，且 TPCL 依赖外观。
- 覆盖率对比以扩散经验分位数 vs KF 模型协方差，KF CR@95%=42.1%，不是同口径校准比较；主表为单次运行、无置信区间；未提供代码链接。

### 对路线的影响

- 降级：M2（分布 → 期望 IoU）改为对照条件 S1，不再作为贡献；M3（学习分布 + 联合训练）先例密集、成本高，不作为主线。
- 保留并收窄：同一组假设下的**决策规则**对照（单样本 IoU、均值 IoU、最大 IoU、混合似然、边际感知分配），以及用成对分支归因“打分 vs 续轨”两条通道。这是该文未做的消融。
- 本仓库设置无外观、固定检测缓存，不能声称复现或超过 DiffuTrack，只能作为机制层面的受控研究。

### 精确下一步

- 执行方案已写入 [决策规则对照执行草案](next_branch_decision_rule_plan_20261118.md)（2026-11-18 19:23 记录）：P0 服务器事实核查 → P1 离线重排 → P2 闭环 → P3 通道归因；其中数值门槛为草案，运行前须另写 YAML 协议并冻结。

## 2026-11-18：R1 回放脚本的可复现性小修（服务器工作树）

### 完成内容

- 新增 `.gitattributes`，对 Git 识别的文本文件固定 LF。检查全部已跟踪工作树文件，CRLF 文件数为 0，因此无需批量改写或重新归一化。
- 新增 `src/mot_research/analysis/runtime_record.py`：未来 R1 阶段 A/B 标签运行和阶段 B 分析在启动时记录 Git HEAD、Python 可执行文件/版本、NumPy/SciPy/FilterPy/lap/PyYAML 版本及所用源码 SHA256；输出前再次核对源码哈希，若运行中被修改则失败。标签运行还记录 OC-SORT 与适配器源码哈希。
- 运行摘要中的峰值 RSS 改由平台保护函数提供：不支持 `resource` 的平台返回 `null`；macOS 的字节单位换算成 KiB；Linux 保持 KiB。此改动不涉及动作、标签、模型或门槛计算。
- 旧阶段 A/B 的原始摘要和已审计结果保持原样；新字段只在后续新运行中出现。此前报告保存的脚本哈希对应当时已执行代码，不能用本次修改后的文件哈希替代。
- 拉取远端 `d1f4e6b` 前备份本地本条日志，快进后重新追加；三个脚本、`.gitattributes`、运行记录工具及测试文件的拉取前后 SHA256 均相同。

### 验证与限制

- 15 项 R1 分量/标签/适配器/运行记录测试通过；模拟 `resource` 不可用、macOS 单位换算及运行中源码变更均已覆盖。三个脚本及新工具编译检查通过。
- `git check-attr` 确认 README、Python、YAML 的 `text=auto`、`eol=lf`；已跟踪文件 CRLF 数为 0。实际 `mot-det` 环境快照可采到 Python 3.10.22 和五个关键依赖版本，并核对 12 个标签运行相关源码哈希。
- 没有重跑研究实验或生成新研究结论；GPU0 与其他 GPU 均未使用。历史审计中的未存档分支与旧摘要 provenance 限制仍在。
- **下一步：** 按远端新增草案先做 R2 的 P0 事实核查，不运行 tracker；依据候选分数是否已存决定 P1 能否直接离线重排。当前工程修复仍留在工作树，未创建 commit 或 push。

## 2026-11-18：拉取远端决策规则草案并完成 R2 P0 事实核查

### 完成内容

- `git fetch` 后确认远端新增 `d1f4e6b`：`README.md`、`docs/progress_log.md` 和新建 `docs/next_branch_decision_rule_plan_20261118.md`。与本地未提交工程修复仅在进度日志的追加位置重叠；先备份该段日志，再 `git pull --ff-only origin main` 快进 `62bad22 → d1f4e6b`，最后恢复本地日志。脚本、新工具、测试和 `.gitattributes` 的拉取前后 SHA256 均保持不变。
- 通读新增草案：新候选不是重训生成器，而是在同一运动假设集下比较 S0 点 IoU、S1 均值 IoU、S2 最大 IoU、S3 混合似然及 S4 边际感知分配；计划次序为 P0 事实核查、P1 离线重排、P2 自然闭环、P3 打分/续轨通道归因。草案门槛尚未冻结，不能直接运行。
- 执行草案 §6 的 P0 **只读核查**，记录在 `reports/engineering/r2_recon_20261118/README.md`。旧机制诊断 CSV 为 38 列、4,986 行（831 事件 × 6 方法），只含注册目标对与最强竞争轨迹的摘要，没有完整候选分数矩阵、所有候选框或 KF 协方差，故 P1 不能从旧 CSV 直接重排；需先冻结协议并做八段 motion-dev 的 CPU 候选集重放。

### 验证与限制

- 旧 CSV SHA256 `d08df0baec806d732fa04b463d073b0d0b9bb6ac5b3954fa1249fae77354a73e` 与其 `summary.json` 一致；八段检测缓存逐文件 SHA256 与旧 `input_hashes.json` 一致。三份 P1 checkpoint 仍在且各自 SHA256 与旧登记一致；OC-SORT checkout 为登记的 `bb2f6867a41082558d95ab47a854a3918de7831b`。
- 旧事件分层为 699 个 recovery failure、81 个 success control、51 个 persistence censored；831 中有 2 个 B0 目标轨迹死亡而不可评价。新协议必须分开登记总事件、各层与可评价分母，不能以 699+81 充当总数。
- P0 只读文件和环境元数据，未启动 tracker、训练或 GPU 作业；没有产生新研究结果。远端草案中的 DiffuTrack 解释由其文献核查给出，本轮只确认新执行次序及本机输入事实，不认证创新性。
- **下一步：** 在开始 P1 前写并冻结 R2 重放/打分协议，明确重放捕获的完整候选字段、S0–S4 公式、随机种子、分母、预算、验收与停止条件；然后才可 CPU 重放并离线重排。当前不运行 P1/P2/P3 或官方 val，本地工程修复与 P0 报告均未 commit/push。

## 2026-11-18：完成 R2 P1 事件帧采集与离线规则门槛

### 完成内容

- 先落盘冻结 `manifests/protocols/r2_decision_rules_p1_20261118.yaml`（SHA256 `1c69a19b5a3f8429a436700aed8942afdd6f798430ffa5b7d0a2424254ccef3d`），登记 831 个固定事件、8 段 motion-dev、KF 20 样本+2 转向模式、S0–S4 精确规则、随机种子、分母和 P1/P2 门槛。执行只用 CPU，`CUDA_VISIBLE_DEVICES=''`；GPU0 及其他 GPU 均未使用。
- 新增 `scripts/capture_r2_decision_states.py`，B0 独占轨迹状态，旁路取得 CV/三个 frozen checkpoint 的预测；捕获 749 个不同事件帧，覆盖全部 831 事件。逐视频核对 B0 回放帧/ID 与参考一致、坐标误差 ≤1e-4；全量状态与重放轨迹在 `/media/imc/data/mot-data/runs/r2_capture_p1_20261118/`。
- 新增 `scripts/rescore_r2_decision_rules.py`，按冻结规则生成 3,745 条事件帧×变体完整候选矩阵与 20,775 条事件×变体×规则排序结果，原始数据在 `/media/imc/data/mot-data/runs/r2_rescore_p1_20261118/`。主指标为注册正检测的目标轨迹是否排首位，只是离线代理，不是匈牙利分配、闭环恢复率或 TrackEval。
- 在 CV 主变体的 829 个可评价事件中，S1 成功 545、失败 284。S2 救回 57/伤害 38，S3 为 91/63，S4 为 64/39；三者救回均超过 10%，均在 7/8 视频有救回，但对 S1 成功事件的新增伤害为 7.0%、11.6%、7.2%，全部高于预定 2% 上限，**P1 晋级门槛 FAIL，不运行 P2**。逐视频表和解释边界写在 `reports/feasibility/r2_p1_decision_rules_20261118/README.md`。
- 新鲜同系列 `experiment-audit` 只读复算 831/749/20,775/3,745 的覆盖、完整矩阵的获胜轨迹与门槛数字，结论 provisional `WARN`；原结果中的 `winner_margin` 与协议要求的目标 margin 不同。新增 `scripts/derive_r2_target_margin.py`，从原矩阵另存 20,775 行正确的次要 margin 至 `/media/imc/data/mot-data/runs/r2_rescore_p1_20261118_secondary_margin/`，不改原始文件或主门槛。审阅详见 `docs/audits/r2_p1_20261118/`。

### 验证、限制与精确下一步

- 三个新脚本编译通过；`git diff --check` 通过。独立核对 20,775 个唯一结果键、3,745 个矩阵尺寸及 B0/CV 的 S1–S4 完全一致。两次主运行记录了 Git HEAD `d1f4e6b`、Python/依赖版本及源码哈希；采集约 170 秒、评分约 81 秒。脚本运行中的源码哈希复核通过。
- B0/CV 的 S1–S4 使用同一组 KF+转向假设，CV 点框只影响 S0；不能把 S1–S4 的变化归因给 CV。指标是基于已固定 GT 锚定事件的离线排序代理，不能推断闭环 AssA 或官方 val。协议尚未提交 Git，哈希不能独立证明落盘先于结果；峰值 RSS 与精确 CPU 核时未采集。补算 margin 是次要字段，不能改变 P1 门槛结论。
- **下一步：** 按预定停止规则保留本次阴性晋级结果，不进行 P2 或事后调参。下一轮研究决策可评估“关联打分与续轨贡献归因”，但执行前需另立并冻结 P3 的对照协议。当前没有创建 Git commit 或 push，工作树保留供用户审阅与记录。

## 2026-11-18：归档并推送 R1 工程修复与 R2 P1 记录

- 用户确认本轮没有待跑的实验后，复核 15 个待提交文件：仅包含 `.gitattributes`、R1 运行来源记录修复、R2 协议与脚本、P0/P1 报告、审计记录和进度日志。权重、检测缓存、原始运行 JSONL/CSV 与数据集均不在提交清单，仍位于数据盘或被 `.gitignore` 排除。
- `origin/main` 与提交前本地 `main` 同步；以 `AmazeZhang <1109600167@qq.com>` 配置提交 `5b0bd15`（`research: record R2 P1 decision-rule gate and provenance fixes`），已推送至 `origin/main`。本条为提交后的归档补记。
- 提交前 `git diff --cached --check` 通过，R1 相关 6 项测试通过；R2 三个脚本编译及协议、采集、评分、次要 margin 附录的哈希/状态核对通过。没有重新运行研究实验。
- **下一步：** 保留 P1 门槛失败的停止决定。若转向“打分与续轨贡献归因”，先评估研究问题与可执行对照，再冻结新的协议；GPU0 继续禁止使用。

## 2026-11-18：毕业设计阶段状态核对

> 历史记录说明（2026-11-19）：本节描述仓库更新前 `f5c88f0` 的检查；当时未见 R1 结果。之后工作区已同步到 `502d7df`，R1/R2 完成情况以上文实验记录及下文最新复盘为准，不能将本节当作当前阶段状态。

### 已完成核对

- 用户报告已在服务器开始执行 R1 建议。本次只读取本地仓库和 GitHub 默认分支进展日志，未连接服务器或操作运行任务。
- 本地 HEAD 为 `f5c88f0`；核对时本地与 GitHub `docs/progress_log.md` 的 Git blob SHA 均为 `e49a615482087950c3a9410e3b05a435509c804b`，最新记录仍为 2026-11-13 路线建议。该一致性只证明日志一致，不证明服务器没有新工作。
- 本地 `reports/`、协议及实现文件清单中未找到 R1 的已完成运行凭证；R1 状态记为“用户报告已启动，运行阶段与效果待核验”，不能将建议中的 200/20,000 样本等数字当成已执行配置。
- 重读 P1 自然闭环 `gate_summary.json`，确认 KF/CV/learned 三 seed 的官方指标及恢复损伤计数与既有复盘一致。

### 当前成果与边界

- 可复用工程成果：环境、数据和检测缓存、官方基线与评测、真实历史接口、共同事件、作业和结果记录。
- 已有研究证据：G2 的有限首轮位置相关空间；P1 离线改善；P1 自然闭环负结果；同 B0 状态单步相对 CV 更好而完整闭环更差。最后一项仍未建立具体因果机制。
- 尚无已证明有效且具备明确创新的新跟踪方法。FM/Gaussian/MDN 没有在本项目中完成方法效果验证；它们不是被当前 P1 试验普遍否定。
- 现有开发结果可作为毕业设计的实验平台、问题分析和对照材料；核心方法贡献与确认实验仍待完成。

### 精确下一步

- 获取服务器 R1 实际协议、运行摘要与失败记录，先核验双分支隔离和标签定义，再检查有效样本数、收益/损伤/无变化分布以及相同干预量下的简单规则对照；只有随后出现自然闭环收益，才升级为方法有效证据。
- 在报告同步前，不推断 R1 已通过工程门、完成训练或产生提升。本次仅追加状态交接记录，未启动任务、修改代码、创建 commit 或 push。

## 2026-11-19：工作区更新复盘与下一步重心

- **完成工作：** 基于 HEAD `502d7df` 阅读 R1 阶段 B、R2 P1 报告、冻结协议、审计摘要和相关实现；核对新增决策规则草案。未找到独立标注的 DeepSeek 原始对话，本次评价针对落盘建议。
- **验证证据：** R1 留出等量 83 次动作，未来标签线性 +168，简单 IoU +239，原门槛失败；R2 S2/S3/S4 救回 57/91/64、伤害 38/63/39，超过 2% 上限，保留停止结论。上述为报告与实现核对，未在本机复算服务器原始产物。
- **关键发现：** 固定事件中 829/831 个目标轨迹仍存活；既有 B0 575 次首轮正匹配中只有 158 次重连。在线读取固定提交的 OC-SORT 源码，并核对本地运行器和事件评价代码：默认 `min_hits=3`、缺失后连续命中重置及输出门，构成“正确匹配但未输出”的具体候选机制。尚未逐事件测得其占比，不将 417 次差额全部归因于输出抑制。
- **解释修正：** R1/R2 的失败是特定晋级规则失败，不是所有价值学习或分布规则无效；fallback 统计不能证明续轨贡献；三条件不足以分解完整二因素交互；汇总 HOTA 不能直接由汇总 DetA/AssA 平方根乘积作严格贡献分解。
- **产物：** `docs/experiment_review_20261119.md`，含事件链路核对 E0、B0/CV × 原输出/成熟轨迹即时输出的完整四条件 E1、后续分支与预算。同步 README 当前状态，在旧草案及更新前状态检查处增加历史说明，保留原文与本次之前的未提交内容。
- **限制：** 本次无服务器连接、无实验重跑、无模型训练；Nature 网页后续表格访问遇登录重定向，未独立重核先前 PDF 全文数字。E0/E1 是建议，尚未冻结、实现、运行；没有新的方法有效性或新颖性结论。
- **精确下一步：** 服务器先冻结新的探索性 E0 协议，零改动重放全部 8 段 B0，记录内部匹配、更新、输出和 GT 评价之间的断点；有输出抑制实例才执行预先冻结的 E1。合计实施预算 2–3 个工作日；CPU、`CUDA_VISIBLE_DEVICES=''`，产物留数据盘，不重启 FM/R1/R2 大矩阵。
- **本地检查：** `git diff --check` 通过；README、最新复盘及旧草案三份文档的本地链接均可解析；复算 R1 每动作差 −0.8554、R2 净救回 19/28/25、伤害比例 6.97%/11.56%/7.16%、B0 首轮正确但未重连差额 417，与报告一致。另读取固定版本 TrackEval 源码确认 HOTA 按阈值计算。复盘形成时仅修改文档，尚未创建 commit 或 push；随后用户明确要求提交并推送本次安排更新。

## 2026-11-19：同步远端并理解 E0/E1 下一轮实验

- 本地工作树原本干净，`git fetch` 后确认远端仅有一项新增提交 `a6dd87d`，以 `git pull --ff-only origin main` 从 `502d7df` 快进至 `a6dd87d`。新增 `docs/experiment_review_20261119.md`，并更新 README、旧 R2 草案状态说明和进度日志。
- 新路线聚焦“观测缺失后的内部匹配、状态更新、实际输出、GT 评价之间的断点”。先冻结探索性 E0 协议，对 8 段 motion-dev 的 B0 零改动回放覆盖 831 事件及其后至少 5 帧；逐事件记录存活、入池、首轮/最终配对、更新、输出门与 GT 对实际输出的评价。若证实存在匹配后输出抑制，再冻结并执行 E1 的 B0/CV × 原输出/成熟轨迹即时输出完整 2×2。E0/E1 建议合计 2–3 个工作日、CPU-only，`CUDA_VISIBLE_DEVICES=''`；旧 R2 P2/P3 不沿用，也不启动 FM/R1/R2 大矩阵。
- 从数据盘原始 `event_method_mechanism.csv` 和固定 `events.csv` 独立核对：831 事件中 B0 首轮正确匹配 575 次；这 575 次中 158 次满足重连指标，另有 1 次重连不属于首轮正确匹配集合。`src/mot_research/evaluation/closed_loop_events.py` 的重连指标要求重现帧 GT 对实际输出匹配到原 ID；`third_party/OC_SORT/.../ocsort.py` 的正常更新路径默认 `min_hits=3`，输出要求当帧有更新且 `hit_streak` 达门槛（启动期例外）。这些事实只支持 E0 的候选解释，不能把 417 次差额全部归因于输出门。
- 本轮仅同步与分析，没有冻结新协议、实现 E0/E1、重跑 tracker、运行评测或使用任何 GPU。远端新文档是执行建议，未证明新方法收益。**下一步：** 若开始实施，先把 E0 的事件分母、互斥断点分类、GT 匹配口径、零改动回放验收、固定抽样规则、预算和输出哈希写成冻结协议，再进行 B0 CPU 回放；只有 E0 观察到输出抑制实例才进入 E1。此本地补记未提交或推送。

## 2026-11-19：E0 事件链路与 E1 成熟轨迹输出规则四条件实验

### 已完成

- 按 11 月 19 日复盘，先落盘 E0 协议 `manifests/protocols/e0_reassociation_output_chain_20261119.yaml`（SHA256 `e587c07b4aa47f8f14f6b59a3837395a397920cbb5111ad4b45ce211db03eca7`）。B0 对 8 段 motion-dev 完整零改动回放，逐段与历史轨迹帧/ID 精确一致、框误差 ≤1e-4；GT 只在回放结束后用于标签。831 事件的互斥链路类别为：目标不存活 2、正检测未入池 0、未由正检测更新 242、更新后未输出 425、输出后 GT 未分配原 ID 4、无断点重连 158；重连总数仍为 159（另 1 个事件由其他检测输出而重连）。425 个更新后未输出中 424 个曾成熟输出，达到预定 E1 触发条件。运行 `/media/imc/data/mot-data/runs/e0_reassociation_output_chain_20261119/`，轻量报告 `reports/diagnostics/e0_reassociation_output_chain_20261119/README.md`。
- 在 E1 运行前落盘四条件协议 `manifests/protocols/e1_mature_reemit_factorial_20261119.yaml`（SHA256 `0aba57b6214b45b6071cbc75d5fefda6be6425f696697b424aa23e264e00b249`）。A/B 共用一次 B0 执行，C/D 共用一次 CV 执行；U 只为过去确认输出且当帧真实高分检测更新、原输出门省略的轨迹多发布检测框与原 ID，逐帧核对生成 U 不改变序列化轨迹状态。A/C 的 16 段输出均与历史 B0/CV 参考一致；B/D 分别新增 2,595/2,310 行。轨迹与来源 `/media/imc/data/mot-data/runs/e1_mature_reemit_factorial_20261119/`。
- 固定版本 TrackEval 的 `COMBINED_SEQ`：A(B0 原) HOTA 50.060 / AssA 31.663 / IDF1 49.554；B(B0 U) 50.549 / 31.649 / 49.710；C(CV 原) 51.057 / 32.624 / 49.606；D(CV U) 51.534 / 32.659 / 49.803。B−A 的 HOTA +0.489、AssA −0.014，不符合继续判据；D−C 的 HOTA +0.477、AssA +0.035、IDF1 +0.197，符合“下一轮简单基线”判据。但 B−A/D−C 的 FP +343/+328、IDSW +130/+91、Frag +102/+174，必须与收益一同报告。固定事件的五帧持续成功 A/B/C/D 为 81/328/84/328；全部逐视频数字见 `reports/feasibility/e1_mature_reemit_factorial_20261119/README.md`，原始评测在 `/media/imc/data/mot-data/runs/e1_mature_reemit_factorial_20261119_eval/`。
- 新鲜同系列 `experiment-audit` 主审阅 provisional `WARN`：主门槛、官方汇总、831/3324 行事件与参考回放均可复算，范围仅 8 段已使用的开发视频。审阅发现 E1 主运行漏存协议中的内部首轮配对辅助计数；补做只读 CV 回放及 CV 自身 ID 标签附录并经独立复核通过。固定事件 B0 首轮正配对 575/831；CV 缺失前自身 ID 有 GT 锚点 806/831，其中首轮正配对 494/806。机械比较 CV 与 B0 数字 ID 的 102/831 不是 CV 正确率。附录在 `/media/imc/data/mot-data/runs/e1_mature_reemit_factorial_20261119_internal_pairs_addendum/` 与 `/media/imc/data/mot-data/runs/e1_mature_reemit_factorial_20261119_internal_pair_labels/`，审阅记录在 `docs/audits/e0_e1_20261119/`。

### 验证、限制与精确下一步

- 新脚本编译检查通过；E0/E1 全部 CPU-only，`CUDA_VISIBLE_DEVICES=''`，GPU0 与其他 GPU 均未使用。E0 墙钟约 370 秒，E1 轨迹约 670 秒、评测约 30 秒；运行摘要均记录 Python/依赖/源码哈希、墙钟、CPU 时间与峰值 RSS。输出文件留数据盘，仓库只有协议、代码、轻量报告与审计。
- E0 分类是“首断点”而非重连失败分区；不能把 425 个无输出或 575−158 的差额都解释为同一因果机制。U 不改内部配对，HOTA 增益不能声称内部关联改善；CV 的 AssA 增益仅 +0.035 点，FP/IDSW/Frag 代价明显。8 段训练内开发集已经被先前工作使用，未做官方 val、独立种子或新颖性核查。补录内部配对是事后描述，不改变冻结 E1 判据。
- **下一步：** 保留 CV+U 作为有代价的简单强化基线。若研究下一方法，应先围绕“成熟轨迹再输出时如何降低误恢复/IDSW”做专项文献重合检查与可观察风险分析，再冻结一个最小反事实实验；不直接把 U 包装为核心创新，也不自动启动 FM/扩散/MDN 或官方 val。工作树保持未提交，未 push，供用户通过 Git 审阅记录。

## 2026-11-19：E2 再输出风险分析与两个简单门控对照

### 完成内容

- 对 E1 已冻结的全部额外输出做行级风险分析，数据盘 `/media/imc/data/mot-data/runs/e2_reemit_risk_20261119/`。CV+U 新增 2,310 行的固定 GT IoU 0.5 代理口径为 2,061 TP/249 FP；其中 `score < 0.8` 的 1,390 行含 227 FP，`score >= 0.8` 的 920 行含 22 FP。该阈值是看过同一开发集标签后选择的，属于探索。
- 核查 OC-SORT、Deep SORT、ByteTrack 官方实现，确认连续命中确认、置信度分层与再激活均有成熟先例；E2 不提出新方法主张。随后冻结 `manifests/protocols/e2_reemit_guard_20261119.yaml`（SHA256 `479e2e4203ac31be867620b9a7bb1dac7fe495e90051de9dfa4265f369dc131f`），只筛选 E1 CV+U 新增行：E 为分数≥0.8，F 为当前连续命中≥2，C 原行全保留，不重跑或改变 tracker 内部状态。
- 官方 TrackEval 聚合：C 原输出 HOTA/AssA/IDF1 为 51.057/32.624/49.606，IDSW/FP 为 725/427；D 无门控为 51.534/32.659/49.803，816/755；E 分数门控为 51.356/32.688/49.761，764/469；F 连续命中门控为 51.312/32.647/49.708，774/527。E/F 均达到预写的开发集效用门：相对 C 三指标增加，相对 D IDSW/FP 减少；但 E/F 的 HOTA 低于 D，且相对 C 仍有额外 IDSW/FP。固定 831 事件五帧持续成功 C/D/E/F 为 84/328/167/89。完整逐视频和其它指标在 `reports/feasibility/e2_reemit_guard_20261119/README.md`；原始轨迹与评测在 `/media/imc/data/mot-data/runs/e2_reemit_guard_20261119/`。
- `experiment-audit` 新鲜同系列只读审阅 provisional `WARN`：73,658 行 C 完整保留，E/F 新增 920/1,056 行与规则精确一致；官方汇总和 831 事件复算一致。警告针对同一开发集 GT 风险标签参与阈值选择、缺少独立确认，以及未提交协议的冻结时间只能由文件时间/哈希支持。审阅记录 `docs/audits/e2_reemit_guard_20261119/`，trace 在 Git 忽略的 `.aris/traces/experiment-audit/2026-11-19_run01/`。

### 验证、限制与精确下一步

- 两个新脚本编译通过；E2 CPU-only，`CUDA_VISIBLE_DEVICES=''`，GPU0 与所有其他 GPU 均未使用。E2 输出摘要 SHA256 `8cad3a38720d8bb40df5c65a8fa092cc35e3356b88dab20facb30b396d80627f`，风险行表 SHA256 `b8887cf3589ad29a768c8e199365e4fb3111fb54c8883346a467b9dc8de73273`。数据盘产物 11 MB + 308 KB；未复制权重或数据到 Git。`git diff --check` 通过。
- 本轮只是一组同视频、同检测的输出门控探索；新增行 TP/FP 是自定义代理，不能与官方 FP 对号入座。不能声称内部匹配改善、阈值最优、独立验证或新颖性。E 保留为下一轮简单基线，当前 U 无门控仍有更高 HOTA；两者形成明确风险收益对照。
- **下一步：** 停止在这 8 段上继续调输出阈值。若要继续做毕业设计方法，先用 train-fit 定义一个针对重现身份可靠性的机制和最小反事实，冻结 C/D/E 这几个强简单对照与停止门，再在未参与该规则选择的范围做确认；不自动启动大模型训练或官方 val。当前工作树保留未提交、未推送，供 Git 审阅记录。

## 2026-11-19：E3 短缺失空间支持 fit 实验，未通过晋级门

### 已完成

- 按 E2 下一步，核对 R1 已固定的 24 段 train-fit / 8 段 train-heldout、检测缓存和 CV 回放接口；检索 ConfTrack、ByteTrack 等置信度与空间关联先例，明确本轮不是新颖性主张。先冻结 `manifests/protocols/e3_short_gap_support_20261119.yaml`，SHA256 `5bcb1ea1d12548bc253ed32deb1824cd3eb109bf80c206c256e2db94cf67a86d`，再运行 24 段 fit。规则 G 在 E 的分数≥0.8 基线外，仅补当前分数 0.6–0.8、距同 ID 上次原输出≤5 帧、检测框与上次原输出框 IoU≥0.5 的成熟轨迹；C 原输出、D 无门控 U、E 分数门控同台。所有条件共用一次 CV tracker 状态，只改变输出。
- 24 段共 25,328 帧、C 原输出 182,933 行；D/E/G 分别新增 2,854/1,458/2,045 行。固定 TrackEval 汇总 HOTA C/D/E/G 为 59.790/60.110/60.011/60.061；AssA 为 41.218/41.286/41.282/41.285；IDF1 为 58.368/58.497/58.471/58.491；IDSW 为 928/1001/977/979；官方 FP 为 415/745/502/586。G−E HOTA +0.050 低于冻结的 +0.100 最小收益，FP +84 高于冻结的 +50 上限；尽管 21/24 段 HOTA 略升、AssA/IDF1 略增，**fit 晋级门 FAIL**。按停止规则未运行 8 段 heldout、未改阈值。逐视频表和边界见 `reports/feasibility/e3_short_gap_support_20261119/README.md`，原始产物在 `/media/imc/data/mot-data/runs/e3_short_gap_support_fit_20261119/`。
- 新鲜 `experiment-audit` 同系列只读审阅 provisional `WARN`：源/输出哈希、96 份四条件轨迹精确嵌套、2,854 条新增行规则、官方数值与门槛均独立复算。审计发现脚本在每段输出后、全部输出完成前对 GT 文件计算 SHA256，违反冻结协议 `GT_read_only_after_outputs_complete` 的字面时间要求。没有 GT 标签解析或规则泄漏证据，但偏离必须保留；详见 `docs/audits/e3_short_gap_support_20261119/`。已执行脚本不事后改写，未来同类协议应在全部轨迹落盘后才计算 GT 哈希。

### 验证、限制与精确下一步

- 脚本编译通过，协议与来源哈希核对通过；fit 墙钟约 1,199 秒，CPU 核时约 0.333 小时，峰值 RSS 458,884 KiB。运行摘要 SHA256 `24aa6db797fc3eef9a52e8513624c1f9e5fa8fe7f74a2117d22d4e9ef8752507`。`CUDA_VISIBLE_DEVICES=''`，GPU0 与其他 GPU 均未使用。heldout 目录不存在；`git diff --check` 通过。
- 24/8 划分先前用于 R1，E 的 0.8 门槛也来自已看过 GT 风险标签的 motion-dev。E3 只说明这条固定 G 规则在 fit 上未满足预写收益/代价门，不能否定所有时空证据或确认 E 的泛化。G 只改输出，不修复内部匹配；文献重合高，不可包装为毕业设计方法贡献。
- **下一步：** 停止 E3 这一输出补回候选并保留阴性结果。下一阶段若继续研究身份问题，应围绕剩余未更新/错匹配事件定义一个直接干预关联或状态写入的最小反事实，先限定动作与先例，再冻结与 C/D/E 的对照；不要在相同 fit 上调本次阈值、启动 E3 heldout 或自动使用官方 val。工作树未提交、未推送，供用户通过 Git 审阅记录。

## 2026-11-19：E0–E3 主张收缩与 E4 正确再关联特权反事实

### 完成内容

- 使用 `result-to-claim` 新鲜同系列审阅 E0–E3，结论 provisional `claim_supported=no`：成熟轨迹即时输出能改善开发集可见连续性与部分 HOTA，但按构造不改变内部配对；E2 的分数门控有代价，E3 的短缺失空间规则未过 fit 门。U/G 作为身份方法候选停止。决策写入 `docs/e0_e3_claim_gate_20261119.md`、`findings.md` 与 `CLAIMS_FROM_RESULTS.md`。
- 为回答剩余错配是否有值得研究的空间，冻结 E4 GT 特权局部五帧反事实：从 E3 C 原输出与 GT 选出成熟轨迹重现缺口，每段按固定 SHA256 最多取 50 个候选；正常 CV+E 与一次强制正确一对一配对从同一预帧状态分叉，后四帧恢复原关联和 E 输出。这个动作仅用于构造性 headroom，不是可部署方法，也不产生官方完整序列 TrackEval 指标。
- E4 首次、`retry1`、`retry2` 分别在工程验收中因 OC-SORT 原地修改共享检测数组、全局出生 ID 计数器串扰、评价锚点误用 E 而失败；各失败目录保留错误、部分进度及当时执行脚本。修复分别写入新协议，最终 `manifests/protocols/e4_oracle_association_headroom_20261119_retry3.yaml`（SHA256 `1e286bee37b6fc0aec90b865f23df8aecab56f568be1218774adff2647208068`）完整运行，未覆盖失败产物。
- E4 retry3 覆盖 24 段 train-fit：1,903 个候选缺口、固定选中 1,073 个；617 个原回放已由正检测更新、2 个不符合成熟定义，余下 454 个有效错配事件。GT 特权配对后的五帧目标同 ID 正确输出净增 1,426 帧（每事件 +3.141），全锚点净增 1,643 帧（每事件 +3.619）；目标受损 9/454，其他锚定身份受损事件 37/454。五项预写 headroom 门均 `PASS`，完整逐视频表见 `reports/diagnostics/e4_oracle_association_headroom_20261119/README.md`。成功运行 `/media/imc/data/mot-data/runs/e4_oracle_association_headroom_20261119_retry3/`，摘要 SHA256 `628e979e86a0478f15f69df2a040192986d84fc0044b83b8e801bc71e772f7dd`。
- `experiment-audit` 新鲜同系列 provisional `WARN`：原始事件哈希、1,903/1,073/454 分母、目标/全锚点计数、正常分支逐帧回放与门槛均复核；独立重放一个 oracle 事件吻合。454 个五帧窗口对应 2,270 次暴露、1,750 个不同视频帧，其中 387 个帧被多次使用；全部 oracle 轨迹未逐帧归档，逐项独立复算仍需重跑。审阅见 `docs/audits/e4_oracle_association_headroom_20261119/`。随后 `result-to-claim` 给出的 provisional 判定仅为条件化 GT 特权短程 headroom `yes`、信心中等，见 `docs/e4_claim_gate_20261119.md`；不能升级为在线算法、完整序列指标或新颖性。

### 验证、限制与精确下一步

- E4 脚本编译通过；成功运行 24 段父回放与 E3 C/E 逐帧帧号/ID 精确、框误差≤1e-4，五帧正常分支同样一致。454 个事件键唯一，24 份 JSONL 哈希与摘要相符，独立加总重得 +1,426/+1,643、9/37；`git diff --check` 通过。retry3 墙钟约 1,528 秒、CPU 核时约 0.424 小时、峰值 RSS 463,212 KiB；`CUDA_VISIBLE_DEVICES=''`，GPU0 与其他 GPU 均未使用。
- 分母先由 GT 与 C 定义，再条件化到正常回放失败；强制配对本身读 GT，且只测相互可重叠的局部窗口。不能把 454/1,903 当自然错误率、把每事件收益外推成 HOTA、把“headroom”当数学最优上界，或推断线上可观察特征足以选对。未跑 8 段 train-heldout、motion-dev 或官方 val，也未训练新模型。
- **下一步：** 只设计并运行一个锁定的**非 GT 信息源**实验：从当前/过去图像裁剪提取固定廉价外观表征，在全部在线可观察候选中选择至多一个一对一纠正，与 CV+E 和配平干预预算的简单 IoU/margin+检测分数规则比较；24 段 fit 定唯一阈值，8 段 train-heldout 锁定后一次评测。若留出集全锚点净收益和损伤不能胜过最强简单对照，停止身份关联候选；不在留出集反复调参，不启动 FM/MDN 或官方 val。工作树保留未提交、未推送，供用户通过 Git 审阅。

## 2026-11-20：E5 非 GT 外观选择器配平实验，fit 门失败

### 已完成

- 按 E4 的下一步，先固定 `manifests/protocols/e5_nonoracle_appearance_local_20261119.yaml`（SHA256 `62b3b98f875cad1d3610bdc28f91e359edfe3b53ffc3585ec82e87ec5c8a3942`），再运行 `scripts/run_e5_nonoracle_appearance_local.py --partition fit`。候选只依赖原 CV 的 C 输出、检测缓存和当前/过去图像；每段按固定 SHA256 最多取 30 个首次可观察缺口。HSV 裁剪外观与简单 IoU/检测分数对照在同一事件、同一预帧状态上各强制一次一对一首轮配对，后四帧恢复 CV+E；GT 仅在全部动作及原始分支轨迹落盘后用于评分。
- 24 段 train-fit 共有 1,515 个可观察首次缺口，固定选中 664 个；87 个未过外观门槛，1 个目标不成熟或不存活，**576 次配平动作**，其中 47 次选出不同检测。五帧全锚点净正确帧相对原 CV+E：几何 −1,317、外观 −1,323，外观−几何 **−6**；其他锚点受损事件几何 420、外观 422。目标有历史 GT 锚点 529 次，当帧有目标 GT 正检测 233 次，选中正检测几何 102、外观 99。预写 fit 门要求外观−几何每动作至少 +0.10 帧且其他锚点损伤不更多，两项均失败；动作量与分歧量门槛通过。**fit 研究门 FAIL**，按协议未运行 8 段 train-heldout、未调阈值。
- 完整逐视频表、方法和范围见 `reports/feasibility/e5_nonoracle_appearance_local_20261119/README.md`；原始产物及两支五帧逐事件输出在 `/media/imc/data/mot-data/runs/e5_nonoracle_appearance_local_fit_20261119/`，摘要 SHA256 `7ec8d4dde1b2d041f100bb150abf99289386553b34093e2c5074e8762a3ebdbb`。新鲜同系列 `experiment-audit` provisional `WARN`：24 份原始/评分文件及来源哈希吻合，全部 576 个事件由另一套 IoU/匈牙利实现独立重算，0 处不一致；WARN 针对拟合集、重叠局部分支和无完整序列指标。审计见 `docs/audits/e5_nonoracle_appearance_local_20261119/`。`result-to-claim` 新鲜同系列审阅给当前外观优于简单规则主张 `no`，拟合门失败判定信心高；决策见 `docs/e5_claim_gate_20261120.md`、`findings.md`、`CLAIMS_FROM_RESULTS.md`。

### 验证、限制与精确下一步

- 执行脚本编译通过；父回放逐帧与 E3 C/E 帧/ID 一致、框误差≤1e-4。24 段原始/评分文件和运行摘要哈希通过独立审计，留出目录不存在；`git diff --check` 通过。fit 墙钟约 1,420 秒、CPU 核时约 0.395 小时、峰值 RSS 481,312 KiB。`CUDA_VISIBLE_DEVICES=''`，物理 GPU0 与其他 GPU 均未使用。
- 只对哈希选中的 664 个可观察事件尝试分支，且动作触发由外观置信度决定；576 个窗口可重叠，不能当成独立视频重复。两条强制规则都明显伤害原 CV+E，不能据此概括所有外观特征无用、所有几何方法更优，或推断完整序列 HOTA/AssA/IDF1。E4 的 GT 特权收益不能转移为 E5 的非 GT 收益。协议落盘和运行时间有本机记录，但未提交协议无法独立证明预注册时间。审阅为同系列 provisional；通用 `evidence_check.py` 不可用。
- **精确下一步：** 停止当前固定 HSV 选择器，不运行它的 heldout、不在同一 fit 调门槛或启动 FM/MDN。先对 47 个两规则分歧动作与双方共同损伤做只读机制分析，区分正确目标正检测是否存在、原配对是否已正确、颜色相似导致的混淆与强制动作本身的损伤；只有找到可在线观测且与当前规则实质不同的机制，才拟定新协议和新 fit 门。若没有新机制，暂停这条身份修复分支。工作树保留未提交、未推送，供用户通过 Git 审阅记录。

## 2026-11-20：E5 失误只读拆解与正常首轮配对补录

### 完成内容

- 在查看全量事后分组前登记 `manifests/protocols/e5_readonly_error_analysis_20261120.yaml`（注明已看过一个样例行），对 E5 原始 576 个动作进行只读拆解；`scripts/analyze_e5_errors.py` 复核 E5 各段原始/评分文件哈希和汇总，并将 47 个分歧、414 个两规则均损伤其他锚点的事件索引保存在数据盘。529 次同选检测的两支五帧输出逐项相同；47 次分歧的外观−几何正确帧差为 14 次正合计 +47、13 次负合计 −53、20 次零，净 −6。
- 为消除原始 E5 未保存首轮配对的限制，另登记 `manifests/protocols/e5_baseline_pair_trace_addendum_20261120.yaml`（SHA256 `287a29d01bf91414480dd331db9da9e75f689b9b74e6f77a3fe7c19670185e33`），用 `scripts/derive_e5_baseline_pair_trace.py` 对 24 段原 CV+E 做无 GT、无强制动作的只读重放，逐帧与 E3 C/E 的 ID/框核对，再对 576 个事件补录正常首轮配对。事后连接与标签复核脚本为 `scripts/summarize_e5_pair_trace.py`、`scripts/classify_e5_error_labels.py`。
- 576 次中 47 次无历史目标 GT 锚点；另有 107 次锚定目标当帧不在 GT、64 次当前无 IoU≥0.5 的高分检测、125 次有重叠检测但匈牙利全局匹配分给别的 GT。故“无被分配目标正检测”的 343 次不是 343 次检测器漏检。余下 233 次有已分配正检测：正常首轮已配给目标 121、配给别的轨迹 105、未配对 7。两规则选中的检测在正常首轮已属于其他轨迹分别为几何 567/576、外观 566/576；在 414 次共同其他锚点损伤中，两个分支各有 400 次覆盖一个与检测 GT 身份的历史 C 锚点一致的原配对，交集 398、并集 402。这是动作冲突的直接证据，但不能独自解释全部五帧损益。
- 完整表、定义、限制与下一步见 `reports/diagnostics/e5_error_analysis_20261120/README.md`。机器产物位于 `/media/imc/data/mot-data/runs/e5_readonly_error_analysis_20261120/` 和 `/media/imc/data/mot-data/runs/e5_baseline_pair_trace_addendum_20261120/`，后者原回放 `summary.json` SHA256 `c3795d00fa85ab0fdae90fb2d8fc88c987bc40f1c6eb8057f88d4cddb51488f0`、连接摘要 SHA256 `b1feb884612d188e6299ab5edb5ee7feb15e0396a697e013273648bcfd4e6fd0`。新鲜同系列 `experiment-audit` provisional `WARN`：576 个唯一事件连接、来源哈希和五帧评分独立复算一致；警告针对拟合集事后范围与因果措辞，见 `docs/audits/e5_error_analysis_20261120/`。

### 验证、限制与精确下一步

- 四个诊断脚本均编译通过；正常父回放 24 段逐帧与 E3 C/E 匹配，全部 576 个事件键、所选检测 ID 与保存的 E5 文件相同；独立抽样 CPU 回放核对了一例事件全部 7 个首轮请求框/分数与检测 CSV。细分标签文件 `positive_label_and_displacement_check.json` SHA256 `e8d67b290494938ad79732280cdfab7b241fd2ded61dba288eae959cf6b6ad66`。首轮补录墙钟约 1,153 秒、CPU 核时约 0.320 小时、峰值 RSS 485,052 KiB。所有执行均设 `CUDA_VISIBLE_DEVICES=''`，物理 GPU0 和其他 GPU 均未使用；E5 heldout 仍不存在。`git diff --check`、Markdown 本地链接和审计 JSON 解析通过。
- 576 个五帧窗口可能重叠；“其他锚点受损”两支可能是不同 GT，审计在 414 次共同受损中发现 26 次受损身份集合无交集。`zip(高分 det_id, 全部缓存行)` 的索引写法假设高分行在低分行前；本轮 576 个动作帧的高分 ID 顺序均经直接 CSV 检查，261 帧含低分行且无反例；未来若换缓存需先修复此输入假设。首轮请求框只在一例独立重放中全量核对，不声称 576 次请求框都被逐项复核。GT 事后标签不能变成在线触发规则，覆盖已有正确首轮配对与五帧损伤也不等于完整因果归因。
- **精确下一步：** E5 当前选择器和留出集继续停止；不在同一 fit 根据上述 GT 分组调阈值，不凭此启动 FM/MDN 或官方 val。当前没有已验证的在线安全触发信号，身份关联分支暂缓。若后续要继续，先从独立来源提出实质不同的可观察触发或允许拒绝动作的机制，并单独冻结新协议、简单对照和 fit 门；未来复用检测缓存代码前修复高低分行索引假设。本轮工作树保留未提交、未推送，供 Git 审阅记录。

## 2026-11-20：两周整体进展与方向收束复盘

- **完成工作：** 在本地 HEAD `cdac367`、初始干净工作树上，核对 E0–E5 报告、协议、主张决策、审计摘要及 E5 候选/选择和 E4 强制配对实现；结合既有 P1/R1/R2 评估整体研究进展。没有连接服务器、重跑原始产物或新开实验。
- **积极成果：** E0 将匹配更新后无输出与真实错配区分；CV 是较强简单对照；CV+分数门控 E 在 8 段 motion-dev 与不重叠的 24 段 fit 上分别有约 +0.300/+0.221 HOTA，同时保留 IDSW/FP 代价。E4 支持 GT 条件化的一次正确关联有五帧收益，但不支持可部署方法。工程与诊断平台可复用，尚无已确认的新方法主线。
- **关键解释：** E5 排除当前已与目标配对的检测，外观门通过后强制选择替代检测；121/576 次正常首轮已正确，529/576 次两个选择器同选，47 次分歧中仅 5 次注册正检测在替代池内。共同动作损伤大于 HSV 与几何差异，不能扩大为外观信息或关联学习普遍无效。旧 STOP 结论不变。
- **核对数字：** 529/576=91.84%；121/576=21.01%；567/576=98.44%；E4 全锚点净帧 1643/454=3.619；E3 E−C 由报告舍入值复算约 +0.221 HOTA。这些只是已报告数据的算术核对，不是本机独立实验复现。
- **产物：** `docs/research_status_review_20261120.md`；README 增加整体复盘入口。文档列出成果层级、负结果边界、E4→E5 的触发条件差异、开发与确认的区分，以及最多三个待文献核查的不同研究问题。
- **限制：** 本轮是现有证据复盘，未进行新一轮文献检索、创新审查或模型验证；候选问题不能当作新颖性承诺。E5 heldout 此次未运行不代表该划分从未被 R1 使用；现有开发数据不能重新声称独立确认。
- **精确下一步：** 收束当前局部规则链，先为最多三个机制不同的候选核查近邻工作、公开代码、信息来源、强简单对照和可证伪小实验，再选一条实现；不默认追加 E5 修补或 FM 训练。按要求不提交、不推送，保留可审阅文档变更。

## 2026-11-20：结合实验负结果的文献发散与最小验证设计

- **完成工作：** 采用 paper-search 与 hypothesis-generation 工作流，运行三组关键词、六源 API 检索，逐项阅读去重结果的可用摘要；另定向查阅原始论文及作者仓库。整理 3 项 API 保留记录与 15 项影响选题的补检材料，核查 MOTIP、Deep OC-SORT、BUSCA 文档及 LA-MOTR 代码入口。只发送通用研究关键词，没有上传实验数据。
- **实质发现：** MOTIP 已有历史遮挡/身份交换增强；MOTIP2 已加入空间相关身份交换；2019 exposure-bias 与 2022 event-aware 工作已有自身错误或模拟候选训练。HMP、LiAM-SAM、SAM-Deep-EIoU 分别限制了泛化的可靠记忆、生命周期记忆及选择性掩码验证创新主张。故没有把“真实错误训练”“置信度写入”直接认定为新颖。
- **建议：** 首先验收固定检测下的深度外观对照与 MOTIP 官方推理，再验证竞争身份污染的结构化训练假设；允许保持原配对的冲突集合决策为低成本备用，可靠记忆/分割与 FM 暂缓。明确同检测比较、完整序列评价、其他身份损伤、配平增强、数据/预训练泄漏、视频级重复与开发预算；不撤销旧 STOP。
- **产物：** `调研/研究方向发散_2026-11-20/方向评估与最小验证方案.md`、同目录 `allinone.md`；README 增加入口。原始 API JSON/错误日志仅在忽略目录 `local/research_20261120/`。MOTIP 训练文档 blob `63933e23ebc3fb9b6ed515cdd48a8c1a0a17a5c4`，BUSCA README blob `0c9b1686c78fae619857d84425f731f3d78f3677`，不混称仓库版本或模型哈希。
- **验证证据：** API 原始 12 条、去重 6 条、语义保留 3 条；API 有限流/解析失败，错误原文已归档。代码核查仅到文档/链接层：BUSCA 训练章节仍 Coming soon，LA-MOTR 入口返回 404，MOTIP2 未核实可用官方代码/权重。未下载权重、安装环境、运行推理或训练，没有使用任何 GPU。文档本地链接与 `git diff --check` 经检查。
- **限制：** 这不是系统综述或完整新颖性审查，2026 部分工作仅预印本；外部论文指标均不是本项目复现。训练日程是规划预算，显存/时长未测。官方训练权重可能见过本项目内部划分，不能用于宣称内部留出泛化。没有已经证实的新方法。
- **精确下一步：** 冻结 S0/S1 执行协议：选定官方特征/模型版本，审计权重训练数据，固定检测与输出政策，列出单视频验收和同检测深度外观对照；随后再配置隔离环境并开展服务器推理。根据新基线自然错误决定是否训练候选 A，不能直接把调研候选转成完整训练清单。本轮保留工作树，未提交、未推送。

## 2026-11-20：服务器执行就绪性检查

- **完成与证据：** 逐项检查方向评估文档，确认其为研究设计，尚缺第三方 commit/权重锁定、输入清单、完整对照配置、适配脚本、运行命令和可执行验收条件；在文首明确标记“尚不能直接作为服务器实验手册”。
- **限制：** 本轮未补齐上述实现，也没有执行环境安装、模型下载或服务器实验；不能把调研中列出的 S0/S1 日程当成已验收操作步骤。仅修改 Markdown，`git diff --check` 通过。
- **精确下一步：** 先完成 S0/S1 专用执行手册、冻结配置和必要适配脚本，区分本地可核验部分与必须在服务器完成的 CUDA/权重验收，再交付逐步命令。用户当前可盘点 GPU 占用、磁盘、驱动和现有数据路径。未提交、未推送。

## 2026-11-20：S0/S1 A2A 任务书、固定设计与外观核心代码

- **用户分工：** 本地仅补核心方法/代码与任务定义，服务器 agent 实现详细脚本和环境；通过 GitHub 仓库中的文档、配置、代码和结果交接。没有启动其他 agent、发送远程消息或访问服务器。
- **完成内容：** 新增 `docs/a2a/S01_SERVER_TASK.md`、`docs/a2a/s01_server_return.md`（NOT_RUN 模板）、`manifests/protocols/s01_visual_association_handoff_20261120.yaml`。设计锁定 G=CV+E、Z=接入但权重零、L=最近深度特征、M=EMA 深度特征，L/M 权重 0.25、EMA 旧记忆权重 0.9；固定首轮注入，保持检测/输出/后续关联不变。不训练 A/B 或 FM、不跑旧 heldout 或 val/test。运行前完整 commit、权重/预处理哈希仍由服务器按规则补齐，不冒称运行协议已全部验收。
- **核心代码：** `src/mot_research/association/appearance_core.py` 提供同掩码筛选检测 ID/框、无效特征显式回退、零权重恒等分数融合、严格 begin/finish 帧顺序的 last/EMA 记忆；记忆按真实最终匹配（含出生）写入，删除清除、缺失保留。没有实现图像网络、全量回放器或新训练方法。已通过 GitHub 原始源码核查固定 OC-SORT 的分数插入点，来源 blob `78111b75419b761d63f35dc1b2301230e7e209c5`。
- **验证证据：** `tests/test_appearance_core.py` 的 11 项 unittest 全部通过，覆盖高低分交错 ID、重复/非法 ID、无效与超大特征、零权重、竞争配对排序、无效边、因果记忆、原子失败/重试、删除/缺失、EMA 与空输入。使用本机捆绑 Python 3.12.14 / NumPy 2.3.5，`CUDA_VISIBLE_DEVICES=''`；另验证 Python 3.10 AST 语法兼容，不声称已在服务器 Python 3.10 运行。PyYAML 6.0.2 仅安装到忽略的 `local/s01_validation_deps` 用于配置检查，没有改变项目依赖。
- **协议核查：** R1 划分文件哈希仍为 `6b601deb6e5aebe3d1cc7449170c00367505b4d5c1dca25cc2a36eba3bb43fde`，24 个唯一 fit 视频；按新协议固定哈希选得 pilot 为 `dancetrack0051/0016/0072/0052`。协议 SHA256 `f99c994a2ab622f3e6f7b1156a1b94410ab53c1e79275aa3076e6e57700ffa5c`；YAML/组配置断言、相对文档链接与 `git diff --check` 通过。
- **限制：** 无实际检测/图像、权重提取、GPU、完整 tracker 或 TrackEval 验收；单元测试是工程证据，没有新研究指标。官方 MOTIP 与固定检测外观分支分开验收，一个依赖失败不阻塞另一个。当前外观公式是简单基线，不是 Deep OC-SORT 全系统复现，也不代表候选 A/B 创新实现。完整命令和集成测试由服务器 agent 补充。
- **精确下一步：** 用户将本批工作树同步到 GitHub 后，让服务器 agent 从任务书开始，自主固定运行身份、配置隔离环境、实现约定的提取/回放/汇总入口并完成 S0 工程门；随后按协议运行四段 pilot 与全部 24 段固定开发对照，将完整结果填入回传模板和进展日志。CPU/GPU 预算耗尽保留 partial 并回传，不自动扩展研究范围。遵循 AGENTS.md，本轮未提交、未推送，未声称 GitHub 已同步。

## 2026-11-20：拉取 S0/S1 远端安排并核对服务器就绪性

- **完成内容：** 工作树原本干净，执行 `git fetch origin main` 与 `git pull --ff-only origin main`，从 `cdac367` 快进到 AmazeZhang 的 `7ac7261`。阅读 S0/S1 任务书、协议、回传模板、研究状态评估、核心代码与测试；修正任务书中已过时的“尚未推送”交接描述。当前本地修改仅为任务书这一说明和本进展记录，未提交、未推送。
- **安排理解：** S0 先锁定运行版本、输入与官方 Deep OC-SORT DanceTrack 外观提取器/权重来源、SHA256、预处理及环境；用 `dancetrack0027` 第 1–200 帧验证 G/Z 与旧 E3 E 的工程等价，MOTIP 官方单视频推理单独验收。S1 在同一固定检测与 CV+E 输出下比较 G（无外观）、Z（零权重接入）、L（最近特征）、M（EMA 特征）：先四段 pilot，再 24 段 train-fit，按协议回传逐视频与汇总指标、受影响配对及成本。此次不训练新方法，不跑旧 E5 heldout 或官方 val/test；物理 GPU0 始终禁用。
- **验证与证据：** 当前 `HEAD=7ac72619515fcd30c4dc5fe29facf5197585bcbf`；协议 `manifests/protocols/s01_visual_association_handoff_20261120.yaml` SHA256 `f99c994a2ab622f3e6f7b1156a1b94410ab53c1e79275aa3076e6e57700ffa5c`；R1 划分哈希与协议一致，24 段 fit 和 pilot `dancetrack0051/0016/0072/0052` 核对一致；检测清单、E3 fit 参照与 `dancetrack0027` 图像/检测缓存均存在。以 `CUDA_VISIBLE_DEVICES=''` 和现有 `mot-det` Python 3.10 环境运行 `test_appearance_core.py`，11 项全部通过。OC-SORT 构造函数会重置全局出生 ID 计数器，和逐视频独立回放的要求一致。未使用任何 GPU。
- **限制与精确下一步：** 运行身份锁文件、特征提取器、集成回放与评测入口仍待实现，回传模板仍是 `NOT_RUN`；以上检查不等于 S0/S1 实验完成。下一步按任务书先完成 S0 的来源/权重/环境锁定与最小工程门，确认 G/Z 逐帧等价后再启动 S1 pilot 和 24 段 fit。所有大型产物放 `/media/imc/data/mot-data`，只在空闲的物理 GPU1–7 上做 CUDA 工作。

## 2026-11-20：S01 S0 单视频工程验收

- **完成内容：** 官方 Deep-OC-SORT 与 MOTIP 固定 commit 并检出到数据盘，下载各自 DanceTrack 权重并记录 SHA256；创建隔离外观/MOTIP Python 3.12 环境，保留现有 Python 3.10 回放环境。新增外观缓存入口、S01 固定对照回放入口、OC-SORT 源 det_id 窄补丁及四项集成测试；运行锁放 `manifests/runtime/`，大型产物放 `/media/imc/data/mot-data/runs/s01_visual_association_20261120/`。核心与集成共 15 项测试通过。完整表及来源见 `reports/feasibility/s01_visual_association_20261120/README.md`。
- **工程验收：** `s0_smoke2` 的 200 帧 1,542 条特征有效，前 100 键缓存/直接重算一致；`s0_visual_smoke1` 中 G 与归档 E3 E 的 1,504 行帧/ID 一致、框差≤1e-4，Z 与 G 的首轮配对/最终更新/输出逐帧一致；L/M 均实际进入非快路径加分并发生各 2 帧自身基准首轮配对变化。MOTIP 官方 `submit` 在同一 train 视频只读视图上跑完 200 帧，1,673 行合法输出，峰值监测 1,339 MiB。两分支均未加载 GT 计算研究指标，CUDA 仅显式使用物理 GPU1，GPU0 未使用。
- **失败与限制：** 首次缓存直接检查因单张与批量 FP32 数值差异超容差停止，首次 G 回放因无记忆模式回调标记错误提前停止，失败目录保留；修复均以新 run_id 重跑。MOTIP 首次运行自动下载的 ResNet50 权重已迁移数据盘，第二次锁定后重跑。官方高维梯度全套测试未完成，只记录通过的前向与前五组梯度。S0 是工程门，S1 pilot/24 fit 与 TrackEval 尚未运行，不能主张外观提升或新方法有效。
- **精确下一步：** 为四段固定 pilot 创建完整输入/代码/权重运行锁并提取全视频特征，四组独立跟踪回放；核对 G/Z、特征记录和资源预算后继续全部 24 fit。轨迹与 trace 先落哈希，GT 只在后续独立评测阶段读取。当前工作树未提交、未推送。

## 2026-11-21：S01 四段 pilot 完成，继续全部 fit

- **完成与证据：** 固定四段 `dancetrack0051/0016/0072/0052` 共 5,772 帧，GPU1 上顺序提取 32,942 条有效特征，0 无效，每段前 100 键缓存/直接重算通过；CPU 独立回放 G/Z/L/M 全部完成。G 与历史 E3 E、Z 与 G 的工程门在四段均通过。轨迹和 trace 的 32 个哈希先落 `s1_pilot_evaluation1/frozen_inputs.json`（SHA256 `122e4be6e18db1915980a1017ceff3748f5d85e4a5d896292c291e949f312aa4`），之后 TrackEval 完成；摘要 SHA256 `997202cdd6646d56faf1f8bcf3a0e8b5844cb85fd42464885366a8277a083e71`。
- **pilot 描述值：** COMBINED_SEQ HOTA G/Z 52.78、L 56.12、M 61.48；AssA 31.58/35.72/43.21，IDF1 49.56/53.85/59.21（G/Z、L、M）；L/M 各有 22/24 帧自身无外观首轮配对变化。完整逐视频与成本见 `reports/feasibility/s01_visual_association_20261120/README.md` 和数据盘 `s1_pilot_evaluation1/summary.json`。这是复用 train-fit 的描述性基线，权重训练重叠未排除，不能据此主张泛化或新方法有效。
- **资源与下一步：** pilot 特征抽取约 168 秒墙钟，四组跟踪 CPU 核时合计约 1.14 小时，远低于 24 GPU 小时/96 CPU 核小时预算。根据预写规则，工程门通过后无论 pilot 指标方向都继续全部 24 段；已预登记其余 20 段的 19,556 帧输入哈希，并启动 `s1_remaining20_features1` 与独立 `s1_full_tracking1` 队列。每段状态和日志单独保存，失败不会覆盖其他段；完整 24 段评测尚未运行。GPU0 继续禁用，未提交、未推送。

## 2026-11-21：S01 全部 24 段 fit 完成、重评与完整性审阅

- **完成与证据：** 固定 24 段 DanceTrack train-fit 共 25,328 帧，物理 GPU1 顺序提取 186,676 条有效 FP32 外观特征、0 无效；四组 CPU 闭环均通过工程门。24 段 G 轨迹与归档 E3 E 逐字节相同，24 段 Z 与 G 逐字节相同。L/M 分别在 132/138 帧实际改变首轮配对集合。权威评测 `s1_full_evaluation2/summary.json` SHA256 `b3585deb2eebc5132ac898478a69d8bdb803f9b989c0bdaf8c88ea0bf6ddabb0`，`frozen_inputs.json` SHA256 `ed50243913084d3df2840423feb2bb3ffb3b010667dbc8cf4ebf8d483340fcc2`，评测运行锁 `manifests/runtime/s01_visual_association_s1_full_eval2_20261121.json` SHA256 `473a092e59f06033419f2bf2f145e5476e871f9fdbc923c2b721c9d0b7fab460`。192 个轨迹/trace 文件和 24 个特征缓存哈希先冻结，再读 GT 评测；重评锁还核对 TrackEval 本地补丁、46 个 Python 源文件、投影脚本及 24 个 GT 文件。原始结果均在 `/media/imc/data/mot-data/runs/s01_visual_association_20261120/`。
- **描述性结果：** TrackEval COMBINED_SEQ HOTA G/Z `60.01`、L `60.74`、M `62.47`；AssA `41.28/42.32/44.60`，IDF1 `58.47/59.33/61.03`（G/Z、L、M），M−G IDSW `−75`。M 对 G 的逐视频 HOTA 18 段上升、6 段下降。pilot M−G HOTA `+8.70` 点在完整 24 段收缩为 `+2.46` 点。完整逐视频表、来源与限制见 `reports/feasibility/s01_visual_association_20261120/README.md`；S0/S1 完成事实、环境和路径已填入 `docs/a2a/s01_server_return.md`。
- **重评原因与完整性：** 首次全量评测 `s1_full_evaluation1` 锁定了 TrackEval commit，但遗漏本地兼容补丁及投影辅助脚本的完整哈希；首评保留。补锁后从相同轨迹重评，results/deltas/costs/视频顺序与首评精确相同。新上下文 GPT-6.1-Sol ultra 独立审阅给出同家族暂定 **WARN**：GT、分数和原始结果核对通过；范围是复用 train-fit，权重训练重叠未知，且历史 pilot 特征锁中一个不参与提取的回放脚本哈希过时。详见 `reports/feasibility/s01_visual_association_20261120/EXPERIMENT_AUDIT.md` 和 `.json`。审阅 trace 保留本地 `.aris/traces/experiment-audit/2026-11-21_run01/`。
- **成本、验证与限制：** 24 段特征抽取墙钟累计约 742 秒、模型调用约 373 秒，PyTorch 峰值分配约 710 MB；四组跟踪合计约 5.14 CPU 核时，首评 TrackEval 约 74 秒墙钟。L/M 回放包含额外无外观反事实关联和 trace 写入，不能解释为部署 FPS。核心/集成 15 项测试再次通过，`git diff --check` 与 OC-SORT 补丁检查通过。没有独立 heldout、val/test、随机种子实验或新方法训练；不能主张泛化或新方法有效。物理 GPU0 全程未参与。本轮未提交、未推送。
- **精确下一步：** 根据全量自然错误与上述限制，审议候选 A 的最小训练/验证协议，预写成功和停止条件，并先解决权重训练数据重叠的解释问题；任何新实验另建运行锁和范围，不直接将本轮开发集描述值当方法结论。

## 2026-11-21：S01 主张门与 S02 自然身份更新只读诊断

- **主张门：** 使用 `result-to-claim` 新上下文 GPT-6.1-Sol ultra 复核 S01 原始摘要、96 个条件/视频 trace 和完整性审阅；对“已证明竞争身份记忆污染且应直接训练候选 A”的主张判 `no`，高置信度认为**当前证据不足以支持该机制或直接训练**，同家族暂定且 S01 完整性状态 `WARN`。S01 仍支持固定操作点上视觉历史有描述性信息。结论已写 `CLAIMS_FROM_RESULTS.md` 与 `findings.md`，审阅 trace 在本地 `.aris/traces/result-to-claim/2026-11-21_run01/`。通用 `evidence_check.py` 帮助程序不可用，S01 另有独立原始文件/官方 TrackEval 审阅。
- **S02 预写与执行：** 在查看 S02 GT 诊断结果前创建 `manifests/protocols/s02_natural_identity_mechanism_20261121.yaml`（SHA256 `39c7c147734dedfca28a148ae576f49488545f9060e9fda8f1a1409fb60084ea`）和运行锁；新增 `scripts/analyze_s02_natural_identity_mechanism.py`，用冻结 S01 G/L/M 的真实更新、24 段 GT 与高分检测做一对一 IoU≥0.5 离线身份代理，定义三次同 GT 更新的稳定历史、每轨首次异主更新、正确高分检测可见与活跃竞争轨迹代理、后续 30 帧错误更新。所有 S01 输出在 GT 读取前已冻结；S02 先写源输入哈希，再读 GT。全程 CPU、`CUDA_VISIBLE_DEVICES=''`，GPU0 未用；不训练或改 tracker。
- **结果与限制：** 权威 retry3 共 24 段、25,328 帧；M 的稳定历史后异主更新 732 次，每轨首次符合定义 278 次，其中 86 次同时有原 GT 正确高分检测和另一活跃外来 GT 锚轨迹，分布 22 段；75 次在至多 30 帧内至少又有一次原 GT 高分检测可见时的异主更新。预写投入门 20/6/10 通过，仅授权计划受控记忆写入测试。G/L 对应 89/88 个定义内事件。86 个 M 事件仅在 66 个不同视频帧，后续窗口有重复；未验证正确检测对目标轨迹的首轮合法边，不能称可修复事件或因果污染。原始结果与逐视频表见 `reports/diagnostics/s02_natural_identity_mechanism_20261121/README.md`。
- **失败、重评与审阅：** run1 源码锁未显式列 GT 对齐辅助脚本；原脚本字节快照留数据盘。retry2 在任何输出前因 `PYTHONNOUSERSITE=1` 下 SciPy 实际 1.13.1、锁误记用户站点 1.13.0 而失败，日志保留。retry3 补齐主脚本、两个辅助源码及 Python/NumPy/SciPy/PyYAML 版本校验，事件和逐视频文件与 run1 逐字节相同。权威 `summary.json` SHA256 `5cdb942ab76cd0b705fabeac8aca5db9608a784f800951441e4bf8b20aeb0f38`，`frozen_inputs.json` SHA256 `e5a3713010d90650fb2e49a1ffcc673792a14f61a3ca647603ef0a6064423a8c`，运行锁 SHA256 `99d760268e15109b519dc4450825931ab2cfedcf14d15c3309a9edcff3740a78`。新上下文同家族独立审阅重新实现全部 24 段 × G/L/M、843 个事件，537 项哈希无差异，余弦最大误差 `4.44e-16`，结论暂定 **WARN**（代理定义、重复窗口、非因果范围；无阻断数值 bug）。审计文件位于 S02 报告目录，trace 留本地 `.aris/traces/experiment-audit/2026-11-21_run02/`。
- **精确下一步：** 已写 `docs/a2a/S03_CONTROLLED_MEMORY_TASK.md` 设计草案。下一轮先冻结可复现的 M 状态克隆和合法候选筛选，再在自然错误帧只抑制一次错误视觉记忆写入，与配平的干净写入抑制对照比较 30 帧闭环的全冲突集合净收益；这是 GT 条件化诊断，不是在线算法或候选 A 训练。当前工作树未提交、未推送。

## 2026-11-22：S03 单次视觉记忆写入受控分支、严格对照重评与主张门

- **完成内容：** 使用 `CUDA_VISIBLE_DEVICES=''` 在 CPU 上先做 S03 单视频 M 状态克隆工程 smoke，再按冻结协议对 24 段 S01 train-fit M 输入执行完整回放，并在 S02 的全部 86 个定义内异主更新及 86 个配平干净更新处各抑制一次目标视觉记忆写入，闭环观察未来至多 30 帧。所有分支先于 GT 评分冻结，GT 仅用于离线事件/对照选择和事后评分。首版对照排除只覆盖 86 个 actionable 首次事件，40/86 个对照接近其他 M first-onset；保留首版后新增独立 retry2 协议及运行锁，改为避开同视频全部 278 个 M first-onset 的 ±30 帧。40 个对照更换，86 个错误事件及分支内容不变。retry2 在已知首版零结果后进行，未冒称盲化独立复现。原始运行在数据盘 `s03_single_memory_write_counterfactual_20261121/`；权威重评在 `/media/imc/data/mot-data/runs/s03_single_memory_write_counterfactual_20261122_retry2/`，摘要 SHA256 `12293779fa5ceb1930eb9f59d0c99f07ee670d5bcfb3a38cbf6e8c4c7cd472bc`，选择 SHA256 `5c71eafe1e3d11e4a021298b2f3490a6bcf238927434b809cd1babc01965bccb`，分支冻结索引 SHA256 `19320a027e1cd43b2604008eab0e53cf6bae2494b38d4c0a4ad3525eb8c9214b`。协议、运行锁、代码与完整方法见 `reports/diagnostics/s03_single_memory_write_counterfactual_20261122/README.md`。
- **结果与解释：** retry2 错误/干净组各 86 个，事件帧目标正检测合法边 70/85；172/172 个分支的未来输出行都无变化，目标、其他前帧输出锚点和全部锚点的正确帧净差均为零。172/172 次目标记忆向量扰动非零，实际后续融合分数探针有变化，故空结果不是未执行抑制或恒零评分。5,106 次未来帧暴露仅对应 3,562 个不同视频帧，93 对窗口重叠、最高 6 重，5 个窗口被终点截断。新对照成本中位数约 0.387、最大约 3.130，无平衡保证。此结果只支持冻结 M 下单次写入的局部观察空效应；不否定多次写入、较长期或错误 tracker 状态机制，也不是在线方法或完整序列 TrackEval。
- **独立审阅与决策：** 新上下文 GPT-6.1-Sol ultra `experiment-audit` 给同家族暂定 **WARN**，339 次哈希核对、24 视频 25,328 帧落盘 replay、172 个事实分支和独立 IoU/Hungarian 计分全部匹配；无假 GT、分数造高或幽灵结果，范围/依赖和非穷尽内部状态核验保留限制。报告见同目录 `EXPERIMENT_AUDIT.md/.json`，原始审阅 trace 在本地 `.aris/traces/experiment-audit/2026-11-22_run01/`。新上下文 `result-to-claim` 给目标主张 **no**、当前训练停止判断高信心（同家族暂定、完整性 WARN）；决策见 `docs/s03_claim_gate_20261122.md`、`CLAIMS_FROM_RESULTS.md`、`findings.md`，审阅原文 SHA256 `f3e7e0bb8035ae0429c5d9a23d32a15cfefa48daf7e8decfd4e29a057646ee74`。通用 `evidence_check.py` 不可用，另有上述确定性审阅。
- **验证与精确下一步：** 相关 `appearance_core`/S01 集成/natural motion policy 测试 `22 passed`；四个 S03 脚本 `py_compile`、审计 JSON 解析、`git diff --check` 通过。全程物理 GPU0 未用，未提交、未推送。**停止以“单次错写是主要后续 ID 错误原因”为依据的候选 A 训练；无需继续在相同 86 个事件上扩窗或调阈值。** 如继续身份关联方向，先设计另一个可证伪且在线可观测的机制，事前冻结其干预、干净更新代价、其他身份损伤和视频级成功/停止门；只有出现独立可复现的受控机制收益，再另拟配平训练和验证。

## 2026-11-23：推送 S01–S03 进度，完成 S04 有界记忆冻结实验与主张门

- **Git 记录：** 按用户本轮要求，先复核待推文件、忽略规则、文件体量和账号，再将 S01–S03 的轻量代码、协议、锁、报告与记录提交并推送至 `origin/main`：`c4c5fb8 research: record S01-S03 visual memory diagnostics`。没有将权重、原始数据或大型运行结果推入仓库。之后产生的 S04 代码和文档保持未提交、未推送。
- **S04 设计与数据：** 在提取新特征前锁定 `manifests/protocols/s04_bounded_memory_freeze_20261122.yaml`（SHA256 `b6e40f6a24d7c8f79a41e43e89ce21de403bc43f2872e01597c81285d04fd90f`）。八段 DanceTrack train 共 8,903 帧，虽与 S01/S03 fit 不重叠，但曾用于 R1，并非完全独立验证。运行根目录 `/media/imc/data/mot-data/runs/s04_bounded_memory_freeze_20261122/`。特征锁 `manifests/runtime/s04_heldout_features1_20261122.json`，8 段共 76,123 条有效 FP32 特征、0 无效、800 次直接/缓存核对通过；每视频独立状态、日志和输出保留。完整 M 基线 CPU 回放八段均通过。权威分支锁为 `manifests/runtime/s04_bounded_memory_freeze_retry4_20261122.json`（SHA256 `16ac218cf4122938b1fa032e4895233b6bfb1dda1a0aacad249b0626462869cb`）。此前三份分支预检锁因环境版本或协议输出路径字段错误在 GT 读取/输出目录创建前停止，锁与失败日志均保留，没有产出研究结果。
- **S04 原始结果：** 从八段 M 中记录 67 个首次异主更新；按预写条件选中 15 个错误事件（五视频）及 15 个同视频干净对照。每例从同一预帧状态跑事实、单次跳写、连续冻结三臂；连续冻结实际抑制错误组 10–31 次、干净组 26–31 次目标写入。30/30 例三臂输出逐帧相同，所有目标/其他/全部前帧输出锚点正确帧差为 0；900 次未来帧暴露对应 604 个不同视频帧。稀疏门通过，收益门失败，摘要决策 `NO_SIGNAL_STOP_CURRENT_RATIONALE`。原始 `branches/summary.json` SHA256 `589323a38141cb9964d5a0ee4eef6ee1514896fed64e097223a3de070920e128`；详情见 `reports/diagnostics/s04_bounded_memory_freeze_20261122/README.md`。
- **独立审阅与解释：** 新上下文同家族 GPT-6.1-Sol ultra `experiment-audit` 暂定 **WARN**：9,371 次哈希比较、8,903 帧独立基线回放、全部 30 个三臂分支和计分复核匹配；没有假 GT、造高分或死计分。30/30 个实际 runner 探针证实目标记忆和实际 LAP 分数变化；严格 owner-positive 竞争且连续相对单次分数变化只覆盖错误组 **14/15 例、四视频、133 帧**，不能把 15/15 合法边说成 15 次决定性机制机会。审阅在 `EXPERIMENT_AUDIT.md/.json`，本地 trace 在 `.aris/traces/experiment-audit/2026-11-22_run02/`。新上下文 `result-to-claim` 同家族暂定 **no / stop**、对当前训练停止判断信心 high，见 `docs/s04_claim_gate_20261123.md`、`CLAIMS_FROM_RESULTS.md`、`findings.md`；原文 SHA256 `ce0d3c69e4e7cf93f8c4e6b0528ed22f3441594c6490befedf95c141a5911ee5`。通用 `evidence_check.py` 不可用，另有上述确定性核验。
- **验证、硬件与限制：** S04 两项新单测通过；`appearance_core`/S01 集成/natural motion policy/S04 合计 **24 passed**，四项既有 NumPy 弃用提示；新脚本 `py_compile`、审计 JSON 解析、`git diff --check` 通过。仅特征抽取使用 `CUDA_VISIBLE_DEVICES=1` 对应物理 GPU1；基线、分支和审阅使用 `CUDA_VISIBLE_DEVICES=''` 的 CPU。**物理 GPU0 全程未使用**。这是 GT 特权局部诊断，不是在线方法、独立验证或官方完整序列评测；重叠窗口、对照平衡、锚点覆盖和保留的错误 tracker/CV 状态限制主张。
- **精确下一步：** 保留 S04 原始产物和审阅；按预写停止规则，不启动候选 A 训练，不在这 15 例上扩窗、扫阈值或筛选找正例。若继续身份方向，先提出与当前冻结不同的在线可观测机制，事前锁定真实身份竞争/assignment margin、干净更新代价、其他身份损伤、视频级门和独立数据；有受控机制收益后才另拟配平训练及验证。

## 2026-11-23：研究端接收 S01–S04，复盘积极结果与下一步重心

- **检查范围：** 从本地干净 HEAD `5f93d2a` 阅读 S01 回传、S01–S04 实验报告/审计、冻结协议与主张门，检查 S01 特征与分数注入、S03 状态分叉、S04 连续抑制实现。没有连接服务器或重跑原始实验，也没有新增文献检索。
- **主要判断：** S01 的深度外观 EMA 相对 G 在 24 段开发集上有 +2.46 HOTA、+3.32 AssA、+2.56 IDF1、IDSW −75，是值得保留的简单视觉关联基线；新颖性、训练数据重叠与泛化尚未解决。S03 172 个分支、S04 30 个三臂事件输出不变，支持停止当前记忆冻结理由；不支持否定首次错配前的视觉决策学习。138 个 M 变化帧的参照是其自身同状态去外观，不是独立 G 全程轨迹。
- **本地验证：** 四份权威运行锁 SHA256 与报告吻合；S02/S03/S04 主脚本与依赖共 27 次比较、13 个唯一项目源码文件均匹配，4 次第三方文件引用本地不存在而未核。四份审计 JSON 解析正常。S01 舍入表的指标差算术复核一致。原始数据盘 `/media/imc/data/mot-data` 不在本地，未独立重算指标或分支；服务器审计中的回放/哈希数量仅引用，不计为本轮执行。
- **产物：** `docs/research_status_review_20261123.md`；README 更新最新阶段、将 11 月 20 日标为历史；S01 回传增加后续状态导航，不改写原始实验结论。局部文档链接与 `git diff --check` 检查通过。
- **精确下一步：** 建议另立有界协议：利用 S04 现成特征/M 轨迹补八段 G/L/M 完整指标（开发稳定性检查，非独立测试）；用已有 S01/S02 状态拆分候选缺失、运动门控、外观误判、全局竞争及后续关联阶段问题，再决定合法分量决策或学习关联的最小对照。不要延窗/扫冻结参数或直接启动 A/FM。下一次 Git 回传补小体量机器可读 summary 与完整精度逐视频指标，便于研究端核查，不需要重新运行既有审计。本轮没有新实验、提交或推送。

## 2026-11-23：下一轮候选与实验报告规范 v1

- **完成内容：** 按用户要求在 AGENTS.md 增加每轮实验报告及 Git 交接规则；新增 `docs/experiment_reporting.md`、`docs/templates/report_bundle/`（两份说明、五个 JSON 骨架、三张 CSV 表头）和 `docs/a2a/LATEST.md`。规范要求完整精度总体/逐视频表、计划与实际覆盖、代码/输入/权重来源、失败/重试、GT 边界、案例及训练曲线；工程和纯诊断可按实际范围省略不适用指标并说明，不制造研究结果。模板是格式契约，不是已经实现的导出/验证程序。
- **下一轮建议：** `docs/a2a/NEXT_ROUND_20261123.md` 将 S05 限定为补 S01/S04 原始小型证据、八段 G/L/M 全序列指标与一次合法候选覆盖普查；S06 条件化设计为整组匹配的新增正确/损伤预测，小型 Local/Context 两模型 × 两种固定风险策略，含简单固定权重对照、数据使用/选模/多 seed/实际收益门及预算。未实现或执行 S05/S06，没有新的训练或性能结果；V1/V2 登记为 `NOT_SUPPORTED_BY_PROVENANCE`，不恢复旧停止路线。
- **先例核查：** 定向读取 Deep OC-SORT、DeconfuseTrack、TrackTrack、CAMELTrack 原始来源及 UCLouvain 2026 硕士论文公开摘要。CAMELTrack 已覆盖多线索与目标间关系学习，不能把泛化的上下文网络称为创新；硕士论文 PDF 尚 embargo，仅引用摘要机制线索。CVF HTML 两次 403 后使用可读的 arXiv/会议 PDF。具体链接和检索边界见建议文档；未做穷尽性新颖性审查或官方代码适配验收。
- **验证证据：** 五个 JSON 模板解析通过且均为 TEMPLATE，三张 CSV 均只有合法且不重复的表头，两张指标表列一致；当前改动/新增 Markdown 的 97 个本地链接全部可定位；按原 24 fit 清单核得 18/6 的拟议内部划分无交集。`git diff --check` 通过。仅文档与格式验证，没有访问服务器原始数据、使用 GPU、训练、重评或声称独立复现。
- **产物与限制：** 更新 README、报告索引、研究治理入口、创新台账及旧实验简记模板导航；保留此前未提交的 S01–S04 复盘修改。服务器回传历史补齐仍未执行，报告模板不含真实指标；现有开发集复用和 ReID 训练重叠未知的限制不变。
- **精确下一步：** 用户审阅并同步本批文件后，服务器 agent 从 `docs/a2a/LATEST.md` 进入，先补历史机器可读结果并将 S05 转成锁定配置/命令，完成 S05 后按规范回传；再根据覆盖及八段结果决定是否实现 S06。没有提交、推送或发送远程消息。

## 2026-11-23：完成 S05 稳定性/合法动作覆盖，冻结 S06 seed 13 协议

- **历史补齐与协议：** 从权威原始文件导出 S01 G/Z/L/M 的 4 行完整精度 aggregate、96 行逐视频指标，以及 S04 的 30 个事件结果；未从 Markdown 舍入值重建。S05 在新跟踪前冻结 `manifests/protocols/s05_visual_decision_coverage_20261123.yaml`（SHA256 `b35aef525d6c6b43564d036ea090dd9edf6f6c868c8f2b45c29a6cd18d20cbc3`）。
- **S05-A：** 在复用且非独立的八段 train development 上完成 G/L，并经哈希条件复用 M。官方 combined G/L/M HOTA 为 `68.90273986139066 / 68.81504013879633 / 69.51869387798489`，AssA 为 `52.82377438598485 / 52.77110310801603 / 53.56446597941373`，IDSW 为 `270 / 250 / 235`。M 相对 G pooled HOTA/AssA `+0.615954/+0.740692`，但只赢 5/8 视频，最差视频 HOTA `-7.1388`，不支持一致增益。首轮因缺 PYTHONPATH 在跟踪前失败，第二 immutable attempt 仅修环境并完成。
- **S05-B：** 遍历 fit24 共 25,328 帧；GT-free 同状态 M/G/V 生成器找到 239 个差异帧、242 个 union 分量，126 个可完整代理标注。41 个合法去重 G/V 动作满足 `g-h>0`，覆盖 40 帧、17 视频，刚过预写 40/4 资源门；46 个分量存在任一 `g>0`，其中 5 个同时损伤 M 正确配对。69 是涉及的 video-track ID，不是恢复身份数；实际有 43 个唯一 video-track ID 新增代理正确配对。`dancetrack0027` 完整确定性重放的候选 trace 和 tracker 输出哈希均一致。
- **审计与主张：** 新上下文同家族 GPT-6.1-Sol ultra 暂定 `WARN`，独立读取 152 JSON、335,407 tracker 行、25,328 trace 和 242 分量，并重跑官方 TrackEval，27 行逐项一致；未见假 GT、归一化造高、幽灵结果、重复膨胀或 GPU0 使用。限制是复用开发数据、离线 owner 代理、外观预训练重叠未知及范围。`result-to-claim` 只支持资源可行性，路由为 `implement_and_run_seed13_only`。
- **报告和硬件：** 权威小型报告在 `reports/diagnostics/s05_visual_decision_coverage_20261123/`；大产物在 `/media/imc/data/mot-data/runs/s05_visual_decision_coverage_20261123/`。全 S05 使用 `CUDA_VISIBLE_DEVICES=''`，没有使用任何 GPU，物理 GPU0 明确未用。保留一个无科学输出的 `source_snapshot` glob launcher 错误。没有 commit 或 push。
- **S06 冻结：** 在任何 S06 专用提取、训练或结果前冻结 `manifests/protocols/s06_component_selector_seed13_20261123.yaml`（SHA256 `290a95e3e36e96dbc62cd20e7661a6b1c80b1627a2849586cb37c412f2afdf51`）。只允许 seed 13；37/73 阻断。seed 13 必须以 Context+risk 相对 M 同时达到 HOTA/AssA 各 `+0.5`、IDSW 不增加、至少 5/8 视频 HOTA 为正，并在 pooled HOTA/AssA 同时胜 V 与 Local+risk，才允许后续 seeds。
- **精确下一步：** 实现 S06 因果特征仪表并先验证 instrumented M 输出哈希等价；训练 Local/Context seed 13，按内部 dev6 官方 AssA→HOTA→早 epoch 选 checkpoint，再一次性跑 evaluation8 全七条件闭环。开始任何 CUDA 工作前重新查卡，只用物理 GPU1–7 中空闲单卡并显式记录映射；物理 GPU0 始终禁用。

## 2026-11-23：S06 seed 13 在训练前工程门停止

- **冻结与实现：** 在 S06 专用提取前冻结 `manifests/protocols/s06_component_selector_seed13_20261123.yaml`（SHA256 `290a95e3e36e96dbc62cd20e7661a6b1c80b1627a2849586cb37c412f2afdf51`），固定 train18/internal-dev6/evaluation8、Local/Context 表示、两个风险政策、seed 13 全数值门和一次工程修复上限。新增因果方向分、EMA cosine、竞争 margin 原语与测试，以及 instrumented M runner/immutable lock 生成器。
- **失败尝试：** attempt1 在 `dancetrack0027` 首个无 tracker 帧因空 velocity/observation 形状校验停止，未形成完整 trace 或 tracker 结果。修复后用新目录 attempt2 重试，但 upstream OC-SORT 的空 `k_observations` 实际为一维 `(0,)`，仍在同一首帧停止。源码只读核查定位到空 tracker list 的 `np.array([...])` 构造。协议只允许一次修复，故没有 attempt3。两个目录没有覆盖，但 preparer 把 attempt2 内部 run ID 也硬编码成 attempt1；该元数据缺陷原样保留并写入报告。
- **后置代码状态：** 工作树已补 `(0,)` observation 回归测试，现有相关测试 20 passed；该后置修正没有作为运行执行，不能算 S06 等价或科学证据。报告为 `reports/feasibility/s06_component_selector_seed13_20261123/`。
- **科学状态与硬件：** `FAILED_ENGINEERING / NO_SCIENTIFIC_DECISION`。没有样本导出、训练、checkpoint、闭环 tracker 或 TrackEval；seed 13/37/73 都是科学 `NOT_RUN`。两次均 `CUDA_VISIBLE_DEVICES=''`，物理 GPU0 及所有 GPU 完全未用。没有 commit/push。
- **精确下一步：** 若用户仍要继续 S06，先另立 versioned retry 协议，显式继承已知失败并把空 tracker 两种形状的单测作为前置门；随后才允许 attempt3-equivalent 的新 run ID。未获新授权前不再执行当前 S06。

## 2026-11-24：S06 retry3 完成 seed 13，冻结主门失败并停止

- **恢复与等价门：** 用户明确授权后冻结 retry2；修复空 tracker `(0,)` 表示和唯一 run ID。24/24 fit 视频、25,328 帧的 instrumented M tracker 哈希与权威 M 完全一致，候选投影逐帧一致，242 个差异分量和所有特征有限性检查通过。导出 train18 199 分量/104 可标注/208 动作/33 profitable，internal-dev6 43/22/44/8；未标注样本保留 null，不当负例。
- **训练与选择：** retry2 首个训练锁因相对协议路径在锁前停止；随后 GPU1 训练在首次 optimizer step 前因缺确定性 CuBLAS 环境停止。新冻结 retry3（SHA256 `5762feb586e341fb5cca6583baaea00f7ecbedfe87c7ef1ec96f2b580ceb0014`），使用 `CUDA_VISIBLE_DEVICES=1`、逻辑 `cuda:0→物理 GPU1`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`。Local/Context 各 25,794 参数、seed13、30 epochs、12 checkpoint 完成；internal-dev6 官方 AssA→HOTA→早 epoch 选择 Local epoch5、Context epoch30，evaluation8 未参与选择。
- **一次性 evaluation8：** 40/40 新闭环任务和七条件官方 TrackEval 完成。M HOTA/AssA/IDSW `69.518694/53.564466/235`；V `70.436750/55.035986/246`；Local-risk 与 M 相同；Context-risk `69.613263/53.707202/239`。Context-risk 相对 M 仅 `+0.094569/+0.142736`、IDSW `+4`、仅 1/8 视频 HOTA 为正，相对 V `−0.823486/−1.328785`；主门仅过 2/8，决定 `STOP_S06_NO_SEEDS_37_73`。
- **次要条件：** 预定义 Context-no-risk 为 `70.998795/55.768069/226`，相对 M `+1.480101/+2.203603/−9 IDSW`，相对 V `+0.562045/+0.732083/−20`；4 视频正、2 负、2 平。这是单 seed 复用开发描述，不得事后替换 Context-risk 主门或作为机制/泛化主张。
- **审计与偏离：** 新上下文 GPT-6.1-Sol ultra 同家族暂定 `WARN`，独立复现 693 个最终 TrackEval 单元格（最大差 0）和 378 个代理动作标签（零差）。发现协议写 128 components、实际按 128+80 action examples 累积且末批仍 `/128`；Local 另有 8,192 个上下文输入权重结构性不活跃，故有效容量未严格匹配。上述在看结果后发现，原样报告，不授权修补重跑。历史 GPU 分配没有独立快照；锁/代码/运行记录显示训练只用物理 GPU1、其余 CPU-only，物理 GPU0 未暴露。
- **主张门与报告：** result-to-claim 给 `claim_supported=no`、confidence high、精确路由 stop。权威报告为 `reports/feasibility/s06_component_selector_seed13_retry3_20261124/`，含 7 行 aggregate、56 行逐视频、60 行曲线、54 个案例/对照、checkpoint、gate、审计和 artifact hashes。大型根目录约 retry2 279MB、retry3 202MB，留在数据盘。未 commit/push。
- **精确下一步：** 停止 S06，不运行 seeds37/73，不以偏离为由事后修复同一门。只允许对现有 artifact 做 CPU-only postmortem。若未来研究 Context-no-risk，必须另立新问题/协议、修正 component batching、加入有效容量对照并规划未触碰评估；不自动授权新的性能运行。

## 2026-11-24：研究端复核 S05/S06 与次要正向信号

- **完成内容：** 审阅 `54d03cc` 中 S05/S06 协议、完整精度汇总/逐视频表、训练曲线、选模记录、案例、审计和实际模型/训练/回放代码；新增 `docs/research_status_review_20261124.md`、只读脚本 `scripts/review_s06_git_evidence.py` 与 `docs/audits/s05_s06_local_review_20261124/derived_summary.json`。同步 README、LATEST 和创新台账导航，保留原报告与停止决定。
- **结果判断：** Context-risk 原主门仍仅 2/8 通过，S06 停止、不续跑 seeds37/73。计划内 Context 无额外风险相对 M 有 +1.480101 HOTA/+2.203603 AssA/−9 IDSW，相对固定 V 有 +0.562045/+0.732083/−20；但对 V 仅 2 胜/2 负/4 平，优势主要集中 0074。以上为已回传开发数据的复算，不是本轮新跑指标或独立泛化结论。
- **新解释限制：** train18 只有 104 个可标注分量/208 个动作，执行每 epoch 两步；风险策略选模打平导致 Local epoch5（约10步）、Context epoch30（约60步）。Local 在导出案例中对理论上 g=h=0 的 M 动作仍预测约 0.4，不能将低动作率等同于可靠风险识别。Local 已含竞争 margin；加上实际容量不匹配，尚不能将差异归因于上下文。案例缺配对/合法边/逐身份后续证据，artifact ID 仍有未定义项，列为补充交付缺口。
- **实际验证：** CPU-only 标准库脚本检查 7 个总体/56 个逐视频条目、与 gate JSON 的 441 个共同指标单元格精确一致、S05/S06 清单中 12 个 Git 文件 SHA256、8 条门槛及案例/样本计数；临时目录重复执行得到完全一致 JSON，已有输出拒绝覆盖。72 个本地文档链接与 git diff --check 通过。服务器报告的 693 次官方指标复算/378 个标签复现仅引用，未在本机重新执行。没有 GPU 工作、模型训练、服务器访问或原始 TrackEval 重评。
- **精确下一步：** 建议服务器在一个工作日/8 CPU 核小时内，对现有全部 checkpoint 在固定 train18/internal-dev6 样本导出标签/预测/排序、M 零点误差和常数参照，并补 0074/0032/0049/0023 变化决策的配对和后续身份证据、可解析来源引用；不重训、不扫风险阈值、不根据 evaluation8 重选 checkpoint。体检后再决定是否另立无额外风险/相对效用的新问题；当前不升级 V1/V2。未提交、未推送。

## 2026-11-24：S07 完成既有 checkpoint CPU 学习质量体检

- **冻结与范围：** 在运行前新增 `manifests/protocols/s07_s06_checkpoint_postmortem_20261124.yaml`（SHA256 `c6039c138507081783b233010928f917422d4748a5bf9eb4bacd481a630cacef`），固定只读取 S06 Local/Context epoch5–30 共 12 个 checkpoint，在既有 train18/internal-dev6 可标注样本上推理；禁止梯度更新、调参、重选 checkpoint、evaluation8 选模、新跟踪和 GPU 工作。权威 run ID 为 `s07_s06_checkpoint_postmortem_cpu_attempt1`。
- **完成结果：** 导出 3,024 行全精度预测。train18 为 104 分量/208 动作；internal-dev6 为 22/44，实际 5 个视频有标签。Context epoch30 internal-dev6 视频等权 mean MSE `0.06909482306121303`，低于 Local epoch30 `0.08368197978582628` 和冻结 train-mean 常数 `0.09706207694768555`；但无额外风险决定为 `13/22`，低于 always-M `14/22`，risk 为 `14/22` 且全部选 M。train18 无额外风险为 `80/104`，显示训练到开发的决策差距。
- **结果后补检：** 协议全局声明视频等权，但 decision accuracy 实现按分量 pooled；保留原结果并新增两种分母补充，不覆盖。结果后探索性 M=0+共享 non-M train 均值在 internal-dev6 MSE `0.06755007982129707`，M/G/V train 均值为 `0.05587726359924876`，均低于 Context epoch30；这些不是冻结对照，只说明原 action-agnostic 常数不足证明 component-specific learning。
- **案例谱系：** 首次导出误把 trace 的 G proposal 配对标成 baseline M，独立审计发现后保留为 `case_evidence_attempt1_invalid*`。权威 attempt2 覆盖指定 4 段全部 15 个改动，明确为同状态 G-vs-applied；独立重建 868 项一致。但旧 trace 不含同状态 M 候选与精确合法 mask，4 个选 G 案例相对 G 差异为空，14 条配对 owner 未解析，不能建立单动作因果或官方 IDSW 证据。
- **验证与审阅：** 临时目录重复推理的 predictions/CSV 逐字节一致；独立复算 1,104 个指标/常数/差值最大误差约 `1.67e-16`，107 个哈希引用/70 个唯一文件无不匹配，不同 Torch 版本 CPU 重推理最大差约 `5.96e-08`。result-to-claim 为 `partial`、confidence high；完整性审计同家族暂定 `WARN`，未见假 GT、自归一化或幽灵结果。
- **资源与产物：** 全过程 `CUDA_VISIBLE_DEVICES=''`、8 CPU 线程，物理 GPU 列表为空、GPU0 未使用；主推理 1.5301 秒，CPU 核时上界约 0.0034。权威小报告为 `reports/diagnostics/s07_s06_checkpoint_postmortem_20261124/`，大产物在 `/media/imc/data/mot-data/runs/s07_s06_checkpoint_postmortem_20261124/`。实验完成时保持可审阅工作树；2026-11-25 用户随后明确授权提交并推送本次交接。
- **精确下一步：** 保持 `STOP_S06_NO_SEEDS_37_73`，不自动启动任何新性能实验。研究端先选择转向成熟关联基线失败研究，或另立新相对效用问题；新协议必须包含 M 解析零点、action-type 强常数、排序/regret/拒绝校准、公平 component batching/有效容量及未触碰最终评估，并重新获得执行授权。

## 2026-11-25：S07 研究端复盘与路线收束

- **完成内容：** 审阅 `92b0802` 的 S07 协议、24 条 checkpoint/split 结果、强常数与分母补充、15 个权威案例、审计、执行代码；新增 `docs/research_status_review_20261125.md` 与 `docs/audits/s07_local_review_20261125/{reproduce.py,verification.json}`。更新 README、报告索引、LATEST 和研究治理/创新台账，不改写权威实验结果。
- **判断变化：** Context epoch30 的 internal-dev6 MSE 为 0.069095，低于同 epoch Local，但高于结果后动作类型常数 0.055877；最终无额外风险决定 13/22，always-M 为 14/22，二分类分解 TP2/FP3/FN6/TN11。视频等权后仍无推进优势。保留 S06 已有单 seed 闭环正向数值，但降低当前稀疏双头选择器的研究优先级；不将小样本一例差异或 MSE 对照解释为普遍否定上下文学习。停止同批补充诊断，不续 seeds37/73。
- **实际验证：** 本地只读标准库脚本核对 13 个 Git 报告文件 SHA256/大小、5 个执行源码哈希及协议哈希，CSV/JSON 共 456 个数值单元格一致；复算 48 条分母记录的视频均值，从 Git 已有 S05 标签重建动作类型均值和四个强常数 MSE（误差<1e-12）。15 个案例均缺同状态 M 与精确合法 mask；原 CSV 的 runtime 哈希可由 Git 文件重建 CRLF 精确复现，属于换行差异。84 个本地 Markdown 链接、JSON 格式和 git diff --check 通过。
- **范围与限制：** 没有服务器访问、模型推理、训练、CUDA 或新 TrackEval；S07 的 3,024 行推理重复/1,104 项独立复算仅引用已有审计。本次只基于 Git 结果做算术/来源/逻辑核查。重新读取 CAMELTrack 作者论文作为平台方向依据，没有新核验仓库训练可用性或承诺运行耗时。V1/V2 与 C1–C5 不升级。
- **精确下一步：** 建议改为准备成熟学习关联基线（优先 CAMELTrack）的有界执行任务书，固定版本/数据/权重来源、历史划分使用、官方最小训练与推理验收、资源预算和报告要求；先建立可信闭环，再据自然失败选一个具体方法问题。当前不启动新训练、调阈值或重复 S07，不把基线复现当创新。未提交、未推送。

## 2026-11-25：规范研究端任务下发并准备 S08 基线闭环

- **完成内容：** 新增 `docs/experiment_task_contract.md`、`docs/templates/server_experiment_task.md`，在 AGENTS.md 加入研究端指导职责；规范问题/对照/数据历史/选模/更新步数/预算、自动继续与停止、实现责任、回传文件和本地审阅。更新报告规范、README、研究治理入口、旧服务器手册与报告索引；LATEST 改为单一当前任务入口，历史停止范围明确限于原分支。
- **具体任务：** 新增 `docs/a2a/S08_CAMEL_BASELINE_TASK.md` 与 `manifests/protocols/s08_camel_baseline_20261125.yaml`。A来源环境锁→B预训练在线验收→C训练/恢复smoke→D train32随机初始化seed13单阶段20epoch→E两条件dev8完整评测→F最多16例自然失败摘要。前置工程门通过且预算内自动继续，最后停止回传；总≤24GPU卡时、单张物理GPU1–7、GPU0禁用。沿用已使用的motion train32/dev8，官方val/test不在本轮，P预训练与T随机初始化只作描述性参考，不称受控方法优势。
- **来源核查：** 通过GitHub连接器读取CAMELTrack官方 `bc1c261075b0beacfe71c2896453be83643153c8` 的README、pyproject、主/训练/模块配置与模型/训练数据代码。任务明确论文两阶段train+val与本轮单阶段train32不同；处理默认global权重、0.5/0.1阈值覆盖、缓存划分警告、当前目录last.ckpt自动恢复和重载返回值未赋回的风险。依赖版本、资产内容/训练重叠和真实运行兼容性留在A阶段锁定，不编造已安装/已复现。
- **实际验证：** 使用本地既有PyYAML解析新协议，逐项核对train32/dev8列表与原split完全一致、32/8互斥且合计40、A–F六阶段、16条逐视频/2条总体预期覆盖、24GPU卡时分项、GPU0排除、20epoch固定schedule和随机初始化字段；本轮文档链接检查与git diff --check通过。检查只覆盖设计结构和导航，不证明服务器命令可执行或科学方法有效。
- **范围与限制：** 只有研究侧文档/协议修改和官方源码阅读，没有服务器操作、安装/下载训练资产、训练、CUDA或新TrackEval。实际launcher、状态过滤、指标导出由服务器实现；协议状态 `DESIGN_READY_RUNTIME_LOCK_PENDING` / `NOT_RUN`，冻结时间为空，运行前须生成实际执行快照。原有S07本地复盘工作树保留；未commit/push。
- **精确下一步：** 用户将S08任务交给服务器后，从A阶段落实依赖/资产/划分/命令锁并顺序执行有界流程，返回 `reports/baselines/s08_camel_baseline_20261125/` 标准证据包。研究端据训练可用性、完整指标及失败证据决定一个后续方法问题；不自动续S06、换MOTIP、做两阶段扩展或新增模块。

## 2026-11-25：S08 CAMELTrack 有界基线闭环完成（A–F）

- **阶段 A（环境/来源/划分锁）：** 在 `/media/imc/data/mot-data/third_party/CAMELTrack` 固定官方 commit `bc1c261075b0beacfe71c2896453be83643153c8`，通过 `uv` 在 `/media/imc/data/mot-data/envs/s08-camel` 安装锁定依赖（Python 3.12.13、`torch 2.6.0`、`tracklab 1.3.17`、`sn-trackeval 0.4.0`）。从 HuggingFace revision `6759b7c27b99d8f2b8d8a13be69c6dbbb9cc40ff` 下载并校验 `camel_bbox_app_kps_dancetrack.ckpt`（SHA256 `cecce022...`）和 `states/dancetrack-train.pklz`（SHA256 `3c6f7ba8...`）。通过 `scripts/prepare_s08_camel_assets.py` 核验 40 段划分互斥且帧/检测维度完整（bbox 4 / app 6x128 / kps 17x3），生成 split 隔离状态文件与 GT-free 推理状态文件，导出 `source_audit.json`、`split_audit.json`、`resolved_configs/`、`runtime_lock.json` 和 `commands.sh`。
- **阶段 B（在线边界与确定性验收）：** 修复首轮 `b_p_official_online_check_v1` 中上游 `Tracklet.count` 跨次推理不重置问题并关闭多余渲染（`visualization=none`），保留 `v1` 失败记录。权威运行 `b_p_official_online_check_v2` 在物理 GPU 1 上对 `dancetrack0027` 完成 1–400 正常、1–200 未来截断、1–400 去 GT 及重复推理 4 次运行：重跑 SHA256 一致、去 GT 后 SHA256 一致、未来截断前缀输出逐行完全一致（400 帧 3,228 行，200 帧 1,572 行）。
- **阶段 C（随机初始化训练/恢复 smoke）：** 修复 `v1–v4` 工程探针与 RNG 状态回调（Lightning 默认不保存 RNG 且 `-inf` 掩码相减为 `NaN`），保留全部失败 attempt。权威运行 `c_t_scratch_smoke_v5` 完成 100 步训练：梯度全部有限，GAFFE（51/51）与三个 encoder（55/56，仅未用 `occluded_token` 未变）有效更新，固定无增强探针 loss 从 `2.8315` 降至 `0.8089`；step 50 新进程恢复后 `global_step`、`lr`、scheduler、优化器状态、PyTorch/CUDA/NumPy/Python RNG 及探针输出均精确一致；step 100 checkpoint 新进程重载输出逐元素一致（最大有限差异 `0.0`）。
- **阶段 D（20 epochs 单阶段从头训练）：** 独立目录 `d_t_scratch_seed13_e20_v1` 与隔离数据缓存（seed 13，FP32 batch 8，43,475,200 可训练参数）完成 20 epochs / 8,000 步训练，耗时 `14,962.28 s`（4.156 GPU 卡时），峰值显存 `2,801.79 MiB`，全过程 0 非有限梯度。`train/loss_epoch` 末轮为 `0.0357`，`val/loss` 从 epoch 1 的 `1.0132` 降至 epoch 20 的 `0.2021`（`val/sim_acc = 0.9532`、`val/sim_auroc = 0.9922`）。保存 epoch 2 工程检查点（SHA256 `d50f53a7...`）与唯一正式 epoch 20 `last.ckpt`（SHA256 `fb86a65e...`）。
- **阶段 E（`motion_dev8` 闭环追踪与官方 TrackEval）：** 修正 `tracklab.utils.wandb.init(cfg)` 全局变量初始化（保留 `e_p_official_dev8_v1` 失败记录），在物理 GPU 1 上分别以新进程显式重载并核验 SHA256 后完成 `e_p_official_dev8_v2`（`P_OFFICIAL`）与 `e_t_scratch_dev8_v1`（`T_SCRATCH`）的 GT-free 闭环追踪与 TrackEval。`COMBINED_SEQ`（7,565 帧）：`T_SCRATCH` HOTA `53.980593`、DetA `81.017950`、AssA `36.096358`、IDF1 `56.694987`、MOTA `90.621339`、IDSW `1451`、FP `1721`、FN `4434`、Frag `1428`；`P_OFFICIAL` 平台参考 HOTA `66.992740`、DetA `82.523905`、AssA `54.515523`、IDF1 `71.762874`、MOTA `91.590525`、IDSW `638`、FP `1646`、FN `4536`、Frag `1397`。
- **阶段 F（有界自然失败摘要与报告交付）：** 通过官方 TrackEval `MotChallenge2DBox` + `CLEAR` 匹配回放精准定位 `T_SCRATCH` 的全部 `1,451` 个官方 IDSW 事件（逐视频数与官方 CSV 完全一致），其中 76.71%（1,113/1,451）存在 IoU≥0.3 竞争 GT 框、40.73%（591/1,451）发生于匹配中断 >1 帧之后、两者重叠 33.91%（492/1,451）。按固定 SHA256 每视频最多抽样 2 例共 16 例导出至 `failure_inventory.csv`、`cases.jsonl`、`evidence/` 与 `diagnostics.json`。全流程权威运行总 GPU 耗时 `4.465` 卡时（GPU 0 禁用且未使用），标准报告包位于 `reports/baselines/s08_camel_baseline_20261125/`。
- **精确下一步：** 停止在阶段 F，交由研究端基于 `T_SCRATCH` 在 `dev8` 的闭环指标与 16 例官方 IDSW 证据确定下一轮唯一聚焦的方法研究问题；未执行 `git commit` / `git push`。

## 2026-11-26：拉取 S08 报告、文献窄查重与制定 S09 标定归因任务

- **完成内容：** 拉取远端 `d662023`，审阅 S08 A–F 全部结果、配置与 16 例官方 IDSW 证据；针对离线 `val/sim_auroc = 0.9922` 与闭环 `AssA = 36.096`（IDSW 1,451，76.71% 伴竞争 GT、59.27% 为 `gap==1` 连续帧交换）的反常落差开展 2025–2026 文献窄查重与候选细化，形成 [2026-11-26 复盘与路线审查](research_status_review_20261126.md)，并起草符合规范的 [S09 任务书](a2a/S09_CAMEL_CALIBRATION_AND_ATTRIBUTION_TASK.md) 与 [S09 版本化协议](../manifests/protocols/s09_camel_calibration_and_attribution_20261126.yaml)。同步更新 [LATEST](a2a/LATEST.md)、[创新台账](research_governance/innovation_registry.md) 与 [README](../README.md)。
- **关键核查：** 确认 S08 Stage E 强制 `sim_threshold=0.1` 而 `T_SCRATCH` 验证推荐阈值为 `0.519729`，且 S08 仅执行单阶段训练（缺失 Stage 1 单线索 TE 预训练）；窄查重确认 Sinkhorn+Dustbin+Margin 已有 SLAck / HDST-GNN / MM-Tracker 先例，曝光偏差与可靠记忆已有 MOTIP2 / MOTRv3 / HMP / LiAM-SAM / TCEI 先例，而在多线索 Transformer（CAMELTrack GAFFE）中注入显式成对运动残差与方向遮挡偏置（受 DOA-SORT / HyperSSM 启发）尚存在机制交叉空间。
- **范围与限制：** 本轮仅做本地文件审阅、联网文献查重与下一阶段任务设计；未连接服务器、未安装环境、未执行训练/推理/TrackEval 或使用任何 GPU。S09 状态为 `DESIGN_READY_RUNTIME_LOCK_PENDING`（`NOT_RUN`），各候选方向维持 `NOT_SUPPORTED_BY_PROVENANCE`。工作树保持未提交、未推送。
- **精确下一步：** 用户审阅 [2026-11-26 复盘](research_status_review_20261126.md) 与 [S09 任务书](a2a/S09_CAMEL_CALIBRATION_AND_ATTRIBUTION_TASK.md) 后，将 S09 交由服务器从 Stage A 起执行（阈值标定 + `train32` 两阶段基线 + 相似度边际/干净历史归因），凭实证结果在 A'/B'/C' 中单选 S10 创新方向。

## 2026-11-26：S09 完成阈值标定、Two-Stage 基线与闭环失败归因（A–E 全阶段）

- **完成与环境锁（Stage A）：** 核验 S08 6 项复用资产 SHA256 与上游 `CAMELTrack@bc1c2610` 源码一致；确认无独立 Stage 1 YAML（按 README 固定 `camel.yaml` 默认超参 + `max_epochs=20` + `gaffe._target_=cameltrack.architecture.Identity` + 单 encoder，`train_add_val=false`）。在 `scripts/run_s09_camel.py` 中对 PyTorch 2.6 `weights_only=False` 加载与 `CAMELDataset._load_pickle` 实例级缓存做零语义变更适配（`tests/test_s09_camel.py` 3/3 单元测试通过，验证逐元素一致、Stage 2 部分加载与 D2 1-to-1 拷贝路由）。全流程仅使用物理 GPU 1（`CUDA_VISIBLE_DEVICES=1`，`NVIDIA GeForce RTX 4090 D`），物理 GPU 0 禁用且未使用；总计 `8.486 GPUh`（budget `<= 16h`），新增数据盘占用 `6.30 GiB`（budget `<= 40 GiB`，剩余 `1.3 TiB`）。
- **阈值标定（Stage B，`dev8` GT-free 7,565 帧）：**
  - `T_SCRATCH_TH046` (`0.46`)：HOTA `53.348458`、DetA `81.014127`、AssA `35.260194`、IDF1 `55.168037`、MOTA `90.691624`、IDSW `1337`。
  - `T_SCRATCH_TH050` (`0.50`)：HOTA `55.215470`、DetA `80.690036`、AssA `37.899583`、IDF1 `56.203730`、MOTA `90.157708`、IDSW `1333`。
  - `T_SCRATCH_TH_COMP` (`0.519729`)：HOTA `54.443861`、DetA `80.653048`、AssA `36.875286`、IDF1 `53.868511`、MOTA `89.636124`、IDSW `1412`。
  - `P_OFFICIAL_TH050` (`0.50`)：HOTA `63.873840`、DetA `82.656548`、AssA `49.398883`、IDF1 `64.332257`、MOTA `90.770540`、IDSW `606`。阈值标定仅将 `T_SCRATCH` AssA 提升至多 `+1.80`（vs S08 `@0.1` `36.096`），不是核心瓶颈。
- **Two-Stage `train32` 训练与评测（Stage C）：**
  - C1 三个单 cue TE 各随机初始化训练 20 epochs（隔离缓存、`0` 非有限梯度、新进程重载 diff `0.0`）：`app_encoder` (`val/loss 1.1271`, `sim_auroc 0.9615`)、`kp_encoder` (`0.5223`, `0.9771`)、`bbox_encoder` (`0.4647`, `0.9863`)。
  - C2 联合 GAFFE + C1 权重训练 20 epochs（`last.ckpt` SHA256 `20be35af...`，GAFFE `51/51` 及 TE `55/56` 张量有效更新，`0` 非有限梯度、`val/loss 0.2391`、`val/sim_auroc 0.99225`、`epoch20_val_computed_sim_threshold = 0.545996`）。Stage C 总耗时 `7.477 GPUh`（budget `<= 12h`）。
  - C3 `dev8` 闭环：`T_TWOSTAGE_TH050` (`0.50`) 取得 HOTA `54.442514`、DetA `80.968530`、AssA `36.704320`、IDF1 `53.629050`、MOTA `90.373494`、IDSW **`786`**（较 `T_SCRATCH_TH050` 减半，-41%，但全局 AssA 仍仅 `36.704`）；`T_TWOSTAGE_TH_COMP` (`0.5460`) 取得 HOTA `51.712428`、AssA `33.318555`、IDSW `889`。
- **失败机理归因与隔离探针（Stage D）：**
  - **D1 相似度边际回放（100% 覆盖且 MOT SHA256 逐字节一致）：** `T_TWOSTAGE_TH050` 全部 `786` 例官方 IDSW 中，错配反超 (`margin < -0.05`) 占 **52.29%** (`411/786`)、高分平局 (`|margin| < 0.05`) 占 **25.95%** (`204/786`)、未匹配新建轨迹占 **17.43%** (`137/786`)、正向高分但匈牙利 1-to-1 竞争落败占 **4.33%** (`34/786`)；`60.05%` 发生于 `gap > 1`，`76.08%` 存在 `IoU >= 0.3` 竞争 GT，中位 `margin = -0.0755`。`T_SCRATCH_TH_COMP` (`1412/1412`) 分别为反超 `57.72%` (`815`)、平局 `29.18%` (`412`)、未匹配 `11.76%` (`166`)、匈牙利竞争 `1.35%` (`19`)。
  - **D2 特权 1-to-1 GT 路由干净历史探针（隔离非部署，保留 `v1`/`v2` 工程记录，权威 `v3`）：** `v1` 因未浅拷贝共享 `clean_det` 且广播到同 GT 兄弟轨迹导致 `.age` 多次累加与 `dancetrack0037` 轨迹克隆爆炸（`168,380` 更新/`576` IDs/`2,281` IDSW，保留并标记作废）；`v2` 因赋值 `age=0` `int` 触发 `TypeError`；权威 `v3`（`copy.copy` + `.age.clone().zero_()` + 严格 1-to-1 路由，`76,509` 更新 `<= 77,689` 预测匹配，拦截 `1,108` 异主与 `1,319` FP 入库污染）将 `T_TWOSTAGE_TH050` 闭环指标拉升至 HOTA **`81.907414`** (`+27.465`)、AssA **`80.063201`** (**`+43.359`**)、IDF1 **`92.152928`** (`+38.524`)、MOTA `91.673140`、IDSW `830`，其中 `dancetrack0037` AssA `21.796 -> 84.008` (`+62.212`)、`dancetrack0044` AssA `24.757 -> 78.349` (`+53.592`)。
- **报告导出与 S10 路线判断（Stage E）：** 通过 `scripts/export_s09_report.py` 导出权威报告包 `reports/diagnostics/s09_camel_calibration_and_attribution_20261126/`（`aggregate_metrics.csv` 7 行、`per_sequence_metrics.csv` 56 行、`learning_curves.csv` 476 行、`cases.jsonl` & `evidence/` 16 例、`checks.json` 13/13 全通过、`0.0` TrackEval 导出差异）。实证指向 **S10 首选 `B'`（抗闭环历史污染 / 自愈 gallery 更新）** 为主，同时诚实保留干净历史下仍触发 `1,108` 次单帧异主预测（`830` CLEAR 局部跳变）作为次级因素。
- **精确下一步：** 停止在 Stage E，交由研究端审阅 `reports/diagnostics/s09_camel_calibration_and_attribution_20261126/` 并锁定 S10 协议（优先评估 `B'`）；未执行 `git commit` / `git push`。

## 2026-11-27：S09 复盘审阅与 S10 抗污染实验任务设计

- **完成内容：** 拉取并审阅 `f8c6dc3` S09 完整报告包及 `scripts/run_s09_camel.py` 源码，形成 [2026-11-27 S09 复盘与设计说明](research_status_review_20261127.md)，并起草符合规范的 [S10 任务书](a2a/S10_CAMEL_ANTICONTAMINATION_TASK.md) 与 [S10 版本化协议](../manifests/protocols/s10_camel_anticontamination_20261127.yaml)。同步更新 [LATEST](a2a/LATEST.md)、[创新台账](research_governance/innovation_registry.md) 与 [README](../README.md)。
- **关键核查发现：** S09 Stage D2 `v3`（AssA `80.063`）除跳过 `1,108` 异主与 `1,319` FP 写入外，在 `CleanHistoryCAMELTrack.process` 第 1215–1224 行 `else:` 分支还对漏配/错配帧强制注入了 GT 正检测（至少 `1,247+` 次）。故 S10 Stage B 先用 `D2_SKIP_ONLY` 剥离“纯拒写”上限，并在 Stage C/D 以 `C0` 零重训简单写入门控与 `C1` 等交换比例 i.i.d. 对照严格评估 `C2`（连续接管训练）及 `C3`（多线索一致性门控聚合 + 真实污染判别 AUROC）。
- **范围与限制：** 本轮仅做本地复盘与 S10 实验任务设计，未连接服务器、未执行训练/推理/TrackEval 或使用任何 GPU。S10 状态为 `DESIGN_READY_RUNTIME_LOCK_PENDING`（`NOT_RUN`），各新机制维持 `NOT_SUPPORTED_BY_PROVENANCE`。
- **精确下一步：** 提交并推送本次 S10 设计，由服务器按 [LATEST](a2a/LATEST.md) 领取 **S10 任务**从 Stage A 开始执行并返回 `reports/feasibility/s10_camel_anticontamination_20261127/` 报告包。

## 2026-11-27：S10 完成 CAMELTrack 纯拒写分解与抗污染训练闭环（A–E 全阶段）

- **阶段 A（环境锁、等噪标定与单元测试）：** 新增 `scripts/run_s10_camel.py`、`tests/test_s10_camel.py` 与 `scripts/export_s10_report.py`。核验全部 8 项 S08/S09 复用资产 SHA256 与隔离拷贝共享数据缓存；以向量化 `ContiguousTakeoverTransform`（`p_takeover=0.55`, `L∈[2,12]`）和 `MatchedIidSwapTransform` 在 200 batches 标定得 `p_iid = 0.076880`（`C2` 替换率 `0.071268` vs `C1` `0.071080`，相对偏差 `0.26% <= 5%`）。`C3` 因果 `ConsistencyGateHead` 参数量 `382,785`（占全模型 `0.83% < 2%`）。3 项单元测试全通过（D2 零补写不变量、`corrupted_mask` 连续范围、全 1 权重等价与零因果泄漏/有限梯度）。全阶段仅使用物理 GPU 1（`CUDA_VISIBLE_DEVICES=1`），物理 GPU 0 禁用且未使用；总 GPU 耗时 **`4.072 GPUh`**（预算 `<= 12.0h`），新增数据盘存储 **`4.27 GiB`**（预算 `<= 25.0 GiB`）。
- **阶段 B（纯拒写上限分解与 `C0` 零重训基线，`motion_dev8`）：**
  - **`D2_SKIP_ONLY`（`b_d2_skip_only_v2`，隔离探针，`gt_injected_on_miss = 0`）：** 阻止 `2,170` 次跨 ID 与 `1,136` 次 FP 入库后获得 HOTA **`63.781`**、DetA `81.568`、AssA **`49.940`**、IDF1 **`63.186`**、MOTA `88.958`、IDSW `936`。相比 S09 `T_TWOSTAGE_TH050`（`54.443 / 36.704`）纯停写即可恢复 **`+9.338` HOTA（`+13.236` AssA）**；并与含 miss GT 注入的 S09 `D2 v3`（`81.907`）清晰分离出 `+18.126` HOTA 的漏配重构部分。
  - **`C0_SIMPLE_WRITE_GATE`（零重训标量相似度门控）：** `tau=0.60` 掉至 `48.838` HOTA / `29.847` AssA / `1,225` IDSW（跳过 `3,208` 次更新）；`tau=0.65` 掉至 `43.509` HOTA / `23.925` AssA / `1,666` IDSW（跳过 `7,475` 次更新），表明静态标量门控误伤正常高速运动目标的模板刷新。
- **阶段 C（严格受控 `train32` 训练 + `dev8` `@0.50` 闭环评测）：** 3 组训练均完成 20 epochs（各约 `0.98 GPUh`，`0` 非有限梯度，新进程重载 diff `0.0`）：
  - `C1_MATCHED_IID_SWAP`（`c1_matched_iid_seed13_e20_v2` → `c_eval_c1_th050_v1`）：HOTA `51.780`、AssA `33.256`、IDF1 `49.964`、MOTA `89.796`、IDSW `888`。
  - `C2_CONTIGUOUS_TAKEOVER`（`c2_contiguous_takeover_seed13_e20_v1` → `c_eval_c2_th050_v1`）：HOTA `48.210`、AssA `28.936`、IDF1 `45.176`、MOTA `89.025`、IDSW `1228`。
  - `C3_CONSISTENCY_GATED_TE`（`c3_consistency_gated_seed13_e20_v1` → `c_eval_c3_th050_v1`）：HOTA `49.781`、AssA `30.765`、IDF1 `46.604`、MOTA `89.507`、IDSW `1110`。虽在同分布接管训练下相比 `C2` 回升 `+1.570` HOTA / `+1.829` AssA，但所有合成污染训练均劣于无污染 S09 `T_TWOSTAGE_TH050`（`54.443`）。
- **阶段 D（软拒写滤网与真实闭环污染检出 AUROC）：**
  - `C3_WITH_SOFT_WRITE_FILTER`（`d_c3_soft_write_filter_w050_v2`，`w_last < 0.50`）：跳过 `750/74,826` 次写入，得 HOTA `49.313`、AssA `30.201`、IDF1 `45.506`、IDSW `1,106`（无增益）。
  - `d_real_pollution_auroc_v1`：重放 `T_TWOSTAGE_TH050` 在 `dev8` 的 `76,658` 次写入（`42,847` clean、`31,940` cross-ID、`1,350` FP、`521` unanchored）：虽然 `C3` 在合成接管验证集上 `val/cons_acc = 0.9896`，但真实跨 ID 写入全局判别 `AUROC = 0.5002`（`F1 = 0.0259`，成熟轨 `hits>=3` 为 `0.5032`）。描述性拆解发现 `31,791/31,940` 次跨 ID 帧属于切主后的漂移自洽尾段（`AUROC = 0.4997`）；即便是 **`149` 例首次切换 onset** 帧，`C3` 仅得 `AUROC = 0.6220`（`>=0.5` 检出率 `4.70%`），明显弱于原始相似度 `1 - sim`（`AUROC = 0.8512`），暴露合成邻域借框接管与真实闭环切换间的显著 sim-to-real 鸿沟。
- **失败保留与报告交付（Stage E）：** 保留 3 次工程失败前驱目录（`b_d2_skip_only_v1`、`c1_matched_iid_seed13_e20_v1`、`d_c3_soft_write_filter_w050_v1`），不影响权威结果。已导出完整报告包 `reports/feasibility/s10_camel_anticontamination_20261127/`（`aggregate_metrics.csv` 7 行、`per_sequence_metrics.csv` 56 行、`learning_curves.csv` 474 行、`cases.jsonl` & `evidence/` 16 例、`checks.json` 14/14 全通过、TrackEval 导出差 `0.0`、`artifacts.json` 54 项）。
- **精确下一步：** 停止在 Stage E，不扩展 multi-seed 37/73 或继续当前 `C2/C3` 合成交换路线；交由研究端审阅 S10 完整报告包并决定后续真实错配采样（来自自然轨迹而非合成同帧替框）或关联机制方向。未执行 `git commit` / `git push`。

## 2026-11-27：S10 审阅与起草 S11 零重训 Onset 解剖及冲突感知拒写任务

- **完成内容：** 拉取远端 `238b517`，审阅 S10 完整报告包（`reports/feasibility/s10_camel_anticontamination_20261127/`）与训练曲线/案例日志；新增 [S11 任务书](a2a/S11_CAMEL_ONSET_AND_CONFLICT_GATE_TASK.md) 与 [S11 版本化协议](../manifests/protocols/s11_camel_onset_and_conflict_gate_20261127.yaml)，同步更新 [LATEST](a2a/LATEST.md)、[创新主张台账](research_governance/innovation_registry.md) 与 [README](../README.md)。
- **关键决策：** 维持 S10 对 `C2/C3` 合成接管与局部滑窗一致性的停止判定；针对 S10 Stage D 揭示的“`31,791` 例自洽漂移尾段由 `149` 例 onset 引爆且 `1-sim` 在 onset 达 `0.8512` AUROC、而无差别 `C0` 门控因误杀孤立快动目标致 `FN` 飙升”现象，设计纯推理零重训的 S11 任务（`<= 2.0 GPUh`、物理 GPU 1、GPU 0 禁用）：Stage B 补测 `T_TWOSTAGE` 在 `0.10/0.30/0.40` 低阈值表现，Stage C 对 `149` 例真实 onset 做 100% 病因解剖（`gap`/竞争 `IoU`/双向 `margin`/`2-cycle`）并离线测试“创生早期干净锚点 vs 近期滑窗” `anchor_reid_dist` 判别力，Stage D 固定 `@0.50` 验证 4 组冲突感知条件拒写与早锚保留闭环基线（`G1–G4`）。
- **范围与限制：** 本轮仅做本地审阅、文档与协议起草；未连接服务器、未执行推理或 TrackEval、未修改任何模型或运行训练。S11 状态为 `DESIGN_READY_RUNTIME_LOCK_PENDING`（`NOT_RUN`），零重训启发式门控仅作可部署基线与机制桥接，不宣称为架构创新。
- **精确下一步：** 提交并推送 S11 设计，交由服务器按 [LATEST](a2a/LATEST.md) 执行 Stage A–E 并返回 `reports/feasibility/s11_camel_onset_and_conflict_gate_20261127/`，随后进入 S12（`C'` / `A'`）路线定案。

## 2026-11-27：S11 完成零重训低阈值标定、149 例 Onset 解剖与冲突感知拒写闭环（A–E 全阶段）

- **阶段 A（资产核验、实现与单元测试）：** 新增 `scripts/run_s11_camel.py`、`tests/test_s11_camel.py` 与 `scripts/export_s11_report.py`。校验全部 5 项 S09/S10 资产 SHA256，确认 `states_dev8_gt_free.pklz` 内 `det.embeddings` 为 `(6, 128)` 非归一化分区特征与 `visibility_scores` `(6,)` 并锁定分区加权余弦距离。3 项单元测试全通过（竞争 `IoU` 排除自身、双向 `margin` 及 `+inf` 边界、`2-cycle` 检测、`G1–G3` 跳写保库与 `G4` 80 步 `len<=50` 前 5 槽早期锚点固定）。全流程 0 训练，仅用物理 GPU 1（`CUDA_VISIBLE_DEVICES=1`，GPU 0 禁用且未使用），总 GPU 耗时 **`1.008 GPUh`**（预算 `<= 2.0h`），新增数据盘占用 **`0.086 GiB`**（预算 `<= 5.0 GiB`）。
- **阶段 B（`T_TWOSTAGE` 低阈值补充标定，`motion_dev8`）：**
  - **`T2_TH040` (`0.40`)**：HOTA **`57.572`**、DetA `81.394`、AssA **`40.845`**、IDF1 **`60.117`**、MOTA `91.184`、IDSW `832`、FP `1,676`、FN **`4,642`**（相比 `@0.50` 回收 `973` 漏检 `FN` 且 HOTA `+3.129`、AssA `+4.141`、IDF1 `+6.488`）。
  - `T2_TH030` (`0.30`)：`56.595` HOTA / `39.537` AssA / `876` IDSW / `4,659` FN；`T2_TH010` (`0.10`)：`56.594` HOTA / `39.537` AssA / `877` IDSW / `4,659` FN。
- **阶段 C（149 例 Onset 解剖与早锚漂移离线探针，`c_onset_anatomy_v2`，保留 `c_onset_anatomy_v1` 失败记录）：**
  - 回放 8/8 序列 MOT 输出与 S09 `T_TWOSTAGE_TH050` 逐字节一致（零 GT 泄漏），覆盖 `76,658` 次写入（`42,847` clean、`149` onset、`31,791` post_switch、`1,350` fp、`521` unanchored）。
  - `149` 例 onset 解剖：`74.5%`（`111`）为 `gap == 1` 连续切换、`89.9%`（`134`）存在 `IoU >= 0.30` 空间竞争（中位 `0.556`）、`74.5%`（`111`）`assignment_margin < 0.10`（中位 `0.0456`）、`22.8%`（`34`）为 `2-cycle` 互换；在场的 `55` 例真目标框中 `34` 例强反转（`< -0.05`）、`16` 例平局、`5` 例匈牙利竞争落败；`94` 例真目标框缺检。
  - 判别力比较：`onset_vs_clean` 上 **`-assignment_margin` 达 `0.9432` AUROC**（5% FPR 下召回 `73.8%`），`max_conflict_iou` `0.8666`，`1-sim` `0.8512`；`post_switch_vs_clean`（`31,791` 帧）上 **`anchor_reid_dist` 达 `0.7062` AUROC**（全量 cross-ID `0.7058`），打破近期滑窗自洽陷阱（`recent_reid_dist` `0.5251`、`1-sim` `0.5198`）。
- **阶段 D（`G1–G4` 零重训冲突拒写与早锚固定 `@0.50` 闭环，结论命中 情况 2）：**
  - `G1_CONFLICT_IOU030_TAU065`：`48.686` HOTA / `29.715` AssA / `45.128` IDF1 / `1,338` IDSW / `8,055` FN（跳过 `4,733` 次）；相对 S10 无条件 `C0_TAU065`（`43.509`）大幅挽回 `+5.177` HOTA（`-1,039` FN）。
  - `G2_MARGIN_M010_TAU070`：`48.139` HOTA / `29.249` AssA / `1,480` IDSW / `8,877` FN（跳过 `5,883` 次）。
  - `G3_HYBRID_GATE_NO_PIN`：`44.442` HOTA / `25.088` AssA / `1,734` IDSW / `9,588` FN（跳过 `7,703` 次）。
  - `G4_HYBRID_GATE_EARLY_PIN5`：`43.380` HOTA / `23.918` AssA / `1,698` IDSW / `9,759` FN（跳过 `7,857` 次，分配 `2,839` 个早锚槽）。
  - 全部 `G1–G4` 仍大幅劣于 `T_TWOSTAGE_TH050` (`54.443`) 与 `T2_TH040` (`57.572`)，因密集场景约 `42%` 正常成熟匹配伴随 `IoU>=0.30` 冲突导致 `>98%` 误跳过（`4,733–7,857` 拒写 vs 仅 `~82` 捕获 onset），在遮挡区饿死运动与外观更新。
- **阶段 E（报告交付与 S12 路由）：** 已导出 `reports/feasibility/s11_camel_onset_and_conflict_gate_20261127/`（`7` 行总体、`56` 行逐视频、`16` 例 onset 证据、`checks.json` 10/10 全通过、`artifacts.json` 47 项全校验、`tests/test_s11_camel.py` `3 passed`）。**定案进入 情况 2**：写库端启发式刹车不足以止损，S12 直接从关联打分与分配层立项 **`C'`（GAFFE 成对运动/方向遮挡边偏置）+ `A'`（边际/`2-cycle`/延迟解歧）**，并以 `T2_TH040`（`57.572`）与 `anchor_reid_dist` 漂移信号作配套参照。未执行 `git commit` / `git push`。

## 2026-11-27：S11 复盘审阅与制定 S12（`C' + A'`）受控实验任务

- **完成内容：** 审阅 S11 完整报告包（`reports/feasibility/s11_camel_onset_and_conflict_gate_20261127/`：`aggregate_metrics.csv`、`per_sequence_metrics.csv`、`diagnostics.json`、`cases.jsonl`）并结合 2025–2026 文献查重（DOA-SORT、HyperSSM、VLA-ReID、C-TWiX、SLAck、HDST-GNN、MM-Tracker、MOTIP2），起草 [S12 任务书](a2a/S12_CAMEL_PAIRWISE_EDGE_AND_ASSIGNMENT_TASK.md) 与 [S12 版本化协议](../manifests/protocols/s12_camel_pairwise_edge_and_assignment_20261127.yaml)，同步更新 [LATEST](a2a/LATEST.md) 与 [创新主张台账](research_governance/innovation_registry.md)。
- **关键科学设计：** 针对 S11 揭示的 `149` 例真实 onset 主因（`74.5%` `gap==1`、`89.9%` `IoU>=0.30`、`63.1%` 真目标缺检却误抓邻框、`74.5%` 双向 `margin < 0.10`、`-margin` AUROC `0.9432`、`22.8%` `2-cycle` 互换），设计零重训分配对照（Stage B `B1` Dustbin 增广 Dual-Softmax 与 `B2` `2-cycle` 纠偏+极端歧义单帧暂缓）、同 S09 C1 TE 初始化与等参数单节点容量对照（Stage C `M0_NODE_CAP_CTRL` vs `M1_C_KIN_EDGE` vs `M2_C_KIN_DOA_EDGE` vs `M3_C_PRIME_PLUS_A_LOSS`）、以及 Stage D 协同与 S11 同口径 onset/尾段消减解剖。
- **范围与限制：** 本轮仅做本地研究复盘、联网文献查重与 S12 任务/协议设计，未连接服务器、未执行训练/推理/TrackEval 或使用任何 GPU；S12 状态为 `DESIGN_READY_RUNTIME_LOCK_PENDING`（`NOT_RUN`），各待验机制保持 `NOT_SUPPORTED_BY_PROVENANCE`。工作树保持未提交、未推送。
- **精确下一步：** 用户将工作树提交/交付服务器后，服务器按 [LATEST](a2a/LATEST.md) 领取 **S12 任务**从 Stage A（核验 `gaffe.py`/`losses.py`/`dataset.py` 源码接口与单测）顺序执行至 Stage E 并返回 `reports/feasibility/s12_camel_pairwise_edge_and_assignment_20261127/`，随后由研究端根据结果决定是否进入 S13 多 seed 与官方 `val`/`test` 确认。

## 2026-11-28：S12 完成 CAMELTrack 成对运动/方向遮挡边偏置 (`C'`) 与分配对齐 (`A'`) 受控实验（A–E 全阶段）

- **阶段 A（源码核验、共享接口实现与单测）：** 核验 `CAMELTrack@bc1c2610`（`GAFFE` 4 层 `nn.TransformerEncoder`，序列 `[dets, tracks, cls]`；`NTXentLoss` 温度 `0.07` 余弦相似度；`DropoutFeatures` 设 `drop_bbox=1` 而非 NaN；`norm_coords='positive'` 前缩放）及全部 11 项 S08–S11 复用资产 SHA256。200-batch `train32` 审计确认无匹配轨迹占比 `7.59%`（`3,794/49,986` >= `3%`）、`IoU>=0.30` 重叠对 `7.20%`、`drop_bbox` `9.59%`。新增 `scripts/run_s12_camel.py`、`tests/test_s12_camel.py`（`3 passed`，含因果恒速外推/dropout/NaN 防护、`M0_extra (266,240) >= M2_extra (151,105) > M1_extra (146,305) > 0`、step-0 零初始化等价及 `edge_sim_mlp`/`edge_attn_td`/`node_t_mlp` 非零有限梯度验证）与 `scripts/export_s12_report.py`。全流程严格单卡运行于物理 GPU 1（`CUDA_VISIBLE_DEVICES=1`，物理 GPU 0 禁用且未触碰）；总计 **`8.871 GPUh`**（预算上限 `<= 9.0h`；B `0.313h`、C `7.936h` [20ep 联合训练四臂共 `6.810h` + 8 次评测 `1.126h`]、D `0.623h`）、新增数据盘占用 **`4.097 GiB`**（`<= 15.0 GiB`）。
- **阶段 B（零重训 `A'_infer` 对照，复用 S09 `T_TWOSTAGE` @ `0.40`）：**
  - `B1_A_DUAL_SOFTMAX_TH040`（`b1_dual_softmax_th040_v1`，dustbin=0.40 拒识 `10` 次）：HOTA `55.919`、DetA `80.999`、AssA `38.718`、IDF1 `58.154`、MOTA `90.967`、IDSW `931`、FN `4,713`（`58.73 ms/f`，相对 S11 `T2_TH040` `57.572` 下降 `-1.653` HOTA）。
  - `B2_A_MARGIN_2CYCLE_DEFER_TH040`（`b2_margin_2cycle_defer_th040_v1`，`2-cycle` 交换 `220` 次、暂缓 `1,244` 次）：HOTA `54.356`、DetA `81.950`、AssA `36.173`、IDF1 `52.843`、MOTA `90.163`、IDSW `1,218`、FN `5,239`（`85.62 ms/f`，下降 `-3.215` HOTA）。
- **阶段 C（受控四联组 20-epoch 训练 + `dev8` `@0.40`/`@0.50` 闭环评测，`seed=13`、`last.ckpt`）：** 4 组均完成 20 epochs（`8,000` 步）、`0` 次非有限梯度、新进程重载 diff `0.0`，全部目标/新增参数有效更新：
  - `M0_NODE_CAP_CTRL`（`266,240` 新增参数）：`@0.40` HOTA `54.179` / AssA `36.244` / IDF1 `55.354` / IDSW `879` / FN `4,733`（`@0.50` HOTA `53.577`）。
  - **`M1_C_KIN_EDGE`（`146,305` 新增参数，Stage C 按规则获胜组）**：`@0.40` HOTA **`57.033`** / AssA **`40.275`** / IDF1 **`60.417`** / MOTA `91.079` / IDSW `957` / FN `4,555` / `64.93 ms/f`（`@0.50` HOTA `57.033` / AssA `40.276` / IDSW `956`）。相比容量对照 `M0` 净增 **`+2.854` HOTA / `+4.031` AssA / `+5.063` IDF1**；高出 S09 `T_TWOSTAGE_TH050` (`54.443`) `+2.590` HOTA，且 `IDF1` (`60.417` vs `60.117`) 与 `FN` (`4,555` vs `4,642`) 略优于 `T2_TH040`，但总体仍低于 S11 `T2_TH040`（`57.572`）`-0.539` HOTA（`+125` IDSW，逐视频胜平负 `3/0/5`）。
  - `M2_C_KIN_DOA_EDGE`（`151,105` 新增参数）：`@0.40` HOTA `56.670` / AssA `39.762` / IDF1 `59.318` / MOTA `91.218` / IDSW `903` / FN `4,529`（`@0.50` 完全相同）；DOA 相对 `M1` 微降 IDSW（`903` vs `957`）与 FN（`4,529` vs `4,555`），总体 `-0.363` HOTA。
  - `M3_C_PRIME_PLUS_A_LOSS`（`151,105` 新增参数）：`@0.40` HOTA `52.025` / AssA `33.586` / IDF1 `54.434` / IDSW `954` / FN `4,744`（`@0.50` `52.545`），较 `M2` 显著退化 `-4.645` HOTA；训练期 8,000 步及全部 `train/*` 指标严格有限，仅 `val/unmatched_rej_loss` 在第 [2, 3, 5, 6, 8, 9, 10, 11, 13, 14, 16, 17, 19, 20] epoch 记录 `nan`（无未匹配项时的日志聚合）。
- **阶段 D（`M1` 协同评测与 Onset/污染尾段解剖回放）：**
  - `D_M1_PLUS_B1_TH040`：`57.009` HOTA / `40.322` AssA / `59.952` IDF1 / `980` IDSW / `4,566` FN（`0` dustbin 拒识，`-0.024` vs `M1`）。
  - `D_M1_PLUS_B2_TH040`：`52.627` HOTA / `34.239` AssA / `54.849` IDF1 / `1,002` IDSW / `4,549` FN（`257` 次 `2-cycle` 互换与 `40` 次暂缓导致 `-4.406` HOTA 退化）。
  - Stage D 解剖回放（`M1 @0.50` 与 `@0.40` 均与在线评测 MOT 逐字节一致、`unanchored=0`）：**`onset_cross` 相比 S11 基准（`149`）大幅下降 `-36.2%` 至 `95` 例**（`gap==1` `111 -> 82`、`IoU>=0.30` `134 -> 83`、真目标缺检误抓 `94 -> 57`、真目标在场 `55 -> 38`、`2-cycle` 互换 `34 -> 20`）；但 `post_switch_cross` 从 `31,791` 增至 `40,568/40,570`（`clean_match` `42,847 -> 35,844`），表明残留切换引发了更长持续污染尾段，亦解释了 `M1` (`57.033`) 与 `D2_SKIP_ONLY` (`63.781`) 之间 `6.748` HOTA 的剩余空间。
- **阶段 E（报告导出与交接）：** 已导出 `reports/feasibility/s12_camel_pairwise_edge_and_assignment_20261127/`（`aggregate_metrics.csv` `12` 行、`per_sequence_metrics.csv` `96` 行、`s11_reference_comparison.csv`、`learning_curves.csv`、`diagnostics.json`、`cases.jsonl` & `evidence/` `16` 例配对样本、`commands.sh`、`checks.json` 全校验通过、`artifacts.json` `67` 项哈希）。工作树保持未提交、未推送。
- **精确下一步：** 停止在 Stage E，交由研究端审阅 `reports/feasibility/s12_camel_pairwise_edge_and_assignment_20261127/`，针对“成对运动边偏置大幅优于同容量单节点控制 (`+2.854` HOTA) 且削减 `36.2%` onset (`149 -> 95`)、但仍未能超过无新增边头基线 `T2_TH040` (`57.572`) 且残留切主污染尾段扩大 (`31,791 -> 40,570`)”的实证裁决 S13 方向。未执行 `git commit` / `git push`。

## 2026-11-28：S12 深度复盘、核心科研总纲固化与 S13 任务设计

- **完成内容（研究端本地审阅与文档建设）：**
  1. 审阅 S12 完整报告包（`README.md`、`aggregate_metrics.csv`、`per_sequence_metrics.csv`、`learning_curves.csv`、`diagnostics.json`、`cases.jsonl`、`evidence/*.json`、`checks.json`）与 `scripts/run_s12_camel.py` 源码：确认 `M1`（`57.033`）相对 `M0`（`54.179`）取得 `+2.854 HOTA / +4.031 AssA` 且压低 `onset_cross -36.2%`（`149 -> 95`），但暴露两大关键机制原因——① `delta_s` 无零均值约束将 `val/computed_sim_threshold` 从 `0.546` 推高至 `0.6869`，使 `@0.40/@0.50` 落在决策盲区（`7/8` 视频完全一致且 `M1+B1` 零拒识）；② 残余 `95` 例 onset 中仍有 `60.0%`（`57/95`）发生在真目标缺检瞬间，且一旦错连引发 `40,570` 帧超长尾污染（如 `0024` 仅 `6` IDSW 即掉 `-8.22`，而 `M1+B1` 可立即恢复至 `94.292`）。
  2. 按用户要求将**研究生毕业论文总目标（原创方法创新 + 权威全量基准实质提点 + 多数据集/多 seed 验证）与防陷入死循环规则（1–2 轮硬止损与路线切换门控）**写入项目核心治理文档：[AGENTS.md](../AGENTS.md)、[experiment_task_contract.md](experiment_task_contract.md)、[README.md](../README.md) 与 [创新主张台账](research_governance/innovation_registry.md)。
  3. 设计整合型 **[S13 任务书](a2a/S13_CAMEL_CALIBRATION_AND_DUAL_MEMORY_TASK.md)** 与 **[S13 版本化协议](../manifests/protocols/s13_camel_calibration_and_dual_memory_20261128.yaml)**，并更新 [LATEST](a2a/LATEST.md)：Stage B 零重训完成 S12 `M1` 标尺对齐扫阈（`0.55–0.68`）、同步 `dustbin` 校准版 `M1+B1` 及 `0024/0053` 掉分核查；Stage C/D 进行收敛三联组消融（`N1` 零中心标尺锚定 → `N2` 遮挡删帧抗误抓监督 → `N3` 永不淘汰早锚双时间尺度记忆 `K-AnchorCAMEL`），设定明确硬门槛（`HOTA >= 59.1` 且 `AssA >= 42.85` 才晋级 S14 多 seed 与完整 `val`/`test`，否则止损切向轨迹级自纠偏或更高天花板范式）。
- **范围与限制：** 本轮仅完成本地审阅、治理规范修订与 S13 任务/协议编写；未连接服务器、未执行训练/推理/TrackEval、未使用 GPU。S13 状态为 `DESIGN_READY_RUNTIME_LOCK_PENDING`（`NOT_RUN`）；未执行 `git commit` / `git push`。
- **精确下一步：** 用户审阅本轮文档更新与 S13 方案并在授权提交推送后，交由服务器按 [LATEST](a2a/LATEST.md) 领取 **S13** 从 Stage A 顺序执行至 Stage E 并返回 `reports/feasibility/s13_camel_calibration_and_dual_memory_20261128/`。

## 2026-11-28：S13 完成 CAMELTrack 标尺校准、缺检拒识与早锚双时间尺度抗污染记忆（`K-AnchorCAMEL`，A–E 全阶段）

- **阶段 A（源码时序审计、接口实现、单测与实 batch 验证）：** 审计 `CAMELTrack@bc1c2610` `Tracklet.detections` FIFO 裁剪（`[-max_gallery_size:]`）与 `Tracklet.padded_features` 逆序堆叠（index `0` 最新、`last` 最老），并与 `CAMELDataset`（`age = img_id - image_id`，`sort_values("age", ascending=True)`）在 `100` 个 `train32` 实 batch 逐轨迹比对：**`24,957` 条有效轨迹 `monotone_violations = 0`**（`>=6` 槽占比 `99.19%`、`occ` 重叠 `IoU>=0.25` 触发率 `43.54%`）。校验 8 项复用资产 SHA256，新增 [`run_s13_camel.py`](../scripts/run_s13_camel.py)、[`test_s13_camel.py`](../tests/test_s13_camel.py)（`3 passed`：50+ 帧早锚不被淘汰、`occ_drop`/`hist_pollute` 不变量、`-inf` 填充态 step-0 等价与 2 步有限更新）及 [`export_s13_report.py`](../scripts/export_s13_report.py)，并验证 `5+5` real train/val batch 在 `N1/N2/N3` 严格有限。全流程仅用物理 GPU 1（`CUDA_VISIBLE_DEVICES=1`，`NVIDIA GeForce RTX 4090 D`），物理 GPU 0 严格禁用；权威净计算 **`7.264 GPUh`**（`<= 8.5h` 上限：B `0.909h`、C `6.028h`、D `0.328h`），含透明保留之失败/重跑维修记录 `v1/v2` 的总毛耗时 **`10.011 GPUh`**，额外数据盘占用 **`5.063 GiB`**（`<= 15.0 GiB`）。
- **阶段 B（零重训 S12 `M1` 标尺扫阈与 `0024/0053` 定向审计，`motion_dev8`）：**
  - **`M1` 扫阈**：`B_M1_CAL_055` (`0.55`: `57.001` HOTA / `40.229` AssA / `60.359` IDF1 / `960` IDSW)、`B_M1_CAL_060` (`0.60`: `56.994`)、`B_M1_CAL_064` (`0.64`: `56.208`)、**`B_M1_CAL_068`** (`0.68`: **`57.079`** HOTA / `40.270` AssA / `59.972` IDF1 / `945` IDSW，仅比 `M1@0.40` `57.033` 高 `+0.046`，仍落后 `T2_TH040` `-0.492` HOTA），**证伪 `H_cal`**。
  - **校准 `dustbin=sim_threshold` 组合 `B1`**：`B_M1_B1_CAL_058` (`0.58`: `55.953` HOTA、`0` 次拒识)、`B_M1_B1_CAL_062` (`0.62`: `56.167` HOTA、`4` 次拒识)；在 `0024/0053` 定向解剖中（两子集回放均过 ID 双射 + 帧/框/分逐行相等校验），`b_audit_0024_0053_b1_th062_v1` 将 `post_switch_cross` 从 `3,893` 压至 `3,507`（`clean 6,423 -> 6,809`），但全局闭环仍降 `-0.912` HOTA。两例定向审计同时揭示 **`8/10` (`80%`) onset 发生于真目标框当帧缺检（`true_det_absent`）** 且 `10/10` 存在 `IoU >= 0.30` 竞争。
- **阶段 C（受控三联组 20-epoch 训练 + `@0.40` 与零泄漏 `th_cal` 闭环评测，`seed=13`、`last.ckpt`）：** 3 组权威训练均完成 `20` epochs（`8,000` 步）、`0` 非有限梯度、新进程重载 diff `0.0`，合并 936 行曲线无 `NaN`（保留 `N1 v1/v2` 与 `N2 v1` 工程修理存档）：
  - `N1_KIN_SCALE_ANCHORED`（`c_n1_scale_anchored_seed13_e20_v3`，`146,305` 新增参数）：有效居中 `delta_s`（train `|delta_s| = 0.00986`、val `0.08641`），但 `epoch20_val_th = 0.6804` 仍 `>= 0.62`（`th_cal = 0.54`），闭环仅 `@0.40` `54.461` HOTA / `36.593` AssA（`@0.54`: `54.246` HOTA / `36.321` AssA）。
  - `N2_KIN_OCC_DROP_SUP`（`c_n2_occ_drop_seed13_e20_v2`，`146,305` 新增参数，`train/occ_drop_count = 38.39`，`val_th = 0.6398`，`th_cal = 0.50`）：相对 `N1 @0.40` 大幅挽回 **`+2.733` HOTA / `+4.471` AssA**，达 `@0.40` **`57.194` HOTA / `41.063` AssA / `60.528` IDF1**（`dev8` 逐视频 `6/0/2` 胜 `N1`；`@0.50`: `55.470` HOTA / `38.597` AssA）。
  - **`N3_DUAL_ANCHOR_CAMEL`**（`c_n3_dual_anchor_seed13_e20_v1`，`147,073` 新增参数，`train/hist_pollute_count = 62.09`，`val_th = 0.6209`，`th_cal = 0.48`，**Stage C 获胜组**）：`@0.40` 取得 **`57.519` HOTA / `81.365` DetA / `40.787` AssA / `59.550` IDF1 / `1,187` IDSW / `4,485` FN / `75.84 ms/f`**（相对 `N2` 再增 `+0.325` HOTA、相对 S12 `M1_TH040` 增 `+0.486` HOTA、逐视频 `5/0/3` 胜 `M1`）；`@0.48` 取得 `57.453` HOTA / `40.831` AssA / `59.674` IDF1 / `4,367` FN（逐视频 `5/0/3` 胜 `T2_TH040`）。总体较 S11 无新增头基线 `T2_TH040`（`57.572`）仍微差 **`-0.052` HOTA**（`4/0/4`）。
- **阶段 D（`N3+B1` 协同与全 `dev8` 解剖回放）：**
  - `N3_PLUS_B1_THCAL`（`d_winner_plus_b1_thcal_v1`，`@0.48`、`dustbin=0.48`）：`57.467` HOTA / `40.680` AssA / **`60.405` IDF1** / `1,114` IDSW（`dustbin_rejected = 7`，注：wrapper 汇总计数器 `tracks_with_early_anchors` 未递增自检，实际帧级已执行 `_record_early_anchor`/`_build_anchor_override`）。
  - 全 `dev8` 解剖回放（`d_winner_anatomy_dev8_v1`，与在线 MOT `8/8` 逐字节一致）：`clean_match = 34,578`、`onset_cross = 104`（`80` 例 `gap==1`、`97` 例 `IoU>=0.30`、`76` 例真目标缺检）、`post_switch_cross = 42,454`（高于 S11 `31,791` 与 S12 `40,570`）、`fp_pollution = 1,094`（低于 S11 `1,350` 与 S12 `1,649`）。
- **阶段 E（报告导出与毕业论文晋级/止损裁决，`CASE_3`）：** 已导出 [`reports/feasibility/s13_camel_calibration_and_dual_memory_20261128/`](../reports/feasibility/s13_camel_calibration_and_dual_memory_20261128/README.md)（`13` 行总体、`104` 行逐视频、`936` 行曲线、`16` 例配对样本与 `evidence/*.json`、`checks.json` 全校验通过、`0.0` TrackEval 差、`artifacts.json` `66` 项哈希）。**裁决命中 `CASE_3_STOP_CAMEL_LOCAL_PATCH_AND_PIVOT`**：虽然 `N2`（`p_occ_drop` 拒识监督 `+2.733`）与 `N3`（`K=4` 永久早锚 `+0.325`）在 CAMEL 受控消融内部成立，但完整 `K-AnchorCAMEL`（`57.519`）未能超越 `T2_TH040`（`57.572`）且距 `59.1` 晋级门差 `-1.581` HOTA、尾段 `post_switch_cross` 反升至 `42,454`，依 `AGENTS.md` 硬止损纪律正式终止 CAMEL 局部边/槽记忆微调分支，不扩展 multi-seed `37/73` 或官方 `val`/`test`。
- **精确下一步：** 停止在 Stage E（未执行 `git commit` / `git push`），交由研究端审阅 [S13 报告包](../reports/feasibility/s13_camel_calibration_and_dual_memory_20261128/README.md) 并正式决策切换至 Route B（轨迹级交叉后漂移检测与全局图重连）或 Route C（更高天花板端到端关联骨干如 MOTIP2）。

## 2026-11-30 · S13 收束及论文主线选择

本地/远端 main 为 15b0628。审阅 S08–S13 汇总、S11/S13 的逐视频结果与源码分类逻辑。N3 对 T2 为 −0.052 HOTA、−0.058 AssA、−0.567 IDF1、+355 IDSW；4/8 视频胜出。核对 S13 清单内 31 个 Git 报告文件 SHA（允许恢复 CSV 换行）。post_switch_cross 计数含同轨再次偏离初始 GT 的写入。未在本机运行服务器评测。证据、先例与论文结构见 [本地研究复盘](research_status_review_20261130.md)。

已在创新台账关闭 S13 局部修补，新增 [S14 任务书](a2a/S14_RECOVERY_TASK.md) 和 [v1 协议](../manifests/protocols/s14_online_id_recovery_v1.yaml)，同步 LATEST 与索引。下一步在服务器核对 T2 轨迹映射后，用同候选同延迟比较保持、单帧恢复和四帧恢复；设计尚未启动。开发只给一轮，过门进入配对多 seed 与完整 val，未过门转身份预测路线。

## 2026-11-30：S14 完成交叉后单帧/四帧在线身份恢复实验并止损

- **阶段 A（冻结与工程门）：** 拉取 `0e47be2` 后按 S14 v1 协议执行。dev8 权威 T2 的 `78,133` 行输出均能以序列/帧/框零误差唯一连接到 detection 与缓存外观，关闭包装器后 8/8 MOT 与 S11 `b_t2_th040_v1` 逐字节一致。新增 `scripts/run_s14_recovery.py`、`tests/test_s14_recovery.py`（`5 passed`，覆盖可见度负权截零、同延迟决策、分离计数重置、前缀一致与每帧 ID 唯一）及只读报告器 `scripts/export_s14_report.py`。实际 10 个输出条件共核对 `2,082,322` 行，框、分数、行数、顺序均未改变，ID 保持父全局命名空间且每帧唯一。
- **GPU 与失败谱系：** 仅在启动前确认空闲后使用物理 GPU 1（`CUDA_VISIBLE_DEVICES=1`，进程内 `cuda:0 -> physical GPU 1`）重放一次 train32 T2@0.40；物理 GPU 0 仅桌面进程，未使用、未干预其他任务。跟踪 `1,723.13 s = 0.478648 GPUh`，峰值 `847.13 MiB`，32/32 序列完成；总 S14 数据盘占用约 `0.313 GiB`（均低于 `8 GPUh / 15 GiB`）。`train32_calibration_v1` 在第一组 TrackEval 完成后因 TrackLab 离线 wandb 标志未初始化报 `NameError`，保留失败目录；按一次修复预算仅初始化离线 shim，`v2` 权威重试不改变轨迹/身份算法，详见 `technical_repair.json`。
- **train32 校准：** T2 为 `81.180962` HOTA / `73.695721` AssA / `86.263021` IDF1。SINGLE 在阈值 `0/0.05/0.10` 的 HOTA 为 `79.438728/80.890169/80.973738`，ACCUM4 为 `79.643574/80.973738/81.107524`；两者均按冻结的 AssA→HOTA→较大阈值规则选择 `0.10`，未查看 dev8 后改阈值。
- **dev8 一次性结果与归因：** T2、SINGLE@0.10、ACCUM4@0.10 三组均为 `57.571535` HOTA / `40.845335` AssA / `60.117313` IDF1 / `832` IDSW / `1,385` Frag / `1,676` FP / `4,642` FN。原因不是代码未进入：两方法共享 `334` 个候选、`40` 个四帧决策事件，但校准阈值下均 `40 keep / 0 swap`。离线 GT 诊断中 `40/40` 决策事件均可用稳定互异 pre4 GT 锚定，`1,480` 个共同可标注观测中 SINGLE 与 ACCUM4 各有 `18` 个错误身份观测（2 段、各 9 帧、均在窗口端截尾），改善 `0`、误伤 `0`。
- **完整性审计与裁决修正：** 新鲜同家族审计逐项核对 10 份权威 evaluator CSV 的 `2,580` 个指标单元、`2,082,322` 行输出政策、GT 来源、案例与哈希，未发现伪 GT、自归一化、虚构结果或 GPU0 使用证据；但发现实现把任一帧缺 detection 直接记为 `participant_missing` 终止，而任务要求底层物理轨迹终止并对中断重置。dev8 的 80 次此类退出中 **79 次同一底层 ID 后续重现**，属改变覆盖的实质执行偏离。故 ACCUM4 的已执行严格缺测实现仍明确未过 8 项门（`STOP_CURRENT_METHOD`），但原任务机制的总体裁决修正为 **`INCONCLUSIVE`**，不能宣称已被否定。审计状态 `WARN`。
- **报告修订：** 权威 [S14 报告包](../reports/feasibility/s14_online_id_recovery_v1/README.md)补入 `EXPERIMENT_AUDIT.*`、偏离记录、失败 attempt 的 1 行总体/32 行逐视频、可解析 raw evaluator artifact IDs 与资源口径修正；合计 `aggregate_metrics.csv` 11 行、`per_sequence_metrics.csv` 280 行。`0.478648h` 仅为同步计量的跟踪循环 GPU 时间，完整毛分配时间未测。限制还包括单 seed13、复用 dev8。
- **精确下一步：** 不在已查看 dev8 上修逻辑或继续微阈值扫参，不自动扩 37/73 或完整 val/test。若研究端仍要检验原 S14 缺失观测语义，必须另立、明确披露既有 dev8 结果的新协议；否则转 Route C 新假设。工作树保持未提交、未推送。

## 2026-11-30 · S14 研究端结果复核与路线选择

本地与远端 main 均为 e369fb4。核对开发集三条件的 24 条逐视频结果及九项指标、两组校准结果，并对照 Git 事件与逐观测明细定位 18 次错误均来自 0033 的同一双人事件（帧 314–322）。核对清单中 29 个 Git 文件大小和 SHA256。底层 ID 重现与原始评测复算引用服务器审计，本机未重评或运行 CUDA。[研究复盘](s14_research_review_20261130.md)及 LATEST 已更新。已运行实现八门均失败，原机制因缺测处理偏离仍属证据不足。研究投资从 Route B 转为 Route C。下一步写序列身份预测的同骨干对照与新颖性边界，当前没有新服务器实验。

## 2026-11-30 · Route C 先例核查与 S15 下发设计

查阅 MOTIP、MOTIP2、ICCV 2015 MHT 和 ECCV 2018 neural gating 的方法文本，核对 S01 固定官方版本 RuntimeTracker 与 DanceTrack 配置。独立分支记忆已有直接先例，研究增量收缩为争议期间的分支评分是否受自身写入偏置、共同历史能否补充证据。结论为高重合下的候选主线，仅投入一轮开发。来源与检索边界见[调研](research/s15_motip_identity_hypotheses_20261130.md)。

新增[S15 服务器任务](a2a/S15_MOTIP_TASK.md)和[版本协议](../manifests/protocols/s15_motip_branch_evidence_v1.yaml)，已同步 LATEST 和创新台账。校验协议、split、源权重标识、任务引用及分组覆盖。暂无新实验或模型成绩，真实运行锁与入口由服务器落实。下一步从 A 阶段核对原生等价与生命周期，再按 B 的覆盖门决定是否执行四组 dev8 闭环。当前冻结权重的结果仅供开发，过门才进入控制数据来源的多 seed 确认。

## 2026-12-01：S15 阶段 A 工程门通过，进入固定检测缓存

- **冻结与资源锁：** 拉取并核对 `a8fac67` 的 S15 v1 任务/协议；MOTIP 源码为 `ffc0e905ac196a603027eca8d18fb0dff48c8bcc`，官方权重 SHA256 为 `c642793c1f3d526aa8537d59bc6a3d201b44b16099076519ffad5ec379050800`。GPU1–7 检查时空闲，实验显式使用物理 GPU1（`CUDA_VISIBLE_DEVICES=1`，进程内 `cuda:0 -> physical GPU 1`）；GPU0 仅有桌面进程，未使用或干预。
- **阶段 A 真实等价：** 新增 `scripts/s15_motip_core.py`、`scripts/run_s15_motip.py` 与 `tests/test_s15_motip_core.py`。`dancetrack0027` 前 200 帧原生在线入口与关闭分支包装器逐行比较，均输出 1,673 行且完全一致；真实门耗时 16.639 秒。纯逻辑测试 `6 passed`。
- **阶段 A 合成状态机：** 15/15 检查通过，覆盖 B 独立写入、prefix 屏蔽后对争议特征扰动不变、单帧缺测保留、空帧推进真实帧钟、真失活结束、词槽重用分配新永久 ID、一对一、未选状态隔离，以及提交 B 后下一帧 decoder 输入确实改变。合成证据仅属工程检查，不是研究结果。
- **失败谱系：** 首次缓存启动 `s15_cache_setup_import1` 在 CUDA 工作前因上游扩展目录未进入模块搜索路径而失败并保留；唯一修复仅加入固定 `models/ops` 路径，没有改研究阈值、数据或模型。权威 smoke 缓存随后完成 200 帧，约 9.279 秒、物理 GPU1 监测峰值 1,363 MiB。
- **下一步：** 生成 motion_train32 的固定 FP32 DETR 检测/框/类别/query embedding 缓存，再按冻结网格运行 object-max/Hungarian × ID_THRESH 0.1/0.2/0.3 校准；在官方 TrackEval 选择父配置后才进行一次 train32 因果事件枚举，并由资源门决定是否开放 dev8。

## 2026-12-01：S15 阶段 B 固定检测缓存与父模型校准完成

- **共享检测缓存：** motion_train32 32/32 视频、34,231 帧 FP32 DETR 检测/框/类别/query embedding 已在数据盘原子缓存并逐文件复核 SHA256，无 `.partial` 残留；墙钟 `1,478.780 s`（约 `0.411 GPUh`），物理 GPU1 峰值 `1,363 MiB`。GT 未参与缓存生成。
- **六组校准跟踪：** object-max/Hungarian × ID_THRESH 0.1/0.2/0.3 全部完成，覆盖 192/192 条条件×视频、205,386 帧，墙钟 `2,542.374 s`（约 `0.706 GPUh`），物理 GPU1 峰值 `743 MiB`，优化器更新 0。随后以 `CUDA_VISIBLE_DEVICES=''` 运行固定 TrackEval。
- **完整精度校准结果与选择：** object-max@0.1/0.2/0.3 的 AssA 分别为 `82.873255/83.046824/83.043689`，HOTA 为 `87.168294/87.262446/87.261260`；Hungarian@0.1/0.2/0.3 的 AssA 为 `83.112812/83.067578/83.151895`，HOTA 为 `87.244725/87.267512/87.327576`。按预注册 AssA→HOTA→官方优先→表序唯一选择 **Hungarian@0.3**；未查看 dev8。
- **运行前协议复核修正：** 在任何因果事件枚举结果产生前，发现 PREFIX 的 B 分数应使用 B 当帧实际选择映射；旧代码在 B 已选择 keep 时仍固定评分 swap，可能制造伪分歧。已改为对 `b_mapping` 评分并新增回归断言，纯逻辑测试更新为 `7 passed`。该修正未改变协议阈值、父配置或已完成的原生校准轨迹。
- **精确下一步：** 使用锁定的 Hungarian@0.3 在 train32 原生闭环上执行一次 A/B 因果事件枚举；仅当存在至少一个可评分事件且 SELF/PREFIX/MIX 至少两种裁决发生分歧时，才自动开放一次 dev8 四组闭环。

## 2026-12-01：S15 阶段 B 因果事件资源门通过

- **枚举范围与等价：** 使用锁定的 Hungarian@0.3 在 train32 32/32 视频执行一次双分支枚举，枚举闭环始终提交 A；32 个输出与校准父配置逐字节一致。墙钟 `1,028.686 s`（约 `0.286 GPUh`），物理 GPU1 峰值 `745 MiB`。
- **覆盖与分歧：** 共触发 47 个事件，其中 45 个至少有 1 个有效后续评分帧；45 个可评分事件交叉表为 `A/A/A=37`、`B/A/B=3`、`A/B/B=3`、`A/B/A=1`、`B/B/B=1`（顺序 SELF/PREFIX/MIX），共有 7 个事件至少两种规则裁决不同。47 个事件中 40 个到达完整 t+6 且双方可见，7 个以含缺测的 horizon 结束；详细分母和逐帧分数保留在数据盘事件 JSONL。
- **资源门：** “零可评分事件”与“全部三规则一致”两项停止条件均未命中，因此按预注册协议自动开放唯一一次 motion_dev8 四组闭环。这里是可检验性资源门，不是研究效果结论。
- **精确下一步：** 生成 dev8 固定检测缓存，随后在同一 Hungarian@0.3 父配置上完整运行 NATIVE/SELF/PREFIX/MIX；运行后用 CPU TrackEval 检验 C 门，并以 MIX 同状态事件的离线 GT 锚定检验 D 门，不在 dev8 上重选任何阈值。

## 2026-12-01：S15 阶段 C/D 闭环、完整性审计与报告收尾（`COMPLETED` / `STOP_CURRENT_METHOD`）

- **阶段 C/D `motion_dev8` 闭环评测（`Hungarian@0.3`，`7,565` 帧，`0` 优化器更新，推理 `seed=13`）：**
  - 先原子缓存 `dev8` 共享 FP32 DETR 检测/框/类别/query embedding（`s15_cache_dev8_v1`），再运行 `NATIVE/SELF/PREFIX/MIX`（`s15_c_dev_v1`）与 CPU TrackEval（`s15_c_dev_eval_v1`）：
    - `NATIVE`: HOTA `71.618688`、DetA `84.935421`、AssA `60.535204`、IDF1 `75.231450`、MOTA `94.966646`、IDSW `692`、FP `2,147`、FN `1,243`、Frag `1,006`。
    - `SELF`: HOTA `72.106850`、DetA `84.935647`、AssA `61.366814`、IDF1 `75.606676`、MOTA `94.967879`、IDSW `691`（`25` 触发 / `5` commits `B`）。
    - `PREFIX`: HOTA `72.152436`、DetA `85.006475`、AssA `61.393893`、IDF1 `75.554738`、MOTA `94.966646`、IDSW `695`（`26` 触发 / `3` commits `B`）。
    - **`MIX`**：HOTA **`72.152436`**、DetA `85.006475`、AssA **`61.393893`**、IDF1 **`75.554738`**、MOTA `94.966646`、IDSW `695`（`26` 触发 / `3` commits `B`）。虽然通过绝对底线与 `NATIVE` 对比（`+0.533748` HOTA / `2/6/0` 逐视频胜平负，仅 `0037 +4.377955`、`0044 +0.299942`），但 **`MIX` 与 `PREFIX` 在 `8/8` 序列轨迹文件逐字节完全一致**（相对增量 `+0.0` HOTA / `+0.0` AssA、`0/8` 胜），IDF1 略低于 `SELF`（`-0.051938`），**C 门失败（`metric_and_sequence_gate_pass = false`）**。
  - **机制与耗时（`s15_d_mechanism_v1`、`s15_c_timing_v1`）：** `MIX` `26` 个共同状态事件中，`15` 个缺稳定互异 `pre2` GT 锚、`8` 个决胜帧存在缺测，仅 **`6` 个完全可标注**（`12` 个检测）；这 `6` 个事件 A/B 最终映射均一致，故相对 `SELF` 与 `PREFIX` 净收益均为 `0/0/0`（`unchanged = 12/12`），**D 门失败（`mechanism_gate_pass = false`）**。`dancetrack0027` 前 200 帧同步端到端中位数（`0` 触发）：`MIX` `14.175s` vs `NATIVE` `10.787s`（`1.314x <= 1.5x`，通过成本门）。
- **审计、资源与完整报告交付（Stage E）：**
  - 全部 GPU 阶段显式使用物理 GPU 1（`CUDA_VISIBLE_DEVICES=1`，`cuda:0 -> physical GPU 1`，峰值 `1,363 MiB`，GPU 0 仅桌面进程未使用）；所有成功 GPU 阶段墙钟求和下界 **`1.853 GPUh`**（`6,670.81s`，未含计时器外前置模型构建，非精确毛卡时），数据盘新增约 **`589.5 MiB`**（`<= 40 GiB`）。
  - 同家族临时完整性审计（[EXPERIMENT_AUDIT.md](../reports/feasibility/s15_motip_branch_evidence_v1/EXPERIMENT_AUDIT.md)）判定 **`WARN`**（`dirty_runtime_source_and_development_only_scope`）：确认原始指标、GT 隔离及评分公式真实可复算，披露官方权重存在 DanceTrack train 重叠、运行时未同期记录未跟踪源码哈希、以及三项潜伏实现限制（`active_pair_limit_frames` 死计数器、`_finish_event(winner="A")` 参数可被规则覆盖 [本轮唯一 `no_legal_b` 事件仍选 `A` 未影响结果]、A/B 出生词槽为隐式共序）。同步完成 [CLAIMS_FROM_RESULTS.md](../reports/feasibility/s15_motip_branch_evidence_v1/CLAIMS_FROM_RESULTS.md) 并执行 [`export_s15_report.py`](../scripts/export_s15_report.py) 导出完整报告包（`10` 行总体、`224` 行逐视频、`3` 例案例、`checks.json` 全校验 PASS [独立实验复现标记 `NOT_RUN`]、`artifacts.json` `32/32` 哈希校验通过），同步更新 [reports/README.md](../reports/README.md) 与 [LATEST](a2a/LATEST.md)。
- **裁决与精确下一步：** 正式执行 **`STOP_CURRENT_METHOD`**——终止 S15 有限分支 / `MIX` 实现，不开启 `13/37/73` 多 seed、完整 DanceTrack `val`/`test` 或 `SportsMOT`，禁止在 `dev8` 上继续微调 `MIX` 权重；由研究端审阅报告、审计与 `CLAIMS_FROM_RESULTS.md` 后再设计独立可检验的新 Route C 假设。

## 2026-12-01：S15 复盘、7 卡资源定位与 S16 可训练 MOTIP 双尺度记忆＋交互 DiT/FM 探针设计

- **完成内容（研究端本地审阅与新实验设计）：**
  1. 拉取远端 `6bf4726` 并完整核阅 S15 报告、逐视频指标、机制诊断、完整性审计与 `CLAIMS_FROM_RESULTS.md`：确认冻结 MOTIP + 有限双分支启发式触发过窄（`26/592,042` 活跃对、`0` 增优于 `PREFIX`、原生全部 `692` IDSW 中 `574` 例集中于 `0012/0020/0044` 密集交互段却未受任何有效干预），正式闭合所有无训练局部规则外挂线。
  2. 核清服务器实有 `7` 张可用 RTX 4090（物理 GPU 1–7，GPU 0 永久禁用）条件并结合 11 月 DiT/FM 批判性调研与最新文献（MOTIP / MOTIP2 / DiffMOT / DiffuTrack / MoFlow / DiffusionTrack），起草 **[S16 任务书](a2a/S16_MOTIP_TRAINABLE_MEMORY_AND_DIT_PROBE_TASK.md)** 与 **[S16 版本化协议](../manifests/protocols/s16_motip_trainable_memory_and_dit_probe_20261201.yaml)**，同步更新 [LATEST](a2a/LATEST.md)、[README](../README.md) 与 [创新主张台账](research_governance/innovation_registry.md)。
  3. **S16 核心三阶段规划：** ① **Stage B1** 建立官方 MOTIP 在未见过官方 `DanceTrack val`（25 段, 25,508 帧）的基准与 `newborn` 断片/在场互换错因比例；② **Stage B2（Tier 3）** 在 `gap ∈ [2,15]` 多智能体交互遮挡缺口上严格对比同构 `FM_INTERACT`（DiT + 流匹配）与确定性 `DET_INTERACT`（禁 GT 选样），给出明确去留证据；③ **Stage C（Tier 1）** 严格禁止加载 `train`/`dev8` 预训练 MOTIP 权重，仅从无泄漏 COCO Deformable-DETR 起步，7 卡 DDP 在 `motion_train32` 对称训练原版 **`M_BASE_CLEAN`** 与 **`M_OUR_TIER1`**（`DualScaleContext` 冲突门控双尺度上下文 + `L_inst_nce` 近邻同装实例对比 + `p_occ_drop` 遮挡删框拒绝），设立 `dev8` `HOTA >= +1.5 / AssA >= +2.0 / 密集三段 IDSW -15%` 晋级门槛，过门即入 S17 多 seed 与官方全量 `val`/`test` + `SportsMOT`。
- **范围与限制：** 本轮仅做研究审阅与 S16 任务/协议设计，未执行 GPU 运行或修改上游权重；工作树保持未提交、未推送。
- **精确下一步：** 用户确认 S16 文档并授权提交/推送后，由服务器按 [LATEST](a2a/LATEST.md) 领取 **S16** 在物理 GPU 1–7 上从 Stage A 开始执行至 Stage E 并返回 `reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/`。

## 2026-12-01 · 研究端复核 S15 并审阅 S16 v1

复算 S15 dev8 总体及逐视频差值，确认 MIX 与 PREFIX 的九项指标逐行一致，MIX 对 NATIVE 的 HOTA 增量集中在 0037 和 0044。审查 S16 任务书、YAML、G1 val 记录及固定版 MOTIP 的正式训练和检测预训练配置。结论为停止 S15 联合评分；建议 S16 以干净初始化的单机制训练对照为主，FM 离线探针限额独立。风险包括检测器训练谱系、val 历史使用、三处干预无法单独归因、七卡预算及 FM 晋级口径。详见[研究审阅](s16_research_review_20261201.md)。未访问服务器原始产物、重评或启动训练，未改动现行 S16 协议。精确下一步是执行前明确训练两臂、唯一预算分支及主指标；若 v1 已开始则按其原冻结范围解读。

## 2026-12-01 · S16 前的候选论文路线讨论

本地复核 [S15 逐视频 CSV](../reports/feasibility/s15_motip_branch_evidence_v1/per_sequence_metrics.csv) 与总体表。NATIVE 在 0012/0020/0044 合计 574/692 次 IDSW，其中 0020 占 338 次；MIX 在 0037 的 HOTA 增加 4.378 点、IDSW 由 16 降到 15，在 0044 的 HOTA 增加 0.300 点、IDSW 由 144 升到 148。该汇总无法识别具体错因或错误持续时间。结合 [S16 执行前审阅](s16_research_review_20261201.md)，本次讨论了三种可区分的解释：读入了不可靠的近期历史、训练时缺少真实错配后的恢复监督、缺口重现时确定性运动证据不足。首选在洁净原生 MOTIP 上单独检验冲突条件下的长短时历史读取；真实错误后的恢复训练作为有条件的备选；FM 保留原 B2 小预算探针定位。以上为选题讨论，未新增执行任务或结果，未访问服务器、训练或重跑 TrackEval。

下一步是核实 S16 v1 的服务器执行状态。若尚未启动，研究端先在新版任务书和协议中锁定可负担的干净原生/单机制两臂、阈值校准、训练步数及晋级门，再下发；若已启动，按 v1 完成并仅归因到三项改动的组合。本次讨论未修改执行入口或协议。

## 2026-12-01 · S16 运行期间的路线 A 研究交接

用户确认服务器正在执行 S16 v1，本地未收到该轮报告或运行锁。已同步 [当前入口](a2a/LATEST.md)，原任务书和原协议保持执行时版本。对 S15 逐视频 CSV 再次核得三段合计 574 次原生 IDSW、0037 的 16→15 与 +4.378 HOTA。核对 MeMOT、HMP、TrackRefine 等先例，完成[路线 A 交接稿](research/route_a_history_conflict_handoff_20261201.md)和[条件式协议 v0.1](../manifests/protocols/route_a_history_conflict_candidate_v0_1.yaml)。候选问题聚焦历史冲突归属，两个对照分别保留同帧平均拥挤度或使用简单局部权重；给出双人 IoU 对称时不可区分的解析边界。此阶段为研究设计，未访问服务器，未执行跟踪或训练。

下一步是接收 S16 报告，核实际两臂谱系、数据暴露和阈值政策，分别按 v1 判定 C 和 B2；C 达门且产物兼容时，将 A 归因消融纳入冻结确认计划。否则按交接稿相应分支收口。

## 2026-12-01 · 为 S16 回传准备真实错配恢复训练备选

完成[备选 B 研究交接](research/route_b_identity_recovery_handoff_20261201.md)和[条件式协议 v0.1](../manifests/protocols/route_b_identity_recovery_candidate_v0_1.yaml)。核对 S10 报告的 31,791/31,940 持续尾段观测及 S14 的单事件集中度，并核查真实错误训练、事件监督与空间交换增强先例。两者的模型和观测分母均不能推出干净 MOTIP 的机会率。文档给出原词槽代次、解码器可见锚点、真实错误与同对象同长度错时对照、同状态恢复与自然闭环的区分。24 个可配平事件及 6 段视频等数字仅为草案投入门槛。

当前唯一执行任务仍是用户已确认运行的 S16 v1，本地没有其结果包。本次未登录服务器、训练或重评。下一步先按原协议裁决 C/B2；若优先路线退出，再从已有 train32 原生轨迹、词槽与候选导出盘点 B 的可恢复机会。仅有公开 MOT 轨迹时，将内部候选状态标为未知。

## 2026-12-01 · 在线多人跟踪文献、基准与评测调研

完成[研究报告](research/mot_literature_datasets_methods_metrics_20261201.md)，纳入六个数据集、候选检测到长程图关联的八类方法比较，并讨论 HOTA/DetA/AssA、IDF1、CLEAR 和时间尺度指标。核对 DanceTrack 官方仓库的 CodaBench 迁移、SportsMOT 官方项目的比赛划分与跟踪预训练限制，以及 MOT17/MOT20 原站的评测归档公告。已逐行对照 MOTIP、FDTA、MOTIP2 原文 HTML 表格，校验 8 行 × 4 项指标、两组手算示例与报告的 8 个本地链接。公开分数为作者报告，未独立重跑模型；未提交测试或验证评分后端。研究报告入口已加入 LATEST。

当前仍由服务器运行 S16 v1，本次无实验执行。精确下一步为收到 S16 后先核对 C 与 B2 的原有门和实际配置，再按报告第六节从已有证据区分候选缺失、旧 ID 失效、位置偏差与身份分配错误。

## 2026-12-02 · 评测指标算例实现复核

对[调研报告第五节](research/mot_literature_datasets_methods_metrics_20261201.md)的两个 100 帧合成例直接调用项目锁定的 TrackEval `12c8791b` 的 HOTA、CLEAR、Identity 指标函数。两个例子同为 1 IDSW、0 Frag、99 MOTA，HOTA 分别为 70.710678 和 90.553851，七项指标各自通过数值断言。CPU 验证未涉及数据集读取、忽略区处理或任何真实视频跟踪。下一步仍为收到 S16 后按原门审阅。

## 2026-12-02：S16 Stage A GPU5 PCIe 掉线事故复盘、隔离与六卡 v2 修订（暂停执行）

- **事故事实：** 事故前仅启动了 S16 Stage A 的七卡 100-step 工程吞吐摸底（`CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7`, world size 7；GPU0 未暴露）。内核在 `2026-12-01 21:11:54+08:00` 先报告 PCIe port `0000:99:02.0` `Link Down / Card not present`，随后物理 GPU5（PCI `0000:9c:00.0`, UUID `GPU-b3f1c540...`）报 `Xid 79 / GPU has fallen off the bus`，同秒全八张 NVIDIA 卡报 `Xid 154 / Node Reboot Required`。`nvidia-modeset GPU:5` 超时从 21:12 起每五秒重复至次日重启，是掉卡后果而非首个错误。未发现此前 Xid、CUDA OOM、热关机、MCE 或更早 AER 证据。
- **结果与范围：** 100-step 命令虽打印约 `171.566s` 的 nominal completion，但故障发生在完成边界，故 `s16_a_ddp100_v1` 标记为 `INVALID_HARDWARE_CONTAMINATED_ENGINEERING_PROBE`，其吞吐投影不得使用，也不是科研结果。已知训练循环下界约 `0.334 GPUh` 仍计入资源。S16 B1/B2/C/D/E 均未开始；没有 HOTA/AssA/IDF1 新结果。
- **隔离与科研调整：** 新增 [事故说明](incidents/GPU5_PCIE_LINK_LOSS_20261201.md)和 [S16 v2 协议](../manifests/protocols/s16_motip_trainable_memory_and_dit_probe_20261202_v2.yaml)。物理 GPU0 与 GPU5 均禁用，临时 allowlist 固定为 `1,2,3,4,6,7`；科学问题、数据、对照、损失和晋级门不变，Stage C 改为两臂完全对称的六卡 DDP。事故前 v1 原样保留。临时 `run_s16_stage_a.py` 已同步去除 GPU5 并加入 `GPU_EXECUTION_PAUSED=True` 的前置硬守卫，在再次批准和 smoke 实现复核前，benchmark 子命令会在创建 CUDA 工作前拒绝执行。
- **验证与限制：** 本轮只读核对 previous-boot journal、PCI/UUID 映射、进程状态和 Git 工作树；未启动 `nvidia-smi`、CUDA、GPU health probe，未挂载重启后缺失的 `/media/imc/data`，也未做 BMC/SEL、功耗/温度、riser/slot 或实体硬件诊断。当前只能高置信度定位 GPU5 PCIe 链路掉线这一直接原因，不能区分卡本体、slot/riser/switch、供电瞬态或驱动缺陷。
- **事故复盘时的停止点。** 当时待用户再次批准六卡安全探针。后续批准和执行记录见下一节。

## 2026-12-02：S16 v2 六卡 Stage A 安全 smoke 与运行时配方锁完成

- **授权与每次运行前检查：** 用户于 `2026-12-02T17:40:47+08:00` 批准在排除 GPU5 后使用六卡继续。入口改为固定 UUID 白名单，仅允许物理 GPU `1/2/3/4/6/7`（逻辑 `cuda:0..5` 同序映射）；每个 attempt 前后均核对 `/proc` 的 physical-index/PCI/UUID 映射、仅对允许 UUID 做定向 NVML 查询、确认无计算进程，并保存当前 boot 内核 Xid/PCIe/modeset 错误差分。GPU0/GPU5 从未进入 CUDA 可见列表。
- **完成的工程 attempts：** `s16_a_ddp10_sixgpu_v1`（10 步，`22.305773s`）、`s16_a_ddp100_sixgpu_full_v1`（全微调 100 步，`166.994781s`）、`s16_a_ddp100_sixgpu_frozen_detr_v1`（`DETR_NUM_TRAIN_FRAMES=0` 且 DETR 参数冻结，100 步，`160.613205s`）均 6/6 ranks 正常退出。三次 postflight 均为 `PASS`、新增 Xid/Link Down/Card not present/modeset 错误均为 `0`，结束后六卡恢复空闲。遥测最高温度 `66°C`、最高功率 `329.55W`；NVML 观测最高占用 `23,801 MiB`，PyTorch rank 峰值分配最高 `15,209.82 MiB`。
- **配方与预算决定：** 全微调 10 epoch 双臂线性投影约 `51.495` 墙钟小时 / `308.968 GPUh`；冻结 DETR 仍约 `49.527` 小时 / `297.161 GPUh`。依预写 `8h / 55 GPUh` 门，Stage C 锁定为两臂均冻结 DETR、各 `1 epoch`（投影约 `4.953h / 29.716 GPUh`）。该缩短配方只保证预算对称，不保证充分收敛，最终不得把潜在欠拟合解释成方法机制失败。三个有效六卡 attempt 合计 `0.583190 GPUh`，连同事故 attempt 下界累计 Stage A `0.916789 GPUh <= 2.0 GPUh`；当前运行目录约 `400 KiB`。
- **验证证据与限制：** `tests/test_s16_stage_a.py` `5 passed`，协议 YAML 解析与 `git diff --check` 通过；原始 summary/preflight/postflight 位于 `/media/imc/data/mot-data/runs/s16_motip_trainable_memory_and_dit_probe_20261201/`。10-step summary 内旧版脚本给出的 10-epoch外推字段不具权威性（启动/预热占比过高），已保留原 attempt 并在后续源码修正为 `safety_smoke_only`，未覆盖旧证据。首次运行补齐了标准 ResNet-50 ImageNet 缓存 `resnet50-0676ba61.pth`（约 97.8 MiB）。没有进行 BMC/物理硬件修复，因此 GPU5 仍可能在驱动层自发故障；应用白名单只能防实验误用，不能提供电气隔离保证。
- **精确下一步：** 进入 S16 Stage B1：实现并执行官方 MOTIP 在完整 DanceTrack `val` 25 段上的 `object-max@0.2` 与 `Hungarian@0.3` 两条件闭环评测及错因导出；每个 GPU attempt 继续使用同一映射/空闲/内核前后门。未执行 commit/push。

## 2026-12-02：S16 Stage B1 完整 DanceTrack val 官方基线与 CLEAR 事件分解完成

- **执行与安全：** 新增 `scripts/run_s16_b1.py` 与 `tests/test_s16_b1.py`，复用已验 S15 MOTIP 推理原语但将路径、官方权重和安全守卫绑定至 S16 `val25`。`s16_b1_val_cache_v1` 在物理 GPU1 UUID 上缓存 25 段/25,508 帧（`1083.453s`，峰值 `1,365 MiB`，缓存 `257,908,926 bytes`）；`s16_b1_val_tracking_v1` 复用同一缓存完成两个冻结条件共 50 个序列输出（`665.867s`，峰值 `745 MiB`）。两次运行前后完整允许卡映射/空闲检查均通过，GPU0/GPU5 未暴露，新增 Xid/PCIe/modeset 错误均为 `0`；B1 合计 `0.485922 GPUh <= 2h`。
- **官方 TrackEval 结果（`COMBINED_SEQ`, 0–100 points）：** `VAL_HUNGARIAN_030` 为 HOTA `64.520341157913` / DetA `75.529789924622` / AssA `55.372500419617` / IDF1 `69.753933841686` / MOTA `85.550837671221` / IDSW `2752` / FP `10455` / FN `19325` / Frag `4256`；`VAL_OFFICIAL_OBJMAX_020` 为 `64.485025405884 / 75.480413436890 / 55.348539352417 / 69.462958012587 / 85.554835041839 / 2795 / 10425 / 19303 / 4270`。两组均覆盖 25/25 序列与全部 25,508 帧，零训练、零 GT 推理输入。
- **完整 CLEAR@IoU0.5 事件普查：** 逐帧严格复现 TrackEval 的连续优先 Hungarian 匹配，逐序列和总体 IDSW 与官方结果完全相等。Hungarian 的 `2752` 次 IDSW 中 `1107`（`40.23%`）发生在至少一帧未匹配后的重获，`1645`（`59.77%`）为连续帧在场切换，`892`（`32.41%`）切到该帧首次出现的 tracker ID，`1752`（`63.66%`）伴当前 GT 与另一 GT 的 IoU≥0.30；另有 `4256` 次全部重获事件，其中 `1107` 次改变 tracker ID。该分解是离线描述，GT 不进入推理。
- **报告与验证：** 已导出 [S16 A+B1 部分报告](../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/README.md)：`aggregate_metrics.csv` 2 行、`per_sequence_metrics.csv` 50 行、完整诊断与服务器事件哈希；官方 detailed CSV 共 `468` 个值交叉核对最大浮点差 `2.873e-06` points、计数零差异。B2/C/D/E 尚未运行，系列状态保持 `PARTIAL`。
- **精确下一步：** 按冻结协议实现并执行 B2：`train32 -> dev8` 的 `CONST_VEL`、同构 `DET_INTERACT` 与 `FM_INTERACT`（2/4 Euler、K=8、禁止 GT 选样）分层遮挡缺口探针；不因 B1 的 Hungarian 略优结果改动 B2 设计。未执行 commit/push。

## 2026-12-02：S16 Stage B2 按固定 GPU1 UUID 完成离线探针

- **运行与安全验证。** CPU 构建 `s16_b2_dataset_v1`，按协议生成 train32 的 24,576 个窗口及 dev8 的 9,216 个窗口。DET / FM 共用样本与 1,289,796 参数结构，各执行 40 epoch、7,680 次优化更新，均记录零非有限步。两次训练与一次评估均使用物理 GPU1 的固定 UUID，各自保存启动前和退出后的 PCI/UUID/占用检查。三次退出正常，内核监控均未发现新增 Xid、GPU PCIe Link Down 或掉卡。GPU0 和 GPU5 未参与 CUDA。
- **运行中落实的设计。** B2 开跑前将共享模型宽度调至任务原定容量带，待匹配的终点框只用于评估和训练标签。开发样本只有 4 个自然断标窗口，其余为人为遮蔽下的真实框轨迹。窗口可能重叠，邻居用 GT 轨迹整理。当前结果只能解释这一套离线输入和样本选择。详见[运行协议](../manifests/protocols/s16_b2_interaction_dit_fm_runtime_20261202.yaml)。
- **回传证据。** [B2 指标](../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/b2/offline_metrics.csv)覆盖 4 个条件 × 9 个序列层级 × 4 个 gap 层级，共 144 行。另保存两臂的曲线、18 个固定哈希抽取的配对诊断案例、原始逐事件哈希和资源。独立读取原始分数的脚本逐项复算，与原导出最大差为 `1.4210854715202004e-14`。结构、命令、安全日志和产物路径均见[运行清单](../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/b2/run_manifest.json)及[检查记录](../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/b2/checks.json)。
- **补充 Stage A 证据边界。** 旧 runner 丢弃了上游训练指标，三次六卡工程探针留下正常退出、步数、内核日志及资源遥测，却没有逐步 loss/梯度有限性记录。Stage C 双臂长训前的短测需记录逐 rank 的有限性。
- **精确下一步。** 已重新核对 COCO-only 权重的 SHA-256 和干净的上游 MOTIP 跟踪源码版本，均与 S16 v2 相符。审阅并冻结 [Stage C 运行协议草案](../manifests/protocols/s16_c_runtime_proposal_20261202.yaml)中的各项损失定义，再实现零改动等价与两臂逐 rank 短测。C/D/E 尚未执行。工作树未提交或推送。

## 2026-12-02：S16 Stage B2 复核及 Stage C v3（`3 epochs` 全微调 + 三件套）冻结

- **合并与审阅 B1/B2：** 拉取并快进合并远端 `944607c`，保留全部 6 份研究侧新增调研/候选交接文档及 6 条日志记录后清理 `stash@{0}`。确认并正式接受 Stage B2 的 **`DROP_FM_RETAIN_DETERMINISTIC`** 结论（4 步 FM 相对 DET 仅 `+1.2044` 个百分点 Top-1 与 `+2.6389` 个百分点 AUROC，未过 `3` 点门），不再向离线流匹配 ODE 采样分支追加算力。
- **冻结 Stage C v3 科学定义与预算（经用户授权）：** 针对 Stage A 六卡实测“冻结 DETR 仅快 `3.8%`（`160.613s` vs `166.995s` / 100 步）”且从 COCO-only 权重出发冻结检测器极易造成严重欠拟合，正式废除“冻结 DETR + `1 epoch`”草案，在 [s16_c_runtime_v3_20261202.yaml](../manifests/protocols/s16_c_runtime_v3_20261202.yaml) 与 [LATEST](a2a/LATEST.md) 中冻结：
  1. 两臂（`M_BASE_CLEAN` vs `M_OUR_TIER1` 三件套整包）均采用与 Stage A 一致的 **全微调 DETR（沿用上游 `DETR_NUM_TRAIN_FRAMES` 正数配置，严格无 DanceTrack `train` 预训练权重重叠）**，同训练 **3 epochs**（`16,653` 步/臂），采用对称 `MultiStepLR(milestones=[2], gamma=0.1)` 与最后 epoch 权重单次 `dev8` 闭环读取（`object-max@0.20`）；
  2. 锁定 `DualScaleContext`（纯粹因果预测框/分数输入）、`L_inst_nce`（`tau=0.07, lambda=0.25`）与 `Occlusion-Drop`（`p=0.20, lambda=0.20`，仅屏蔽被删检测历史写入并约束删失 ID 后验 `<= 0.20`）的完整定义；
  3. 放宽 Stage C 预算上限至 **`22.0h` 墙钟 / `132.0 GPUh`**（全系列 `<= 145.0 GPUh`），继续严格禁用物理 GPU0 与 GPU5，并保留开跑前多卡短测等价、因果与逐 rank 有限性门禁。
- **未执行 / 下一步：** 本次仅更新研究侧冻结协议与文档，未触发 GPU 训练，未提交或推送 Git；待用户提交/推送或同步服务器后，由服务器按 [LATEST](a2a/LATEST.md) 与 [Stage C v3 协议](../manifests/protocols/s16_c_runtime_v3_20261202.yaml) 实现短测门禁并在通过后自动执行 Stage C–E。

## 2026-12-03 · S16 Stage C v3 两臂训练完成，dev8 恢复评测

- 从 `290bf1b` 执行冻结协议。六卡短测完成共享参数逐字节比较、关停新增项的输出等价、未来帧扰动与推理输入隔离检查，最终每臂六个 rank 均通过 20 步有限性检查。保留之前的采样索引、张量设备和 NCE 回传失败记录。实际相关命令、代码哈希、短测和预算门禁存档于服务器 `runs/s16_motip_trainable_memory_and_dit_probe_20261201/stage_c_v3/runtime_lock.json`。
- `s16_c_base_train_v1` 与 `s16_c_tier1_train_v1` 均完成 train32 的 3 epoch。逐 rank 复核每臂 16,653 步，所有记录的 loss、DETR 与跟踪梯度范数均有限。两臂共同参数初始哈希一致，训练仅用物理 GPU 1、2、3、4、6、7，合计 104.1765 GPUh（未含短测和评测）。退出检查未发现新增 GPU 硬件错误。
- 首个 baseline 评测 `s16_c_base_dev8_v1` 在 checkpoint 加载阶段退出，未产生推理帧。保留原 attempt，针对现有已核验哈希的训练产物修正 PyTorch 路径类型及内置 scheduler 的兼容加载。在 CPU 逐字节核验两个最终 checkpoint 后，由 `eval_compatibility_retry_v1` 接续 baseline `s16_c_base_dev8_v2` 和 Tier 1 `s16_c_tier1_dev8_v1`，均使用 GPU1。下一步等待两组完整输出，完成 TrackEval、离线诊断与交接。

## 2026-12-03T17:51:18.269974+08:00 · S16 Stage C–E 执行与回传

- **执行结果。** 两臂各完成 dev8 的 8 段、7,565 帧。自动导出触发 `PASS_WHOLE_PACKAGE_GATE`，HOTA / AssA / IDF1 分别增加 1.984 / 2.674 / 2.604 个百分点，HOTA 胜出 5/8，拥挤三段 IDSW 减少 38.91%。Stage C 计 105.0935 GPUh，随后在 Stage E 停止。[权威报告](../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/README.md)
- **交接校核。** 两行总体及十六行逐视频的 162 个字段与官方全精度源一致，原始 TrackEval 明细舍入误差最大 0.000002917 个百分点。检查确认报告覆盖、原始和导出产物哈希、正式评测谱系及 GT 使用边界。复核读取已存在的记录，未复跑实验。[校验记录](../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/checks.json)
- **协议偏差及精确下一步。** 同模型家族暂定审计判定 `FAIL`。训练历史使用 GT 匹配的轨迹槽位和掩码，原短测固定槽位，漏掉了该输入边界。Tier 1 的查询还执行协议未明确规定的运动距离加权混合。正式在线评测保持 GT 隔离。晋级暂缓，研究端先裁定偏差及产物可复用范围。执行停止于 Stage E，未开展多种子或 Route A，工作树未提交、未推送。[审计](../reports/feasibility/s16_motip_trainable_memory_and_dit_probe_20261201/c_v3/EXPERIMENT_AUDIT.md) · [服务器交接](a2a/S16_STAGE_C_V3_SERVER_RETURN_20261203.md)

## 2026-12-03 · S16 C v3 研究端复核与 S17 无泄漏 `train32` 检测底座立项

- **复核结论（晋级暂缓，先建洁净检测底盘）：** 拉取 `72d7ef1` 并复算 `c_v3` `aggregate_metrics.csv` 与 `per_sequence_metrics.csv`：整体 HOTA `41.552716 -> 43.537059`（`+1.984343`）、AssA `27.380973 -> 30.054545`（`+2.673572`）、IDF1 `+2.604456`、IDSW `5090 -> 3201`，拥挤三段 IDSW 降 `38.91%`；但逐视频拆解显示增益集中于中低密段（`0053 +11.187`、`0033 +9.853`、`0086 +3.859`），最拥挤的 `0020`（`-1.929`）与 `0012`（`-1.410`）反而下降且 `FP` 总涨 `+602`、`DetA` 滞留 `63.938 / 64.068`（因 `COCO-only` 起步仅对 clip `4/30` 帧反传 DETR 3 epochs）。核对源码 [s16_c_core.py](../scripts/s16_c_core.py) 与 [run_s16_c.py](../scripts/run_s16_c.py) 确认：审计 `FAIL` 既因原生 MOTIP 训练槽位为 GT 匹配构造（与原协议绝对字面冲突），更因源码额外加入未写入冻结协议的 `softmax(-distance/0.02)` 查询特征混入，无法归因记忆门控且疑似反伤高密 `0012/0020`。故保持晋级暂缓，不启动多 seed 或原地重跑低底盘对比。
- **立项 S17（[任务书](a2a/S17_CLEAN_DETR_FOUNDATION_TASK.md) / [协议](../manifests/protocols/s17_clean_detr_foundation_20261203.yaml) / [LATEST](a2a/LATEST.md)）：** 经用户确定先执行 **S17 洁净检测器打底**（纯基建无新方法主张）：沿用 `MOTIP@ffc0e905` 官方单帧检测预训练入口（`ONLY_DETR=True`），严格仅用 `motion_train32`（`34,231` 帧，零 `dev8` 重叠）从 `r50_deformable_detr_coco.pth` 微调共享 `DETR_TRAIN32_CLEAN`（物理 GPU `1,2,3,4,6,7`，GPU0/GPU5 禁用；Stage A 测速按阶梯 `[上游默认, 15, 12, 10]` 锁定 `<= 16h / 96 GPUh` 最大周期），并在 `dev8` 上单次对比 `DETR_COCO_INIT` vs `DETR_TRAIN32_CLEAN`（过门条件 `DetA >= 72.0` 且 `>= +8.0`、至少 `7/8` 段胜出）后停在 Stage E 交回研究端锁 `S18`。
- **范围与限制：** 本轮仅做结果核对与 S17 任务/协议撰写，未运行 GPU，工作树未提交/未推送。

## 2026-12-03 · S17 Stage A 通过，Stage B 已启动

- 从 `origin/main` 快进到 `1575ec3`。核对 MOTIP `ffc0e905` 的官方单帧 `ONLY_DETR` 入口。COCO 初始化和划分 SHA-256 与冻结协议一致，train32 与 dev8 的序列名和解析路径均无交集。证据在数据盘 `runs/s17_clean_detr_foundation_20261203/source_audit.json`。
- 首个短测因静态 DDP 端口 0 被传给 worker 而停止，未进入优化。固定空闲端口后重试通过。10 步与 100 步两次短测覆盖物理 GPU 1、2、3、4、6、7，逐 rank loss 和梯度范数均有限，前后映射和新增 GPU 错误检查通过。
- 100 步最慢 rank 用时 35.67 秒。从预算阶梯锁定 20 epoch、每轮 2,853 步和 34,236 帧次曝光（含 5 帧 DDP 补齐），原样保留第 15 epoch 的学习率里程碑。计入短测、缓冲和预留，预计 6.75 小时、36.43 GPUh。锁定配方和精确命令见 `runtime_lock.json`。正式训练 `s17_b_train32_v1` 已启动。
- 首个完整 epoch 完成 2,853 步。复核了 17,118 条逐 rank 记录的步数连续性及 loss、梯度和学习率有限性。已进入第二个 epoch。评测读取、TrackEval 聚合与报告导出已通过 CPU 合成样例，dev8 正式评测尚未开始。
- **精确下一步。** 自动核对完整训练和末轮 checkpoint，继续在物理 GPU1 进行两组各一次 dev8 前向，再 CPU 评分与导出后停在 Stage E。此记录仅为工程验收与运行状态。[当前任务](a2a/LATEST.md)

## 2026-12-04T02:27:00.212562+08:00 · S17 执行回传

- 已完成 20 epoch、57,060 步。Stage B 校验 342,360 条有限的逐 rank 记录和末轮权重 CPU 零差重载。两组 GPU1 单次评测各完成 8 段、7,565 帧。GPU0 与 GPU5 全程排除。Stage A 至 E 实测 7.840 小时、46.056 GPUh，2026-12-04 02:27（北京时间）停止。
- DetA 55.893 → 67.219（+11.326 个百分点），逐视频胜出 8/8。DetA 距冻结绝对门 72.000 差 4.781 点，判定 `FOUNDATION_GATE_NOT_MET`。拥挤三段的末轮 DetA 为 57.544，其余五段为 82.407。[权威报告](../reports/baselines/s17_clean_detr_foundation_20261203/README.md)
- 交接前以现有源产物复核 162 个全精度导出字段、22 个阈值统计组、产物哈希及源码快照。末轮权重归档为候选检测基线。下一步由研究端检查已有拥挤场景误差并审定底座路线。未启动 S18 或其他 GPU 作业，未提交、未推送。[服务器交接](a2a/S17_CLEAN_DETR_FOUNDATION_SERVER_RETURN_20261204.md)

## 2026-12-04 · S17 检测底座复核与 S18 温启动纯净追踪对照立项

- **S17 复核结果（保留 `FOUNDATION_GATE_NOT_MET`，启用为 S18 共用温启动起点）：** 拉取 `08830ec` 并复算 `S17` `aggregate_metrics.csv`、`per_sequence_metrics.csv` 与 `learning_curves.csv`：20 epochs `ONLY_DETR=True` 训练平滑收敛（第 15 epoch 后 `lr` 降至 `1e-6`，末段 loss 约 `1.68~1.82`），`dev8 DetA` 由 `55.893132` 提至 `67.219162`（`+11.326030`，8/8 胜出、`FP 13737->6682`、`FN 20434->12200`）；非拥挤五段达 `82.407`（`0037=89.181 / 0024=88.558 / 0053=88.201 / 0033=83.779`）且 `0012` 达 `74.860`，仅因未在训练中见过的极端密集 `0020`（`53.405`、`FN=5801`）与 `0044`（`49.943`、`FP=4032`、`FN=3105`）拉低总盘至 `67.219 < 72.0`。维持 S17 判定不变，同时因 `epoch20.pth`（SHA256 `8438540dd3...cd6e`）已消除 COCO 欠收敛且审计仅 `WARN` 无 `FAIL`，决定采用其作为 **S18** 共用洁净底座起点。
- **立项 S18（[任务书](a2a/S18_CLEAN_WARM_MOTIP_MEMORY_TASK.md) / [协议](../manifests/protocols/s18_clean_warm_motip_memory_20261204.yaml) / [LATEST](a2a/LATEST.md)）：**
  1. **Stage A1（~5 分钟零训练补充检查）：** 物理 GPU1 单次前向扫描 `S17 epoch20.pth` 在 `{0.15, 0.20, 0.25, 0.30, 0.40}` 下 `0020/0044` 与全 `dev8` 的召回/误检分布；
  2. **Stage A2–E（修正合规 + 温启动 3 epochs 对称主对照）：** 从同一 `S17 epoch20.pth` 起步，**彻底删除 `S16 c_v3` 中未写进协议的 `unknown_features += mixture @ memory`（`softmax(-distance/0.02)`）空间混入**并对齐 MOTIP 原生训练槽位语义条款，经短测门禁后自动在物理 GPU `1,2,3,4,6,7`（严格禁用 GPU0 与 GPU5）对称训练 **`M_BASE_CLEAN` vs `M_OUR_CLEAN`** 各 3 epochs（`16,653` 步/臂，`milestones=[2]`, `DETR_NUM_TRAIN_FRAMES=4`）→ `dev8` 单次 `object-max@0.20` 闭环评测 → 附带 CPU `Route A` 冲突差异率预检与报告导出后停在 Stage E（预算上限 `Stage A1 <= 0.5 GPUh`、`A2–E <= 24h / 144 GPUh`）。
- **范围与限制：** 本轮未执行新 GPU 作业，尚未提交/推送。

## 2026-12-04 · 文档导航与 A2A 模板整理

- [首页](../README.md)集中提供当前交接、权威报告和备选路线入口。[LATEST](a2a/LATEST.md)折叠 S15 及更早的交接详情，[报告索引](../reports/README.md)补上 S14–S17 裁决与对应证据，更新 S01/S04 已由 S05 补齐的状态。早期快照和手册补充历史提示，[服务器配置指南](../服务器环境配置指南.md)和目录说明已对齐 GPU 0、GPU 5 排除及 UUID 预检要求。
- [任务模板](templates/server_experiment_task.md)明确区分可执行硬门、研究端审阅项和最后自动步骤。[报告模板](templates/report_bundle/README.md)分别记录执行覆盖、审计、科学门和停止点，并给出门槛实测与证据表。规范和模板改动用于后续交接。
- 已检查变更文档的本地链接、Markdown 差异及 S01/S04 补齐文件的记录数，核对 `LATEST` 中 S18–S16 原段落、S18 任务书、版本化协议与既有结果包保持原样。本轮只做文档核查，没有访问服务器、执行实验或独立复验结果。服务器 Stage E 回传后，先核对其任务版本、运行状态、裁决和权威报告，再与本地导航和日志条目合并。

## 2026-12-04 · S18 Stage A1 完成，A2 验收

- 快进至 `760edc0`，验明 S17 第 20 轮权重 SHA-256、上游 MOTIP 版本及 train32 与 dev8 的名称和解析路径无重叠。GPU1 单次前向完成 8 段、7,565 帧，耗用 0.0893 GPUh，前后硬件检查通过。五档离线评分共 55 行，0.30 的七项数值在 11 个范围均与 S17 精确一致。报告源为数据盘 `runs/s18_clean_warm_motip_memory_20261204/a1_sweep/`。
- 在 IoU 0.50 下，`0020` 的 0.30 档漏检为 5,801，降到 0.15 后同一 GT/帧键仍有 4,798 个未匹配。886 个匹配到分数落在两档之间的检测，117 个匹配变化涉及分数高于 0.30 的检测。`0044` 在 0.30 档的 4,032 个误检中，2,929 个分数高于 0.40。固定 Stage C 口径沿用检测阈值 0.30、newborn 阈值 0.60、`object-max@0.20`。
- S18 查询只接收共享投影，记忆仅融合到历史轨迹分支。CPU 测试通过共享参数与禁用后等价、未来扰动、固定训练槽位下 GT 框和分数变化不影响预测属性、在线推理忽略监督载荷等检查。离线官方汇总、CLEAR 回放与 Route A 差异统计通过合成样例核对，尚未产生 S18 闭环读数。
- 两臂六卡各 20 步门禁通过，240 条逐 rank 检查记录均有限，处理臂每个 rank 均有记忆、投影和 ID decoder 的非零有限梯度，且 InfoNCE 与遮挡监督均触发。两次前后检查新增 GPU 错误为 0。已锁定 A2–E 预算投影 18.707 小时、108.231 GPUh，核对运行与快照源码哈希一致。`M_BASE_CLEAN` 已进入正式训练。
- **精确下一步。** 后台依次完成两臂各 16,653 步与末轮 CPU 重载核验，再用 GPU1 对两臂各做一次 dev8 闭环，最后执行 CPU Route A 输入差异预检并导出到 Stage E。未启动其他试验，未提交或推送。[当前任务](a2a/LATEST.md)

## 2026-12-05T05:00:34.802708+08:00 · S18 Stage E

- 两臂各完成 3 epoch、16,653 步、99,918 次样本曝光，合计 199,836 条逐 rank 有限性记录。各完成一次 GPU1 dev8 闭环（8 段、7,565 帧）。GPU0 与 GPU5 排除，前后核对无新增 GPU 错误。A2 至 E 用时 17.564 小时、104.048 GPUh，05:00 停止。
- 整包达到五项数值门。HOTA 40.192 → 47.347（+7.154），AssA +9.121，IDF1 +8.057，8/8 段 HOTA 胜出。拥挤三段 IDSW 减少 25.36%，`0020` 的 AssA 下降 1.504 点。温启动基线低于 S16 C v3 的 41.553。CPU Route A 预检仅量化输入差异。
- 以服务器原始结果复核了 162 个指标字段、55 行阈值扫表、权威权重与逐 rank 日志，代码快照和现有 Git 导出完整。下一步由研究端依据现有温启动基线和拥挤错误证据审定路线，未开启 Route A 或多种子，未提交、未推送。[报告](../reports/feasibility/s18_clean_warm_motip_memory_20261204/README.md)

## 2026-12-05 · S18 复核与 S19（6 Epoch 充分收敛温启动对称对照）立项

- **S18 复核结论（五项门禁与审计通过，但须排除“仅加速收敛”解释）：** 复算 `S18` 总体与逐视频 CSV：`M_OUR_CLEAN` 去掉未申报空间查询混入后在 `dev8` 取得 `HOTA 40.192342 -> 47.346762`（`+7.154420`）、`AssA 26.396644 -> 35.517314`（`+9.120670`）、`IDF1 +8.057309`、`IDSW 4909 -> 3500`、`FP 6339 -> 5393`、`FN 14646 -> 14095`，逐视频 HOTA 与 IDF1 均 `8/8` 全胜，拥挤三段 IDSW 降 `25.36%`（`0012` 翻红 `+4.362`），`Route A` 个体冲突差异率达 `96.56% / 97.33%`，审计仅 `WARN` 无 `FAIL`。但原生 `3-epoch` 基线仅 `40.192`（如 `0053 DetA 87.185` 下 `AssA` 仅 `28.464` 对比我方 `54.537`），远低于上游 MOTIP 10-epoch 正常区与 `T2_TH040 (57.572)`，尚不能排除 `L_inst_nce` 主要加快早期收敛。
- **立项 S19（[任务书](a2a/S19_CONVERGED_WARM_MOTIP_TASK.md) / [协议](../manifests/protocols/s19_converged_warm_motip_20261205.yaml) / [LATEST](a2a/LATEST.md)）：** 按用户确认执行 **方案 A**：保持 `S17 epoch20.pth` 共享起点、无空间查询混入实现及 `object-max@0.20` 评测口径完全不变，将两臂训练翻倍至 **`6 epochs`（`33,306` 步/臂，`MultiStepLR(milestones=[4, 5], gamma=0.1)`）**（仅评测末轮 `epoch6.pth`，`epoch4.pth` 仅留存），补齐 `nce_skipped` 与评测分位数日志及环境依赖锁，在物理 GPU `1,2,3,4,6,7`（严格禁用 GPU0/GPU5，预算上限 **`42.0h / 252.0 GPUh`**）完成后停在 Stage E，正面验证 `M_BASE_CLEAN` 收敛后是否仍明显落后于 `M_OUR_CLEAN`（过门再转 `S20 Route A` 与多 seed）。
- **已先完成本地文档合流提交 `e0215e6`；S19 待本轮校验后一并提交推送。**

## 2026-12-05 · S19 Stage A 通过，六轮正式训练启动

- 从 `367c81e` 执行冻结协议。核对 S17 末轮权重 SHA-256、train32/dev8 划分与 MOTIP 源码。保存 67 项 Python 包版本、CUDA 构建、驱动、二进制扩展哈希及 21 份执行源码快照。首次基线短测在优化前触发依赖快照检查，GPU 后检通过。将旧环境、源码及退出记录归档，改为在分布式初始化前核验规范化后的依赖身份，重试通过。
- 两臂各跑六卡 20 步，逐 rank loss 和梯度记录均有限，GPU 前后检查没有新增错误。处理臂共有 116,860 个有效 InfoNCE 锚点、5,505 个跳过锚点，每 rank 的记忆、共享投影与 ID 解码器梯度均有限且非零。CPU 合成样例核对新增计数不改变损失，并验证检测和 ID 后验分位数的分母及聚合。
- 采用短测全段速度并预留评测与导出资源，锁定 37.026 小时、217.810 GPUh，低于 42 小时、252 GPUh。正式基线 `s19_b_base_v1` 已启动。两臂各 6 轮、33,306 步，原样使用 LR 里程碑 `[4, 5]`。记录存于数据盘 `runs/s19_converged_warm_motip_20261205/`。
- **精确下一步。** 后台依次训练两臂，保留 `epoch4.pth` 用于恢复，正式闭环只读 `epoch6.pth`，在物理 GPU1 评测两臂一次，再完成 CPU 评分和 Stage E 交接。暂无 S19 闭环结果，未启动后续实验，未提交或推送。[当前任务](a2a/LATEST.md)

## 2026-12-07 · S19 Stage E 完成与复核

- 北京时间 00:17 完成。共享 S17 检测初始化，seed 13，两臂各完成六轮、33,306 次更新、199,836 个片段曝光。`epoch4.pth` 留作恢复，`epoch6.pth` 各跑一次 dev8（8/8 段、7,565 帧）。训练用物理 GPU 1、2、3、4、6、7，评测用 GPU1，已归档的 14 份前后检查无新增 GPU 错误。总墙钟 35.114 小时、209.002 GPUh，低于 42 小时和 252 GPUh 上限。源数据在 `/media/imc/data/mot-data/runs/s19_converged_warm_motip_20261205/`。[运行谱系](../reports/feasibility/s19_converged_warm_motip_20261205/run_manifest.json)
- **`STOP_AT_FROZEN_NUMERIC_GATE`。** HOTA 48.421 → 49.457（+1.036 < 1.5），AssA +1.310 < 2.0。IDF1 +1.124，逐视频 HOTA 胜出 6/8，拥挤三段 IDSW 2,969 → 2,077（−30.04%）。`0020` 的 HOTA、AssA 下降，`0044` 的 AssA 下降。相对 S18 两臂差距收窄，但训练轮数与 LR 日程同时变化，单次末轮结果只能描述该配方在这批视频上的表现。[权威报告](../reports/feasibility/s19_converged_warm_motip_20261205/README.md)
- 只读复核了全精度总体及逐视频 162 个指标值、21 份锁定源码、399,672 条训练 rank 日志、末轮 checkpoint 与评测关联，以及 16 份分数轨迹的 968 个分位数。完整性审计为同家族暂定 `WARN`。本次复核未独立重跑。[检查记录](../reports/feasibility/s19_converged_warm_motip_20261205/checks.json) · [完整性审计](../reports/feasibility/s19_converged_warm_motip_20261205/EXPERIMENT_AUDIT.md)
- **下一步。** 研究端按冻结规则结束当前记忆变体，再审议单独立项的 S20 新假设。S19 已停在 Stage E，未启动 Route A 或多种子，未提交或推送。[当前交接](a2a/LATEST.md)

## 2026-12-07 · S19 复核收束与 S20（路线一：洁净 `YOLOX-X` 底座）+ 路线二储备立项

- **S19 复核结论（按冻结门停止当前 MOTIP 记忆变体）：** 拉取 `3f6a5e0` 并复算 `S19` 逐视频指标与 `diagnostics.json`：6 轮（`milestones=[4, 5]`）下原生 `M_BASE_CLEAN` 从 S18 的 `40.192` 跳至 `48.421`（`+8.229`，AssA `+10.998`），`M_OUR_CLEAN` 仅 `47.347 -> 49.457`（`+2.110`），净差距缩至 `+1.036 < 1.5` HOTA / `+1.310 < 2.0` AssA，七段中位数仅 `+0.234`（主要依赖 `0053 +7.863`，而 `0037` 反跌 `-1.390`、`0020` `-0.381`），正式终止该记忆变体并登记 `REJECTED`，暂停基于该包的 `Route A` 跟进。
- **立项 S20 路线一（[任务书](a2a/S20_CLEAN_YOLOX_FOUNDATION_TASK.md) / [协议](../manifests/protocols/s20_clean_yolox_foundation_20261207.yaml) / [LATEST](a2a/LATEST.md)）：** 确认 `MOTIP2` 代码未开源而 `OC_SORT@bb2f686` 源码已就位，立项先用官方 COCO-only `yolox_x.pth` 严格仅在 `motion_train32`（34,231 帧，零 `dev8` 重叠）微调 **`YOLOX_TRAIN32_CLEAN`**（6 卡 `1,2,3,4,6,7`，禁用 GPU0/5，预算目标 `<= 10.0h / 60.0 GPUh`、硬上限 `14.0h / 84.0 GPUh`）并导出 `dev8` 检测缓存 + 运行零训练原版 `OC-SORT@0.60` 基准与 CLEAR 错因剖解（底座门槛 `DetA >= 75.0`、拥挤三段 `>= 66.0`、`6/8` 胜过 S17）。
- **同步储备路线二：** 在 [创新主张台账](research_governance/innovation_registry.md) 记录 S20 底座站稳后的 `S21` 候选创新：**2A（失配断片后的时空交互跨缺口重锚定）** 与 **2B（局部遮挡可见性代理与中心漂移解耦，必要时接入 `PersonPath22`）**。
- **未执行 / 下一步：** 本轮仅做研究调研、结果核对与 S20 文档起草，未运行新 GPU 作业；等待用户确认提交推送后交由服务器今夜启动 S20。

## 2026-12-07 · S20 Stage A 通过，正式训练已启动

- 拉取 `f2b23cb`，另建干净的 `OC_SORT@bb2f686` checkout。按 Megvii 官方发布核对 80 类 COCO-only 权重，SHA-256 为 `6ad4cc404c047ba882042debe946928207dc3c10692c1c7817780ca921625161`。按冻结清单生成 train32 COCO-person 标注，覆盖 32 段、34,231 帧，dev8 图像为 0。
- 初次 CPU 核查受继承的用户包路径中残缺的 `av` 模块阻塞，通过隔离该路径恢复。首次 GPU 短测各 rank 完成一个有限更新后，新增日志将原生标量当作张量处理而退出。保留失败记录与源文件，改正日志后 10 步重试及 100 步测速通过。三次 GPU 作业的前后检查均通过，未记录新增 GPU 错误。
- 100 步测速用时 36.655 秒，峰值 PyTorch 分配 16,166 MiB。从冻结候选中取满足目标预算的最大值 12 轮，锁定全局 batch 12、步数 34,236、FP32（允许 TF32）、初始计划基本学习率 0.0001875、按比例取整的 2 轮 warmup 和 2 轮 no-aug 配置。预算估算含评测与导出预留，为 4.371 小时、22.055 GPUh。实际进度和锁文件在数据盘 `runs/s20_clean_yolox_foundation_20261207/`。
- Stage B 已于 01:08 通过物理 GPU 1、2、3、4、6、7 预检后开始。下一步按计划校验末轮权重，在 GPU1 完成两个 dev8 检测缓存，CPU 运行基准评测和 CLEAR 错因导出后停在 Stage E。当前没有 dev8 数值。无 S21 作业或 Git 提交、推送。[当前交接](a2a/LATEST.md)

## 2026-12-07 · S20 Stage C 空闲检查退出及恢复

- Stage B 于北京时间 04:09 完成 12 轮、34,236 步，410,832 次片段曝光，末轮 EMA 权重的 CPU 重载差为 0。训练后 GPU 检查通过。
- 04:21，COCO 推理进程写完 8 段、7,565 帧并以退出码 0 结束。GPU1 的一次退出后采样报告 21% 利用率和 18 MiB 显存，空闲门中止管线。首次 `FAILED` 结果保存在数据盘 `stage_c_recovery/pipeline_result_after_initial_stop.json`，相同 boot 内从对应预检时点起未发现 GPU 内核错误。
- 10:54 核验八份缓存哈希、107,754 条框记录、固定 UUID 映射和 GPU 空闲，复用原 COCO 缓存。恢复控制器对退出后占用采样在 30 秒内重查同一门槛，保留采样和原始失败记录。洁净权重评测已在物理 GPU1 启动，下一步自动完成 CPU TrackEval、CLEAR 错因及 Stage E 交接。累计墙钟包含停机时间，继续受 14 小时硬上限约束。[当前交接](a2a/LATEST.md)

## 2026-12-07 · S20 Stage E 完成

- 北京时间 11:08:58 完成 Stage E。两组各有一次完整的 dev8 缓存推理及原版 OC-SORT 闭环。洁净组 GPU1 后检通过。实际墙钟 10.178 小时，含 6.551 小时中断，超过目标 10 小时但低于 14 小时硬上限，GPU 记账 18.666 GPUh。[运行谱系](../reports/baselines/s20_clean_yolox_foundation_20261207/run_manifest.json)
- 冻结裁决为 `FOUNDATION_GATE_NOT_MET`。DetA@0.60 总体 72.509、拥挤三段 64.448，分别低于 75.0 和 66.0，0.30 绝对值亦未达门。0.30 阈值下的 S17 逐段对比达 7/8。零训练 OC-SORT 的 HOTA 从 36.063 升至 39.009，拥挤三段的 AssA 从 20.479 降至 17.660。已核对 594 个总体、分层和逐视频导出数值及 TrackEval 原始跟踪明细中的 162 个字段。[权威报告](../reports/baselines/s20_clean_yolox_foundation_20261207/README.md)
- **下一步。** 研究端复核洁净检测配方与替代底座证据。S21、完整验证集及 Git 提交推送均未启动。[当前交接](a2a/LATEST.md)


## 2026-12-07 · S20 复核归档与 S21（路线一收官：洁净 `YOLOX-X` 底座强化）立项

- **S20 复核结论（`FOUNDATION_GATE_NOT_MET`，但明确暴露两项可修空间与强关联需求）：** 拉取 `fa565e8` 并复核 `S20` 全量精度表、学习曲线与错因诊断：① 检测侧，`YOLOX_TRAIN32_CLEAN` 仅用 `12` 轮 COCO `fp32` 微调（训练本身 `3.01h`、`18.666 GPUh`），在 `0.30` 达 `DetA=72.953`（拥挤三段 `65.859`，距 `66.0` 门仅差 `-0.141`；非拥挤五段 `84.212 @ 0.60`），相对 `S17 R50-DETR (67.219)` 净增 `+5.734` 并 **`7/8` 胜出**，且 `epoch 10` 开启 `no_aug+L1` 时余弦 LR 已跌至 `9.375e-6`、末步 loss `1.038` 仍在下降；② 跟踪侧，纯运动 `OC-SORT@0.60` 从 `36.063 → 39.009` HOTA（`AssA 22.848` 几乎无增量，拥挤 `AssA` 反跌 `-2.819`），`1,070` 次 IDSW 中 `953` 次（`89.07%`）发生于断链之后、`755` 次（`70.56%`）伴随 `IoU>=0.30` 邻框竞争，进一步印证路线二（`2A/2B`）切中主瓶颈。
- **立项 S21（[任务书](a2a/S21_CLEAN_YOLOX_FOUNDATION_V2_TASK.md) / [协议](../manifests/protocols/s21_clean_yolox_foundation_v2_20261207.yaml) / [LATEST](a2a/LATEST.md)）：** 按用户确认选 **选项 A**，定位为路线一 `YOLOX-X` 最后一轮有界收官（物理 GPU `1,2,3,4,6,7`，严禁 GPU0/5，目标 `<= 10.0h / 60.0 GPUh`、硬上限 `14.0h / 84.0 GPUh`）：Stage A 在 15 分钟内尝试下载并核验零 DanceTrack 重叠的 `bytetrack_x_mot17.pth.tar`（`CrowdHuman+MOT17`），按 `bf16 -> fp16 -> fp32` 阶梯与 `min_lr_ratio=0.10` 锁定 **Arm 2（`16ep, no_aug=4`）** 与/或 **Arm 1（`24ep COCO, no_aug=5`）**；Stage C 补测 `0.30/0.45/0.60` 检测指标及原生 `OC_SORT` `060_NOBYTE` / `060_USEBYTE` / `045_NOBYTE`，过门且余算充足时同步导出 `train32` 缓存以衔接 `S22 路线二`。
- **未执行 / 下一步：** 本轮仅做研究复核与 S21 文档冻结，未运行新 GPU 作业；待用户确认后提交并推送至 `origin/main` 交由服务器运行。

## 2026-12-07 · S21 Stage A 通过，双臂正式训练已启动

- 拉取 `9c807af` 并复核 `OC_SORT@bb2f686`。S20 的 COCO 权重、仅含 32 段和 34,231 张图的训练标注通过哈希与路径验证，训练和 dev8 序列不相交。官方 `bytetrack_x_mot17.pth.tar` 在 15 分钟窗口内完成下载和单类模型严格加载，无跳过层，SHA-256 为 `e3945f3523fde1e107708aacd64dab0670c34e371d136e54587cac7a50d3cfba`。训练数据范围来自上游文档，checkpoint 未自带样本清单。
- 固定 UUID 六卡以 BF16、全局 batch 24（每卡 4）通过 10 步短测和 100 步测速，所有 rank 的损失和梯度有限，前后检查均通过。100 步耗时 40.593 秒，峰值分配 16,640 MiB。锁定 base LR 0.000375、最小 LR 0.0000375 与末轮 EMA 规则。
- 先跑 MOT17 微调 16 轮（22,832 步），后跑 COCO 延长日程 24 轮（34,248 步）。估算基本流程 7.504 小时、40.033 GPUh，包含两组 dev8 推理和 CPU 导出预留。固定训练卡为物理 GPU 1、2、3、4、6、7，Stage B 于 11:50 通过预检后启动。执行锁、探针和日志位于数据盘 `runs/s21_clean_yolox_foundation_v2_20261207/`。
- **下一步。** 两臂完成后在物理 GPU1 各生成一次 dev8 缓存，在 CPU 核对三个检测阈值与三种 OC-SORT 策略。只有 0.30 或 0.60 在同一阈值上过两项绝对门，且达到与 S17 的逐段门并有余算时，才追加最佳臂 train32 缓存。按 Stage E 停止，等待研究端。当前尚无 S21 dev8 数值。[当前交接](a2a/LATEST.md)

## 2026-12-07 · S21 Stage B 完成

- MOT17 初始化组于 14:00 完成 16 轮、22,832 步，COCO 初始化组于 17:16 完成 24 轮、34,248 步。独立只读对账了两臂全部 342,480 条有限训练 rank 记录、两份末轮 EMA 权重及 13 份锁定源码。CPU 重载差均为 0。两臂训练后检均通过，未记录新增 GPU 内核错误。
- MOT17 组已在物理 GPU1 完整缓存 dev8 8 段，COCO 组推理仍在运行。下一步完成 CPU TrackEval 和 CLEAR，依据冻结底座门与预算判断有条件的 train32 缓存，然后导出 Stage E 报告。运行证据位于数据盘 `runs/s21_clean_yolox_foundation_v2_20261207/`。[当前交接](a2a/LATEST.md)

## 2026-12-07 · S21 dev8 评测完成，追加预设 train32 缓存

- 两组 dev8 GPU1 推理及后检均通过，各覆盖 8/8 段、7,565 帧。六个原版 OC-SORT 闭环已评分。只读核对了两张精确指标表的 1,188 个数值、66 行检测计数和原始 TrackEval 跟踪明细的 486 个字段。
- 冻结底座门 `FOUNDATION_GATE_MET`。0.30 下，MOT17 组总体/拥挤三段 DetA 为 76.493/69.974，COCO 延长组为 75.261/68.167，均胜出 S17 7/8 段。MOT17 组在 0.60 也过门。闭环中，0.60 开启 Byte 使两组 HOTA 分别增加 1.458 和 1.131 点，同时全局 IDSW 分别增加 159 和 247。结果限于复用 dev8 的固定对照。[指标](../reports/baselines/s21_clean_yolox_foundation_v2_20261207/aggregate_metrics.csv)
- **下一步。** 已按冻结规则选中 MOT17 组并通过 GPU1 预检，写出 train32 满 32 段、34,231 帧的条件性检测缓存后完成报告。S22 暂无运行。[交接](a2a/LATEST.md)

## 2026-12-07 · S21 Stage E 完成

- 北京时间 18:40:12 完成并停止，累计 6.962 小时、34.032 GPUh。按底座门选中的 MOT17 组已完成条件性 train32 缓存，32 段、34,231 帧、269,354 条检测记录，逐段哈希与覆盖对账通过。全部七次作业的固定物理卡映射和 GPU 前后检查均通过，无新增 GPU 内核错误。[运行谱系](../reports/baselines/s21_clean_yolox_foundation_v2_20261207/run_manifest.json)
- 同家族暂定审计在预设 dev8 比较范围内通过。两组均在 0.30 达到冻结门，MOT17 组在 0.60 也过门。COCO 延长组的 Byte@0.60 总体 HOTA 为六种组合最高（43.556）。结果属于单 seed、复用 dev8 的配方和策略对照。[权威报告](../reports/baselines/s21_clean_yolox_foundation_v2_20261207/README.md) · [审计](../reports/baselines/s21_clean_yolox_foundation_v2_20261207/EXPERIMENT_AUDIT.md)
- **下一步。** 研究端使用选定 MOT17 检测流与三种同缓存原版对照，另行冻结 S22 协议。S21 已停，S22 未启动，无提交或推送。[当前交接](a2a/LATEST.md)


## 2026-12-07 · S21 复核过门（`FOUNDATION_GATE_MET`）与 S22（方案 X 第 1 轮：`ViT-VDA`）立项

- **S21 复核结论（`FOUNDATION_GATE_MET`，审计 `PASS`）：** 拉取 `1237037` 并复核 `S21` 完整导出：`bf16 (batch=24)` 在 6 卡（物理 GPU `1,2,3,4,6,7`，0 报错，总墙钟 `6.962h / 34.032 GPUh`）使双臂双双过门——主选 **`YOLOX_MOT17CH_TRAIN32_CLEAN`** 达 `DetA@0.30 = 76.493`（拥挤三段 `69.974`、`7/8` 胜 S17 `67.219`、`0020` 涨 `+15.71`、`0044` 涨 `+12.30`），且 `0.60` 也过门（`75.711 / 68.665`）；纯 COCO **`YOLOX_COCO_EXT24_CLEAN`** 在 `0.30` 亦达 `75.261 / 68.167`。已校验并归档 `MOT17CH` 组 `train32` 完整洁净缓存（`32` 段、`34,231` 帧、`269,354` 框、0 空帧）。同检测流零训练 `OCSORT_060_USEBYTE` 得 `43.168 HOTA / 25.915 AssA / 1,127 IDSW`（`newborn_after_gap` 降 `32.3%` 至 `109`，但 `805/1,127 = 71.4%` 伴随 `IoU>=0.30` 高交叠、`883/1,127 = 78.3%` 在缺口后）。
- **汇总方案调研并立项 S22 方案 X（[任务书](a2a/S22_SCHEME_X_VIT_VDA_TASK.md) / [协议](../manifests/protocols/s22_scheme_x_vit_vda_20261207.yaml) / [调研](research/s22_arch_e2e_vit_dit_survey_20261207.md) / [LATEST](a2a/LATEST.md)）：** 在 `12-01` 调研并入方案 X/Y/Z 决策矩阵及 6 卡同步/异步调度规则，并按用户确认选 **方案 X**：在 `S21 MOT17CH` 洁净缓存上 6 卡异步抽取 `dinov2_vits14` `7×7` 空间 token（hub 受阻则回退 S21 冻结 FPN），随后 4 卡异步并发训练并公平评测 `B1a_VIT_STATIC_BYTE`、`B1_WHOLEBOX_VIT`（`±5%` 等参数强对照）、`B2_VDA_MASK_ONLY` 与 `X_OUR_FULL`（`VDA` 邻居交叉注意力可见掩码 + 中心偏移修正 + 软锚点时序关联），目标 `<= 10.0h / 50.0 GPUh`（硬上限 `14.0h / 75.0 GPUh`），硬门要求 `X_OUR_FULL` 相对最强 `B1` 净胜 `>= +1.5 HOTA / +2.0 AssA` 且 `>= 6/8` 胜出，同步保留 `CAMEL+2B/2A` 与方案 Y/Z 候补退路。
- **未执行 / 下一步：** 本轮仅做研究调研、S21 复核与 S22 文档冻结，未启动新 GPU 作业；等待用户确认后提交推送并交由服务器实施运行 S22。

## 2026-12-07 · S22 Stage A 已启动

- 拉取 `d4ec525`。源审计核验了 S21 最终状态、选定末轮权重、40 段缓存及帧数，覆盖 train32 的 34,231 帧与 269,354 个框，dev8 的 7,565 帧与 82,239 个框，两套序列无交集。
- 下载官方 DINOv2 资产作来源核验，公开资料无法核验零 DanceTrack 暴露，不加载该权重。按冻结协议使用 S21 冻结多尺度 PAFPN 的 RoIAlign 7×7 特征，每尺度通过固定通道平均得到 128 维。训练和 dev8 使用同一特征配方，抽取过程只读检测缓存和 RGB 图像。
- 物理 GPU 1、2、3、4、6、7 的独立 UUID 工作者已启动。下一步完成 40 段覆盖验收、100 步训练短测、参数量及 200 帧前缀一致性，然后按预算锁自动开始 B1/B2/X 训练和 B1a 的 train32 内部标定。所有证据位于数据盘 `runs/s22_scheme_x_vit_vda_20261207/`。[交接](a2a/LATEST.md)

## 2026-12-07 · S22 Stage A 通过，正式训练启动

- 六张固定物理 GPU 上完成全部 40 段、41,796 帧、351,593 个框的 7×7×384 冻结 PAFPN 特征，逐段缓存、ROI 偏移、输入及产物 SHA-256 经核验。源骨干使用 S21 的末轮权重，使用回退后组 ID 仍按冻结协议保留。前置摘要在数据盘 `token_coverage.json`。
- B1、B2、X 的可训练参数为 372,995、373,124、377,318，B1 与 X 相差 1.146%，在 ±5% 内。三组各 100 步含真实 train32 特征的损失和梯度通过有限性检查。四组在 `dancetrack0001` 的完整 703 帧与物理删除后 503 帧之间，前 200 帧轨迹字节相等。Stage C 将对 dev8 每段再核验。
- 运行锁记录 B1/B2/X 各 6 轮、33,366 步、每轮 16,681 个采样帧、固定末轮权重。保留相同历史偏移、采样顺序、batch 和共享关联后处理。B1a 只在 train32 的预先划定尾段定静态权重；正式训练不采这些留出尾段。Stage A 测速保守估算基本流程约 1.72 小时、4.44 GPUh。
- **下一步。** 三组在物理 GPU1、2、3 训练，B1a 在 GPU4 标定。通过有限性和末轮 CPU 零差重载后，自动并行执行四组 dev8 闭环，随后导出 Stage E 报告。Stage D 的可见性分数只与几何遮挡代理对账。暂无科研指标，未启动 S23，也未提交或推送。[当前交接](a2a/LATEST.md)

## 2026-12-07 · S22 Stage E 完成

- 北京时间 20:19:50 停止，墙钟 1.216 小时、记账 3.607 GPUh。三个学习组各完成 6 轮、33,366 步，三份末轮权重 CPU 重载差均为 0。四组闭环均覆盖 dev8 8/8 段和 7,565 帧，32 项前缀轨迹字节哈希对应正式输出。全部 21 次 GPU 作业前后检查通过，无新增 GPU 内核错误。[运行谱系](../reports/feasibility/s22_scheme_x_vit_vda_20261207/run_manifest.json)
- **`PROMOTION_GATE_NOT_MET`。** X 相对最强 B1a 的 HOTA/AssA 为 −3.491/−4.439 点，逐视频 HOTA 胜出 3/8。相对等容量 B1 为 +0.762/+0.744 点。B2 相对 B1 为 +3.080/+3.328 点，仍低于最强 B1a 的总体 HOTA。已核对 495 个导出指标值、405 个原始 TrackEval 明细字段和所有 CLEAR 总数。比较限于 PAFPN 回退、seed 13 和已使用 dev8。[权威报告](../reports/feasibility/s22_scheme_x_vit_vda_20261207/README.md)
- **下一步。** 研究端优先使用已归档指标和案例确认失败范围，再决定是否冻结一次有证据的修订。S23 未启动，未作 Git 提交或推送。[当前交接](a2a/LATEST.md)


## 2026-12-07 · S22 复核（定位四处代码错配）与 S22b（方案 X 第 2 轮收官修复）立项

- **S22 复核结论（`PROMOTION_GATE_NOT_MET`，审计 `WARN`，但验证 `B2` 掩码机制有效且定位全部硬伤）：** 拉取 `cfa2457` 并复核 `S22` 全量产物与 `scripts/s22_*.py` 源码：① 服务器因 `DINOv2` 缺乏 LVD-142M 图像级排除清单主动启用了 `S21` 冻结单类 `PAFPN` 回退特征；② 学习组 `B1/B2/X` 因 `PAST=(-12,-6,-3,-1)` 紧贴 `t-1` 真值框过拟合（`assoc` 降至 `0.0012~0.0025`）且推理时错用未校准多类 `row_null` logits 截断高 IoU 匹配，导致简单序列 `0053` 从 `B1a` 的 `68.424 HOTA / 22 IDSW` 暴跌至 `25.0~27.7 HOTA / 661~1,034 IDSW`；③ `X_OUR_FULL` 无条件把零条合成遮挡学出的 `shift` 注入未遮挡目标的 Kalman 状态，使简单序列 `0024` 从 `76.498` 跌至 `66.440`；④ 总体 `B1a (44.453) > B2 (43.281) > B0 (43.168) > X (40.962) > B1 (40.201)`，但即便在受损打分下 **`B2` 仍相对等参数 `B1` 净胜 `+3.080 HOTA / +3.328 AssA`、`7/8` 胜出且少 `1,237` 次 IDSW**。
- **立项 S22b（[任务书](a2a/S22B_SCHEME_X_VIT_VDA_V2_TASK.md) / [协议](../manifests/protocols/s22b_scheme_x_vit_vda_v2_20261207.yaml) / [LATEST](a2a/LATEST.md)）：** 按用户确认开展方案 X 收官第 2 轮修复（物理 GPU `1,2,3,4,6,7`，严禁 GPU0/5，预算 `<= 8.0h / 45.0 GPUh`、硬上限 `12.0h / 70.0 GPUh`）：① 改用 2012 年 ILSVRC `ImageNet-1K` `vit_b_16`（早于 DanceTrack 十年，零暴露可自证）6 卡并发抽取 `224×224` 裁切 `7×7` token；② 训练改为变步长 `1..12` + `±4%` 框抖动 + 邻居 `cut-paste` 遮挡 + `L_shift_null`，打分改为 `train32` 留出尾部标定的几何+余弦+有界残差，且推理仅对严重遮挡触发有界 `shift`；③ 过门进 `S23`，否则永久止损方案 X 并转方案 Y / 候补 1。
- **未执行 / 下一步：** 本轮仅做结果源码深度复核与 S22b 文档冻结，未运行新 GPU 作业；等待用户确认后提交推送交由服务器执行 S22b。

## 2026-12-07 · S22b Stage A 特征提取完成

- 拉取 `9d65284`。核验 S21 已归档 MOT17CH 检测缓存和 split 哈希，train32 为 32 段、34,231 帧、269,354 框，dev8 为 8 段、7,565 帧、82,239 框，序列交集为空。CPU 严格载入官方 `ViT_B_16_Weights.IMAGENET1K_V1`，权重 SHA-256 为 `c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9`。2012 指 ImageNet 训练语料，官方权重对象的 Last-Modified 记录为 2021-12-31。未获得逐图像重复清单。
- 第一次提取调度在 GPU 子进程启动前因为哈希函数接收了字符串而失败，保留 `extraction_result.json` 和原始控制器。修复调用类型后，v2 在固定 UUID 的物理 GPU 1、2、3、4、6、7 完成提取，保留 `extraction_plan_v2.json` 和 `extraction_result_v2.json`。每张检测框裁成 224×224，ViT 的 14×14 patch 以 2×2 均值池化，存 7×7×768 的 float16。提取没有读取 GT，GPU 0 和 5 未用于任务。
- **下一步。** 控制器以不可变初始尝试记录完成逐帧缓存对账、100 步短测、参数接近度、前 200 帧因果检查及预算门。门禁通过后自动完成三学习组训练、四组在 train32 尾部的独立标定、四组 dev8 闭环和 Stage E 导出。数据盘目录为 `runs/s22b_scheme_x_vit_vda_v2_20261207/`。当前暂无正式结果。[交接](a2a/LATEST.md)

## 2026-12-07 · S22b 首次验收控制器退出

- 首次验收控制器在启动短测前因 TrackEval 的未跟踪 Python 字节码触发清洁度检查，退出记录保存在数据盘 `failed_attempts/pipeline_v1/`。跟踪源文件、提交与树均无变化。第二次兼容修复区分字节码与源码，评分进程使用单独的字节码搜索路径。后续控制器沿用通过对账的 40 段特征与原始预算计时起点。至此两次兼容修复额度均已使用。[交接](a2a/LATEST.md)

## 2026-12-07 · S22b Stage A 通过并进入 Stage B

- 三学习组各 100 步有限，四组在 `dancetrack0001` 通过物理移除后缀的 200 帧轨迹字节核对。B1、B2、X 的可训练参数量分别为 422,913、423,042、427,236，B1 和 X 差 1.01%。三组共享张量初始化精确一致。预算估算 1.810 小时和 4.599 GPUh，数据盘 `runtime_lock.json` 保留配置、源码和命令。
- **下一步。** 正式训练三组各 6 轮、33,366 步，第四卡执行静态组标定。三个学习组用末轮 CPU 重载零差权重在 train32 留出的四段尾部逐臂标定，随后自动完成 dev8 和 Stage E 导出。当前无科研指标。[交接](a2a/LATEST.md)

## 2026-12-07 · S22b COMPLETED

- 北京时间 22:18:59 完成 Stage E，墙钟 1.230 小时、2.931 GPUh。三组各完成 6 轮、33,366 步及末轮 CPU 零差重载，四组各完成 8 段、7,565 帧。核对了 495 个完整精度导出值、405 个 TrackEval 原始明细字段、64 条逐段差值、84 档标定记录、32 组因果前缀和 24 对白名单 GPU 作业检查。物理 GPU0/5 全程禁用。[检查](../reports/feasibility/s22b_scheme_x_vit_vda_v2_20261207/checks.json)
- **B2 通过冻结晋级门，X 未通过。** B2 相对最强 B1 的 HOTA / AssA / IDF1 提升 3.168 / 3.885 / 4.513 点，7/8 段 HOTA 胜出，高交叠 IDSW 少 76。相对 B0，HOTA 提升 4.572 点而总 IDSW 多 189 次。X 对 B1 提升 1.121 HOTA、1.485 AssA，逐段胜 5/8，高交叠 IDSW 多 23 次。比较限于单种子、复用 dev8 与固定 S21 检测。[权威报告](../reports/feasibility/s22b_scheme_x_vit_vda_v2_20261207/README.md)
- **下一步。** 研究端单独冻结以 B2 为候选的 S23 确认协议，带匹配的 B1/B1a/B0 对照、历史强基线的兼容比较和身份切换代价门槛。S23 未启动。[结论范围](../reports/feasibility/s22b_scheme_x_vit_vda_v2_20261207/CLAIMS_FROM_RESULTS.md)

## 2026-12-07 · 立项 S23（B2 多种子确认、组件消融、时窗扩展与完整 val25 盲测）

- **S22b 复核与 S23 方案确定：** 完整核验 `S22b` 指标与 `scripts/s22b_*.py` 源码后，确认 `X_OUR_FULL` 偏移头触发率过高（`58.7%`）予以永久放弃，正式晋级全部 6 项门槛达标的 `B2_VDA_MASK_ONLY`（`47.741 HOTA / 31.087 AssA`，相对 `B1` `+3.168 / +3.885`、`7/8` 胜出）。
- **冻结 S23 协议（[任务书](a2a/S23_B2_CONFIRM_AND_SCALE_TASK.md) / [协议](../manifests/protocols/s23_b2_confirm_and_scale_20261208.yaml) / [LATEST](a2a/LATEST.md)）：** 在 ~10 小时过夜多卡预算内（物理 GPU `1,2,3,4,6,7`，永久禁用 GPU0/5，目标 `<= 8.5h / 50.0 GPUh`、硬上限 `11.0h / 65.0 GPUh`）：
  1. Stage A 抽取完整 `DanceTrack val`（25 段 / 25,508 帧）的冻结 `S21 YOLOX_MOT17CH_TRAIN32_CLEAN` 检测与 2012 `ImageNet-1K ViT-B/16` token 缓存，核验复用 `S22b` `seed 13` 资产及 `1..200` 前缀一致性；
  2. Stage B 6 卡并发训练 `B1/B2` `seeds 37, 73`、组件消融 `B2_MASK_POOL_UNIFORM_MEM` 与 `B2_QMEM_ONLY_WHOLEBOX`（`seed 13`），及扩展尺度组 `B1_LONG / B2_LONG`（`12ep, WIDTH=256, HIST=12, MAX_GAP=24, MAX_AGE=60`），严格仅在 `train32` 后缀标定；
  3. Stage C 汇总 `dev8` 三种子、`2×2` 组件分解及 `LONG` 门槛裁决；
  4. Stage D 零调参盲测完整 `DanceTrack val25`（`B0, B1a, B1[13,37,73], B2[13,37,73]` + 条件晋级的 `LONG`），停在 Stage E（严禁触碰 `test35` 或自动 commit/push）。
- **未执行 / 下一步：** 当前仅完成 S23 设计文档冻结，未运行 GPU；等待用户确认后 `commit` 并 `push` 交由服务器过夜执行。

## 2026-12-08 · S23 Stage A 输入核验

- 拉取 `1620117`。S21 洁净检测末轮、40 段缓存和 S22b 特征、seed 13 的 B1/B2 末轮权重与标定均已对 SHA-256。S22b 原报告 495 个完整精度字段与 467 项证据索引再次核验通过及复用 seed 13，未重跑。train32 / dev8 / val25 核实为 34,231 / 7,565 / 25,508 帧，三套划分之间序列无重叠。
- 执行前对账发现 val25 已有 G1 和 S16 全量历史评测，本轮仅能主张 S23 固定配方留出评测且零调参。协议指名的工程前缀视频 `dancetrack0001` 实际在 train32，将保留该视频，同时核验实际 dev8 首段。源摘要引用 seed 13 全精度档案，固定 LONG 门槛仍为 48.741。上述处理不改变科学条件、预算或门槛，记录于数据盘 `runs/s23_b2_confirm_and_scale_20261208/source_audit.json`。
- **下一步。** 仅在 UUID 白名单物理 GPU 1、2、3、4、6、7 上抽取 val25 检测和 ViT 特征，再通过参数配平、有限性、因果和预算门。尚无 S23 研究指标。[交接](a2a/LATEST.md)

## 2026-12-08 · S23 val25 检测完成，控制器启动

- 首次检测 worker 在读图和模型推理前遇到 torchvision 可选 PyAV 缺少 `logging`。保留 `failed_attempts/val_assets_v1/` 及六个首轮守卫，禁用 JPEG worker 不用的视频后端。CPU 严格重载 S21 末轮权重并核对 800×1440 测试尺寸后，使用同一资源计时启动 v2，已消耗一次兼容修复额度。
- v2 在物理 GPU 1、2、3、4、6、7 上完成 25 段检测缓存，ViT 特征提取继续。CPU 检查核对了 S22b 与 S23 B1/B2 初始张量、编码输出和采样集合，及 OC-SORT 原生分支的合成前缀；正式 GPU 100 步短测和三段物理前缀门由控制器执行。
- **下一步。** 数据盘控制器通过特征、有限性、等参、前缀和预算门后自动推进 Wave B1/B2，随后 dev8、条件 LONG、固定 val25 及 Stage E 报告。尚无 S23 研究指标。[当前交接](a2a/LATEST.md)

## 2026-12-08 · S23 Stage A 通过，Stage B Wave 1 启动

- val25 检测和特征逐行对账覆盖 25 段、25,508 帧、232,643 个框，各阶段在线处理未读 GT。八学习组各 100 步有限。12 个条件在指定 train32 视频、实际 dev8 首段和 val25 首段均通过截断前缀字节检查。
- WIDTH=128 组可训练参数 422,913 到 423,042，WIDTH=256 组 1,466,881 到 1,467,138，两族的共享初始化分别核对，最大容量差均小于 5%。预算估算 5.084 小时、13.593 GPUh。完整命令及源码 SHA-256 见数据盘 `runtime_lock.json`。
- **下一步。** 第一波六组各运行 33,366 步，随后两组 LONG 各运行 49,476 步，与第一波 train32 尾段标定并行。控制器根据 dev8 的 LONG 门决定是否送入 val25，最终停在 Stage E。无 S23 研究指标。[当前交接](a2a/LATEST.md)

## 2026-12-08 · S23 Stage B Wave 1 完成，Wave 2 启动

- 北京时间约 01:11，四组 B1/B2 新种子训练和两组消融均完成 33,366 步、100,086 个样本暴露。各末轮权重通过严格 CPU 重载，差为 0，六组分开保存摘要、曲线及 SHA-256。当前未运行正式 dev8 或 val25 评分。
- **下一步。** 物理 GPU1、2 正运行 B1_LONG、B2_LONG，各 12 轮和 49,476 步。物理 GPU3、4、6、7 按运行锁并行标定第一波，其余步骤通过后自动进入 Stage C 与 Stage D，最终停在 Stage E。[交接](a2a/LATEST.md)

- 第一波六组的 train32 尾部标定已收齐，每组对四段留出尾部的 512 帧评过 21 个锁定候选，日志确认未访问 dev8 或 val25。两组 LONG 训练继续进行，下一步是末轮权重重载及 LONG 尾段标定。正式 TrackEval 尚未运行。

## 2026-12-08 · S23 COMPLETED

- 北京时间 03:21:49 完成 Stage E，3.310 墙钟小时、9.719 GPUh。八组新训练共 299,148 个有限步，8 组末轮 CPU 零差重载，train32 共 168 档标定。完成 12 组 dev8、8 组 val25，含四组 dev8 归档复用。核对 2,844 个全精度导出值及 2,844 个原始 TrackEval 明细字段，16 组正式新评测逐段首段前缀与归档一致。62 个白名单 GPU 作业成功，首次 PyAV 失败尝试保留，GPU0/5 全程排除。[检查](../reports/feasibility/s23_b2_confirm_and_scale_20261208/checks.json)
- dev8 三种子确认通过。与配对 B1 相比，B2 平均增加 2.532 HOTA、3.056 AssA，三种子 HOTA 都增加。仅空间掩码组相对 B1 增加 2.770 HOTA、3.339 AssA，消融限于 seed 13。B2_LONG 为 46.341，低于 48.741 条款，两个 LONG 臂都未进 val25。[报告](../reports/feasibility/s23_b2_confirm_and_scale_20261208/README.md)
- val25 对配对 B1 平均增加 2.301 HOTA、3.136 AssA、3.019 IDF1，18/25 段胜。对 B0 平均多 187 次高交叠切换，三对照完整主张门未过。val25 有历史基线暴露，S23 无 val25 调参。[错因](../reports/feasibility/s23_b2_confirm_and_scale_20261208/clear_breakdown.csv)
- **下一步。** 研究端复核旧档案中的 B0 身份切换代价，优先对账 `0063`、`0041`、`0026`，再做保留或止损决定。test35 和外部评测尚未启动。[结论范围](../reports/feasibility/s23_b2_confirm_and_scale_20261208/CLAIMS_FROM_RESULTS.md)

## 2026-12-08 · S23 离线归档复核与 CLEAR 高交叠切换成因定位（0 GPU）

- **完成工作：** 基于 `ca58e2e` 回传的 `S23` 完整报告产物与跟踪源码（`export_s23.py`、`run_s16_b1.py`、`s23_track.py`、`s22b_track.py`），逐项核对 `dev8` 与全量 `val25` 25 段指标、`calibration.csv` 及 `cases.jsonl`，归档研究端复核笔记 [S23 复核记录](s23_research_review_20261208.md) 并更新 [LATEST](a2a/LATEST.md)。
- **关键核验结论：**
  1. `B2` 对原生 `B0` 的 `val25` 高交叠 IDSW 差异（`1,641 vs 1,454`，`+187`）核心来自两者覆盖率差异：零训练参数的静态外观基线 `B1a` 已相对 `B0` 少 `4,235` 次 `FN` 并多出 `337` 次高交叠切换、`950` 次连续切换（`cont: 593 -> 1,543`）；`B2` 在降 `FN` `-4,608`、降缺口后切换 `-430` 的同时，在所有同覆盖基线（`B1a / B1`）内部取得最低总 IDSW 与最低高交叠 IDSW（较 `B1` `-144.0 / -98.7`，较 `B1a` `-198.3 / -150.0`）。
  2. `0041`（`B2=38.43` vs `B0=32.82`, `dFN=-644`）属覆盖提升带来的计数基准差；`0063`（`FP 2,694 -> 4,002`, `cont 99 -> 294`）反映 8/8 新标定组在 `train32` 512 帧尾部全数贴底选 `(high_min=0.35, low_min=0.30)` 导致的低分误检持续输出问题。
- **限制与下一步：** 本轮为纯本地归档分析，未运行 GPU，未修改 S23 报告包。等待用户决定直接冻结推进 **S24（`DanceTrack test35` + `SportsMOT` 等第二基准泛化 + 覆盖对齐/无边界贴底标定对照）**，或先在零重训前提下对已冻结 `S23` 权重做一轮推理标定核查。

## 2026-12-08 · 立项 S24（先零重训 val25 标定/覆盖收口，再 DanceTrack test35 提交与 SportsMOT 外推）

- **冻结 S24 协议与任务书（[任务书](a2a/S24_RECAL_TEST35_AND_SPORTSMOT_TASK.md) / [协议](../manifests/protocols/s24_recal_test35_and_sportsmot_20261208.yaml) / [LATEST](a2a/LATEST.md)）：** 按用户确认的“先 2 然后 1”顺序设计（物理 GPU `1,2,3,4,6,7`，永久禁用 GPU0/5，预算 `<= 9.0h / 50.0 GPUh`、硬上限 `12.0h / 70.0 GPUh`）：
  1. **Stage A：** 校验 S21/S22b/S23 不可变权重与缓存 SHA256，检查/合规获取 `DanceTrack test35` 与 `SportsMOT (train45/val45)`；任何下载受阻或剩盘不足 `< 50 GiB` 不影响 Stage B，并按规范记录 `BLOCKED_UNAVAILABLE_DATASET`；
  2. **Stage B（先 `2` · 零重训）：** 复用冻结 S22b/S23 `13/37/73` 权重，跑 `B0_KALMAN_MATCHED`、`RECAL_PENALIZED`（`train32` 加切换/误检惩罚打破 `0.35/0.30` 边界锁死）与 `STRICT_HIGH_EMIT`（低分匹配仅续命 Kalman、不输出低分检测框），自动选定推理策略；
  3. **Stage C（然后 `1a` · `DanceTrack test35`）：** 6 卡抽取特征并打包完整 `35` 段 CodaBench 提交 `.zip` 归档及首段 `1..200` 因果截断校验；
  4. **Stage D（然后 `1b` · `SportsMOT`）：** 优先使用零跟踪预训练 `yolox_x_coco.pth`（若 `val45 DetA < 65.0` 则洁净回退并标注 `CROSS_TRACKING_DETECTOR_TRANSFER`），评测 DanceTrack 权重零样本迁移 + `SportsMOT train45 → val45` 3 种子同配方复训，并输出篮球/排球/足球分项指标；
  5. **Stage E：** 完整导出至 `reports/feasibility/s24_recal_test35_and_sportsmot_20261208/` 并停机。
- **未执行 / 下一步：** 当前仅完成 S24 设计文档冻结，未运行新 GPU；等待用户确认后提交并推送，交由服务器执行 S24。

## 2026-12-08 · S24 Stage A 核验与 Stage B 启动

- 拉取 `8987bc4`。补齐 test35 的 `B0_KALMAN_MATCHED`，按九组打包。S21/COCO/ViT 权重、S22b/S23 的三对 B1/B2 末轮权重和 65 段 train32/dev8/val25 特征已对 SHA-256。只启用允许 UUID 的物理 GPU 1、2、3、4、6、7。
- 官方 DanceTrack 发布源的两个 test 压缩包完成长度、SHA-256 和 CRC 核对，35 段与官方 seqmap 一致，共 38,551 帧。SportsMOT 从作者发布源取得 train45/val45、官方比赛分类表和标注，共 28,574/26,970 帧。首次 SportsMOT 提取把 AppleDouble 元数据误计为图像，保留失败记录后验证原始压缩包并沿用真实数字帧。本次兼容修复占用一项，旧实验产物保持原样。
- **下一步。** Stage B 八组 train32 尾段惩罚标定已齐。北京时间 12:35，dev8 的 17 组新轨迹已全部评分并核对逐段 CLEAR 计数，源归档为 S24 数据盘目录下 `official/phase_b_dev/bundle.json`。val25 作业已启动。策略按锁定门选择后，将自动完成 test35 九份提交包、SportsMOT 本地评测与 Stage E 导出。当前暂无 S24 跨数据集研究裁决。[交接](a2a/LATEST.md)

## 2026-12-08 · S24 Stage B 完成，Stage C 启动

- dev8 与 val25 各完成 17 组新的闭环评测，首段截断和逐段 CLEAR 对账通过。冻结门唯一通过者为 `STRICT_HIGH_EMIT`。val25 的 B2 三种子均值为 58.374 HOTA，与配对 B1 的 HOTA/AssA 差为 +2.845/+3.967 点。高交叠 IDSW 为 1631.3，原策略为 1641.0，同策略纯运动对照为 1763，原生 OC-SORT 为 1454。数据盘 S24 目录下 `phase_b_gate.json` 保存完整精度和逐项判断。
- `STRICT_HIGH_EMIT` 的 B2 平均 FP 由 11689 降至 5327.3，FN 由 11651 增至 17913.7，总 IDSW 由 2518.7 增至 2536.7。val25 参与策略选择。跨基准与线上 test35 分数尚无结果。
- Stage C 已核对六张物理白名单卡及 UUID，开始 test35 检测。下一步完成特征抽取、九组闭环与 ZIP 校验，随后按冻结规则进入 SportsMOT。[交接](a2a/LATEST.md)

## 2026-12-08 · S24 Stage C 完成，Stage D 启动

- test35 使用冻结 S21 检测器和 ViT 特征，覆盖 35 段、38,551 帧、290,268 个缓存检测框。九组轨迹全部完成，315 个非空文件的命名与官方 seqmap 一致，并通过逐包 ZIP CRC、SHA256 和首段 200 帧物理截断校验。
- 提交包共 59,784,630 字节，位于 `/media/imc/data/mot-data/submissions/s24/`。数据盘 S24 目录下 `test35_package_manifest.json` 记录每组工件及哈希。线上分数未取得。
- Stage D 已开始 SportsMOT val45 静态 COCO 检测，随后按 DetA ≥ 65.0 的冻结规则锁定检测器并继续迁移与域内复训。[交接](a2a/LATEST.md)

## 2026-12-08 · S24 Stage D 检测器选择

- SportsMOT val45 共 26,970 帧的 COCO 静态检测 DetA 为 12.607910797784202。IoU 0.50 下为 282,072 TP、1,743,089 FP、13,501 FN。冻结门槛为 65.0，按规则锁定 S21。源结果与逐段指标在数据盘 S24 目录下 `sports_detector_gate.json`。
- 后续两条路径均记录 `CROSS_TRACKING_DETECTOR_TRANSFER`。val45 已参与预先规定的检测器门。下一步提取 S21 检测与特征，完成冻结权重迁移评测及 train45 同配方三种子复训。[交接](a2a/LATEST.md)

## 2026-12-08 · S24 SportsMOT 特征存储兼容检查

- SportsMOT val45 的冻结 S21 检测全部生成。按实际框数计算，完整 ViT `7×7×768` FP16 特征需约 72.44 GiB，超过冻结的 65 GiB 新增磁盘预算。原控制器继续完成 train45 检测并保留第一版资源门的记录。
- 已在 CPU 使用标准 NPY 读写和独立子进程验证匿名内存文件的兼容性。兼容重试以原资源门记录、源哈希、完整检测覆盖和 RAM 预算检查为前提，沿用原提取器、特征布局、条件、阈值和 GPU 白名单。预留 64 GiB 系统可用内存，数据盘预算仍由原守护器检查。
- `s24-storage-v2` 等待重试门。下一步复用两套冻结检测，按第二次兼容修复执行 Stage D 后续步骤，归档第一版报告与新证据。[兼容实现](../scripts/s24_storage_retry.py)

## 2026-12-08 · S24 PARTIAL

北京时间 13:56:20，首次磁盘版完成 B/C 后在 D 的磁盘预算门保留部分结果。第一版 Stage E 报告和终态归档到 S24 数据盘下 `failed_attempts/sports_storage_v1/`，原有 B/C、SportsMOT 检测与选择结果供兼容重试复用。

## 2026-12-08 · S24 Stage D 内存存储兼容重试已启动

- 磁盘版在 13:56:20 触发已记录的 Stage D 特征存储门。Stage B 和 C 产物复用，SportsMOT 检测器锁与两套检测收据逐段哈希一致。兼容重试从 13:56:34 开始，train45、val45 特征分别预计 121.320、72.443 GiB。系统可用约 992.213 GiB，已核对当波六卡 UUID。证据位于数据盘 S24 的 `sports_storage_v2_lock.json`。
- 下一步在原训练与评测矩阵下完成 SportsMOT，保持磁盘限额，保留第一次阻断与兼容重试的父子关系。[当前交接](a2a/LATEST.md)

## 2026-12-08 · S24 SportsMOT 迁移评测与域内训练完成

- 九组迁移在 SportsMOT val45 完成 405 条按组逐段轨迹和官方评分。B2 三种子均值为 42.318 HOTA、53.238 AssA、38.771 IDF1，对 B1 分别为 +0.877、+2.126、+0.756 点。配对 HOTA 三个种子均为正。按运动分层，篮球、排球、足球的 HOTA 均值差为 +1.327、+0.709、+0.070 点。对应高交叠切换减少 16.3，总 IDSW 增加 2.0。源归档为 S24 数据盘目录下 `official/sports_zero/bundle.json`，检测器来源标记为 `CROSS_TRACKING_DETECTOR_TRANSFER`。
- B1/B2 各 3 种子完成六轮 SportsMOT train45 训练。每组 27,420 个优化步、82,254 个样本暴露，六组合计 164,520 步。B1/B2 有梯度参数分别为 422,913 和 423,042。固定末轮权重已通过严格 CPU 加载对账，源目录为 `sports_training/`。
- 下一步完成每组五段 train45 尾段标定和六组 val45 闭环。结果复核通过后导出并停在 Stage E。[交接](a2a/LATEST.md)

## 2026-12-08 · S24 COMPLETED

- 北京时间 16:43:50 完成并停在 Stage E。总消耗 4.435 小时、17.544 GPUh，数据盘新增占用 20.91 GiB。初始解包的 AppleDouble 修复和后续同精度匿名内存修复均有归档。124 个完成作业均通过固定 UUID 守护。[清单](../reports/feasibility/s24_recal_test35_and_sportsmot_20261208/run_manifest.json)
- SportsMOT 域内复训 B2 达 64.289 HOTA，对 B1 三种子均值提升 0.742 HOTA、1.108 AssA、0.438 IDF1。三种子总体 HOTA 均为正，排球 HOTA 均为负，均值差 −1.145。迁移与域内结果限定为 S21 转移检测器下的本地结果。test35 九份包完成本地核验，线上分数待官方评测。[报告](../reports/feasibility/s24_recal_test35_and_sportsmot_20261208/README.md)
- 源评分字段、原始 TrackEval CSV、分运动覆盖、140 条配对统计、58 个前缀收据及工件哈希已核查。配对表划分标识作了导出校正，原表已留档。同家族语义审计为 `WARN`，主张审阅为 `partial`。未独立复现训练与评测。下一步由研究端审核范围并决定是否提交 test35。[完整性审计](../reports/feasibility/s24_recal_test35_and_sportsmot_20261208/EXPERIMENT_AUDIT.md) · [结论范围](../reports/feasibility/s24_recal_test35_and_sportsmot_20261208/CLAIMS_FROM_RESULTS.md)

## 2026-12-08 · 立项 S25（路线 A：`DEIM-VDA-MOTIP` 端到端实时 SOTA 冲击 + Stage A0 二次备份）

- **开源核查与路线定型：** 核查 `FDTA`（基于 4×H200 11 轮慢速 R50-DETR 且自带 SA）、`MOTIP2`（尚未开源）及 `DEIM`（CVPR 2025，`Intellindust-AI-Lab/DEIM` 开源且含 COCO 预训练 `D-FINE-L`）后，确定按组合推进策略率先启动 **路线 A（S25：`DEIM-VDA-MOTIP`）**，并在 Stage A0 先行完成 S21–S24 核心资产只读备份。
- **冻结文档（[S25 任务书](a2a/S25_DEIM_VDA_MOTIP_E2E_TASK.md) / [S25 协议](../manifests/protocols/s25_deim_vda_motip_e2e_20261208.yaml) / [二次备份清单](backup_archive_plan_20261208.md) / [LATEST](a2a/LATEST.md)）：**
  1. **Stage A0（纯 CPU）：** 只读校验 SHA-256 并打包 S21 检测器权重、16 份关联/消融权重、9 份 `test35` ZIP 及代码快照至 `/media/imc/data/mot-data/backups/mot_thesis_archive_20261208/`；
  2. **Stage A–B（6 卡 DDP `bf16`）：** 克隆 `DEIM` + 官方 COCO 权重，在完整官方 `DanceTrack train40`（零 `val25/test35` 重叠）精调单类检测器，核验 `val25 DetA >= 80.5`（硬止损 `< 79.5`）与单卡 FPS；
  3. **Stage C（冻结检测器同输入端到端对照）：** 在单次前向 `DEIM` 编码特征图 `7×7 RoIAlign` 上配对训练等参数 `E2E_BASE (DEIM-MOTIP)` vs `E2E_OUR (DEIM-VDA-MOTIP)`（融入 `B2` 邻域空间可见性掩码与质量加权时序，零逐框 ViT 裁剪），评测完整 `val25` 及单卡实时 FPS/显存；
  4. **Stage D/E：** 按冻结门控裁决晋级 `S26` 还是止损转路线 B，停在 Stage E（物理 GPU `1,2,3,4,6,7`，永久禁用 GPU0/5，目标 `<= 10.0h / 55.0 GPUh`，硬上限 `14.0h / 80.0 GPUh`）。
- **未执行 / 下一步：** 校验 YAML 与格式后提交推送至远端，交由服务器启动 S25。

## 2026-12-08 · S25 Stage A0 完成与 Stage A 资产核验

- 已拉取 `921fb1e`。纯 CPU 归档在 `/media/imc/data/mot-data/backups/mot_thesis_archive_20261208/`。核心包 719,021,890 字节，SHA-256 `072e127d5244244e69c09c4dc76ce68baec34485433c173513d380273afb5832`。扩展包 2,395,488,703 字节，SHA-256 `ebdbb63d035365c8228be1844922a7b255595c39fe3092bb00e50f6071919eaf`。逐成员验证 935/395 项且 `SHA256SUMS.txt` 对账通过。
- Stage A 使用 DEIM `09d35d53d39ee3145a1e61e3a989b28b9468d1dd` 官方 D-FINE-L COCO 权重 `a9ac1f9bf51a41a7ec02c373c85e0109f84908dde11d80759b43248dcb638baa`。train40/val25 的 41,796/25,508 帧与 65 份 GT 已与固定 ZIP 对账，训练与验证名单无交集。test35 仅使用旧序列名单核对交集。训练 COCO 索引含 348,930 条标注，源夹位于数据盘 S25 的 `input_inventory.json` 与 `upstream_receipt.json`。
- `upstream_v1.log` 保留回退别名与上游文件名不一致的首次执行，第二次按官方 Model Zoo 配置名解析并取得首选 L 权重。尚无 S25 GPU 结果。下一步是环境锁、六卡 finite smoke 及等参和前缀门。[交接](a2a/LATEST.md)

## 2026-12-08 · S25 Stage A 验收与 Stage B 启动

- `s25_stage_a_detector100_v2` 在物理 GPU 1、2、3、4、6、7 完成每 rank 100 个有限步，约 60 秒实际训练。`s25_stage_a_association_v1` 在 GPU1 比较 `dancetrack0004` 的 220 帧工程片段与 200 帧物理截断。两臂都得到一致的前缀。BASE/OUR 可训练参数为 17,970,240/18,251,137，差 1.563%。这些是工程门证据。
- 数据盘 S25 下 `runtime_lock.json` 保存实际源码、权重、依赖、数据与卡映射。记录本机可选 PyAV 导入和 TorchVision 变换方法名兼容处理。首次监督器摘要在 Python 3.10 哈希 API 处退出，编号保留，随后以流式哈希通过；该次未启动 CUDA。预算保守投影 4.909 小时、29.457 GPUh。已在协议允许区间选定 12 轮和固定末轮 EMA 权重，验证集仅按协议执行三档门，不用于选择训练轮数。
- Stage B 六卡 DDP 正在运行，每轮 1,742 步。下一步以完整 val25 三档 DetA 及运动对照作冻结裁决。低于 79.5 时直接导出收口。[交接](a2a/LATEST.md)

## 2026-12-08 · S25 Stage E

北京时间 2026-12-08 22:34:34 关闭 S25 主尝试。结果为 `DETECTOR_GATE_NOT_MET`。DEIM val25 静态检测 DetA 78.582，最高档阈值 0.60。研究端复核检测止损与底座证据后，决定是否另外立项路线 B。 [报告](../reports/feasibility/s25_deim_vda_motip_e2e_20261208/README.md)

## 2026-12-08 · S25 复核止损与立项 S26（train40 满血 YOLOX-X 800×1440 + 实时共享 B2 + YOLOX-VDA-MOTIP）

- **S25 复核归档（`49c6eb6`）：** Stage A0 纯 CPU 二次备份 100% 验收通过（`mot_core_thesis_bundle_20261208.tar.gz` `719 MB` 与 `mot_optional_aux_weights_and_dets_20261208.tar.gz` `2.40 GB` + `SHA256SUMS.txt`）。Stage B `DEIM D-FINE-L 640×640` 12 轮虽有限收敛（`22.67 FPS`），但因 `640×640` 正方形缩放与缺 CrowdHuman 预训练，在 `val25` 静态 `DetA` 仅 `78.582 < 79.5`（`FN = 21,800`；`DEIM_OCSORT_BYTE` 达 `52.294 HOTA, FN 30,678`），按预设门控及时止损，未耗 Stage C 算力。
- **立项 S26（[S26 任务书](a2a/S26_YOLOX_TRAIN40_REALTIME_AND_MOTIP_TASK.md) / [S26 协议](../manifests/protocols/s26_yolox_train40_realtime_and_motip_20261209.yaml) / [LATEST](a2a/LATEST.md)）：** 切回经 S21 验证的 `YOLOX-X (800×1440, MOT17+CrowdHuman 初始化)` 升级至完整 `DanceTrack train40`（零 `val25/test35` 重叠，物理 GPU `1,2,3,4,6,7`，永久禁用 GPU0/5，目标 `<= 10.0h / 55.0 GPUh`，硬上限 `14.0h / 80.0 GPUh`），在同一冻结 `train40` 检测底座上一次跑清：① 实时共享 `PAFPN 7×7×256` 特征 `B1/B2_PAFPN_RT`（零逐框 ViT 裁剪）；② 复用 `s25_association.py` 的端到端 `YOLOX_MOTIP_BASE` vs `YOLOX_VDA_MOTIP_OUR`；③ 满血 `train40 ViT-B/16` 上界 `B1/B2_VIT_T40`，并实测物理 GPU 1 端到端 `batch=1` FPS 与峰值显存。
- **未执行 / 下一步：** 本轮仅冻结 S26 文档并完成 YAML/格式核验，未运行新 GPU；等待用户确认后 `commit` 并 `push` 交由服务器执行 S26。

<!-- S26:s26_yolox_train40_realtime_and_motip_20261209 -->
## 2026-12-09 S26 · `train40 YOLOX-X` + 实时 `PAFPN` `B2` + `YOLOX-VDA-MOTIP`

- S26 (`s26_yolox_train40_realtime_and_motip_20261209`): outcome=`COMPLETED_PROMOTION_GATE_NOT_MET`, Stage B DetA=`82.595` (@0.45), qualifying=[], resources=`5.580h / 26.346 GPUh`.
- 报告目录: `reports/feasibility/s26_yolox_train40_realtime_and_motip_20261209`


## 2026-12-09 · S26 研究端复核与立项 S27（零检测重训：`PAFPN_RT` 3 种子 + `test35` + `MOTIP v2` 修复探针）

- **S26 复核与本地对账（`e659edd`）：** 独立核对 `per_sequence_metrics.csv`（7 组 × 25 段）与 `aggregate_metrics.csv` 全部 IDSW/FP/FN 零误差；物理 GPU `0/5` 零触碰（`5.580h / 26.346 GPUh`，占盘 `14.80 GiB`）。核心发现：① Stage B 满血 `train40 YOLOX-X 800×1440` 静态 `DetA = 82.595`（`@0.45`, GPU 1 `22.51 FPS`）；② 单次前向共享特征 **`B2_PAFPN_RT`（`59.473 HOTA / 44.037 AssA / 59.268 IDF1 / 89.773 MOTA / 2,072 IDSW / 1,384 高交叠 IDSW / 19.40 FPS / 0.755 GiB`）全方位反超外挂 `ViT-B/16` 版 `B2_VIT_T40`（`59.371 / 16.62 FPS / 1.064 GiB / 2,339 IDSW`）**，相对 `B1_PAFPN_RT` 净增 `+2.535 HOTA / +3.556 AssA / -186 高交叠 IDSW`，相对原生 `B0` 净增 `+4.926 HOTA` 且高交叠 IDSW 仅 `+5`；③ 复核 `scripts/s25_association.py` 与 `scripts/s26_trackers.py` 定位 Track 2（`MOTIP 13.977/15.253`）失灵的三大代码根因（缺归一化 2D 框坐标编码 `[cx/W, cy/H, w/W, h/H]`、未接上游 `TrajectoryModeling` 且扁平 `T=1`、稀疏 4 帧单步监督）。
- **立项 S27（[S27 任务书](a2a/S27_PAFPN_RT_MULTISEED_TEST35_AND_MOTIP_V2_TASK.md) / [S27 协议](../manifests/protocols/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209.yaml) / [LATEST](a2a/LATEST.md)）：** 零检测重训复用 S26 冻结 `train40 YOLOX-X` 与 `PAFPN` 缓存（物理 GPU `1,2,3,4,6,7`，永久禁用 GPU0/5，目标 `<= 7.0h / 35.0 GPUh`、硬上限 `10.0h / 55.0 GPUh`，额外磁盘 `<= 25.0 GiB`）：① Part 1 复用 S26 `seed 13` 并补训 `seed 37/73` 完成 `B2_PAFPN_RT` vs `B1_PAFPN_RT`（+ `B0_KALMAN_MATCHED`）`val25` 3 种子确认，同时打包核验 7 份官方 `DanceTrack test35` CodaBench ZIP；② Part 2 对等修复上述三项接口缺陷的 `YOLOX_MOTIP_BASE_V2` vs `YOLOX_VDA_MOTIP_OUR_V2` 单轮 `seed 13` 探针（带 Stage A `100-step CE < 1.20` 硬门与 GPU 1 真机测速）。
- **未执行 / 下一步：** 校验 S27 YAML 与工作树 diff 后等待用户确认 `commit` 并 `push` 交由服务器启动 S27。

## 2026-12-09 · S27 执行前准备与帧数差异

- 已快进同步 `e659edd → 4b5ce88`，读取 S25/S26 终态与 S27 双线冻结任务。本次完成 CPU 资产核验，S27 CUDA 短测与训练尚未开始。
- 三份协议指定的 S26 检测门、运行锁和 Stage C 评分包 SHA-256 精确一致。检测权重、PAFPN 投影、seed13 两份关联权重和标定，以及三组既有轨迹与效率来源交叉核对通过。全量读取 65 段缓存进行哈希和结构核验，覆盖 train40 41,796 帧与 val25 25,508 帧，标定留出保持 5×128 帧。
- 允许物理 GPU 1、2、3、4、6、7 的 UUID/PCI 映射一致，采样时均无计算进程且利用率为零。GPU0/5 仅在 `/proc` 枚举中识别，未向其发健康查询。数据盘剩余约 2872.8 GiB。详细准备收据保存在忽略目录 `local/s27/preparation_v2.json`。首次索引适配失败日志保存在 `local/s27_preparation_v1.log`，未启动实验作业。
- 发现 Stage C 协议帧数为 38,448，但本地官方 test35 的 seqinfo 和连续 JPEG 名单均为 38,551 帧，已请求研究端确认修订。S26 旧工件索引未包含部分原始缓存、关联权重和效率文件，当前哈希已记录，协议指定的三份历史锚定文件完整一致。
- 下一步实现并冻结 S27 运行命令与配置，从 Stage A 的接口、等参、梯度、身份 CE < 1.20 和前缀门开始。Part 2 若未过冒烟门，按协议仍须完成 Part 1；Stage C 在帧数确认后锁定。[当前准备](a2a/S27_PAFPN_RT_MULTISEED_TEST35_AND_MOTIP_V2_TASK.md)

## 2026-12-09 · S27 Stage A完成，Part1训练启动

- 用户授权官方test35的35段/38,551帧；协议v2在CUDA结果前修订，原38,448帧版本单独留存。重新CPU校验65段S26缓存、输入SHA、白名单映射与完整test名单通过。
- 两臂各100步工程短测及220/200物理前缀通过有限性、非零梯度、等参与初始化检查，末20步平均身份CE为3.974651038646698/3.973357915878296，未过1.20。按协议关闭Part2长训和评测，保留失败门证据，不做微调重试。
- 四组Part1新seed于北京时间11:39后启动，固定6轮/40,710步。AB与CE控制器持续运行，自动完成Part1后导出并停止。新seed严格发射标定与复用seed13旧非严格代理的区别已在标定前锁定并披露。仅GPU1/2/3/4/6/7 UUID可见，GPU0/5无CUDA作业。
- 运行目录：/media/imc/data/mot-data/runs/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209；短测结果、源码快照、依赖与命令锁已保存。源码静态检查、CPU反向、特征截断与MOT格式检查通过，尚无新val25科研指标。下一步保持当前作业运行，待Stage E导出后复核报告，勿重复启动或提交推送。

<!-- S27_RUNTIME_HANDOFF -->
## S27 运行交接（2026-12-09 · `COMPLETED` · 审计 `WARN`）

Part 1 八组 `val25` 与七份 `test35` ZIP（`35` 段 / `38,551` 帧，`READY_NOT_SUBMITTED`）完成：Part 1 数值确认门 `True`（`B2_PAFPN_RT` 三种子 `59.607 ± 0.583 HOTA`，对 `B1` `+2.544 HOTA / +3.587 AssA`，`seed 37/73` 同口径严格标定亦为 `+1.941 / +3.156`；逐段胜/平/负 `17/0/8`，最差 `dancetrack0014 -4.097`）；Part 2 停于 100 步 CE 短测门（`3.975 / 3.973 >= 1.20`），未长训。已补齐工作区完整性审计（`WARN`，`independent_reproduction: NOT_RUN`）与结论边界，并刷新 `artifacts.json` 与 `verify_s27_report.py`。资源 `1.487h / 5.296 GPUh`（GPU `0/5` 零触碰）。

[权威报告](../reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/README.md) · [实验审计](../reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/EXPERIMENT_AUDIT.md) · [结论范围](../reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/CLAIMS_FROM_RESULTS.md)


## 2026-12-09 · S27 研究端复核与立项 S28（零检测重训：轨迹列对齐 + 辅助监督收官探针 `YOLOX-VDA-MOTIP v2`）

- **S27 本地对账与代码审计：** 独立核对 `aggregate_metrics.csv` 与 `per_sequence_metrics.csv` 8 组 × 25 段全部 IDSW/FP/FN 零误差，核验 7 份 `test35`（`35` 段 / `38,551` 帧）CodaBench ZIP 全部就绪（`READY_NOT_SUBMITTED`；随后用户已上传 `seed 73` 配对包并回报 CodaBench 线上 `test35` HOTA：`B1_PAFPN_RT_s73.zip = 60.0`、`B2_PAFPN_RT_s73.zip = 61.80`，盲测净增 **`+1.80` HOTA**，其余指标与 `B0 / s13 / s37` 待补齐）。Part 1 正式确认 **`B2_PAFPN_RT` 3 种子均值 `59.607 ± 0.583 HOTA / 44.345 AssA / 59.716 IDF1 @ 19.40 FPS / 0.755 GiB`**（相对 `B1 +2.544 HOTA / +3.587 AssA`，相对 `B0_KALMAN_MATCHED +5.337`，相对 `B0_OCSORT +5.061`）。审计 `scripts/s27_v2_train.py` 定位 Part 2 100 步停在 `CE 3.97` 的四项根因：① 历史张量未按轨迹槽位列对齐导致 `TrajectoryModeling` 跨帧混杂不同目标；② `IDDecoder` 关闭了 `use_aux_loss`；③ 缺 `G=4` 词槽重排、梯度累积与 warmup；④ 10 秒 100 步短门对从零训练 18.6M 6 层 Transformer 过短。
- **立项 S28（[S28 任务书](a2a/S28_YOLOX_VDA_MOTIP_V2_ALIGNED_TASK.md) / [S28 协议](../manifests/protocols/s28_yolox_vda_motip_v2_aligned_20261209.yaml) / [LATEST](a2a/LATEST.md)）：** 零检测重训复用 S26 冻结 `train40 YOLOX-X` 与 `PAFPN` 缓存（物理 GPU `1,2,3,4,6,7`，永久禁用 GPU0/5，目标 `<= 3.5h / 20.0 GPUh`、硬上限 `5.5h / 32.0 GPUh`，额外磁盘 `<= 5.0 GiB`），对等修复上述四项缺陷后，先过 1-epoch 收敛与 `OnlineV2` 640 尾帧在线一致硬门（`CE < 1.00`, `top-1 >= 75%`, `proxy >= 40.0`），再跑 24 轮 `2×3` 卡 DDP 与 `val25` 闭环及 GPU 1 真机测速；本轮作为冻结 `PAFPN + MOTIP v2` 的最终裁决轮。
- **未执行 / 下一步：** 校验 S28 YAML 与工作树 diff 后等待用户确认 `commit` 并 `push` 交由服务器启动 S28。

<!-- S28_RUNTIME_HANDOFF -->
## S28 运行交接（2026-12-09 · `COMPLETED` · 决定 `CLOSE_FROZEN_PAFPN_MOTIP_ROUTE`）

S28 完成冻结 `PAFPN` + 轨迹列对齐 `MOTIP v2`（`use_aux_loss=True`, `G=4`, `24` 轮，`seed 13`）全流程：**`YOLOX_VDA_MOTIP_OUR_V2` 取得 `56.106 HOTA / 39.546 AssA / 55.627 IDF1 / 89.168 MOTA / 4104 IDSW @ 16.53 FPS (0.825 GiB VRAM)`**，相对 `YOLOX_MOTIP_BASE_V2`（`58.969 HOTA / 43.318 AssA`）净胜 `-2.862 HOTA / -3.772 AssA`，晋级门 `NOT_MET -> CLOSE_FROZEN_PAFPN_MOTIP_ROUTE`。 GPU `0/5` 零触碰，资源 `4.019h / 15.229 GPUh`。停止于 Stage E（未自动 commit/push），待研究端复核与独立审阅。

[权威报告](../reports/feasibility/s28_yolox_vda_motip_v2_aligned_20261209/README.md) · [实验审计](../reports/feasibility/s28_yolox_vda_motip_v2_aligned_20261209/EXPERIMENT_AUDIT.md) · [结论范围](../reports/feasibility/s28_yolox_vda_motip_v2_aligned_20261209/CLAIMS_FROM_RESULTS.md)



## 2026-12-09 · S28 本地复核归档与官方 `test35` 阶段性成果合并汇总

- **S28 独立复核（`7840d26`）：** 本地脚本核对 `aggregate_metrics.csv` 与 `per_sequence_metrics.csv` 2 组 × 25 段全部 IDSW/FP/FN 零误差；物理 GPU `0/5` 零触碰（`4.019h / 15.229 GPUh / 0.325 GiB`）。Stage A 1-epoch 门全部通过（`CE 0.2147 / 0.1847`, `top-1 93.68% / 95.42%`, 留出尾帧 `matched_idf1_proxy 81.98 / 79.78`），但 24 轮后 `YOLOX_MOTIP_BASE_V2 = 58.969 HOTA`（`3,264 IDSW @ 16.95 FPS`）、`YOLOX_VDA_MOTIP_OUR_V2 = 56.106 HOTA`（`-2.862`, `4,104 IDSW @ 16.53 FPS`），确认 18.6M 解码器在冻结 `PAFPN` 特征上于 10 轮后达 `99.5%–100%` 训练过拟合，按协议正式关闭冻结 `PAFPN + MOTIP` 路线（`CLOSE_FROZEN_PAFPN_MOTIP_ROUTE`）。
- **官方 `test35` 阶段成果正式汇总（[dancetrack_test35_codabench_20261209.md](milestones/dancetrack_test35_codabench_20261209.md)）：** 归档同冻结 `train40 YOLOX-X` 底座三方官方 CodaBench 盲测（`seed 73`）HOTA：**`B0_OCSORT_USEBYTE = 56.60` → `B1_PAFPN_RT = 60.00`（`+3.40`）→ `B2_PAFPN_RT = 61.80`（`+5.20` vs `B0`，`+1.80` vs 等参 `B1`）**，并与 S26–S28 四范式横评（`B0` / `B1` / `B2_VIT` / `MOTIP_V2` / `B2_PAFPN_RT`）统一入库；`DetA/AssA/MOTA/IDF1` 分项及 `s13/s37` 在线回执保持 `PENDING_USER_DETAILS` 标注。
- **未执行 / 下一步：** 清理旧暂存 `stash@{0}` 并校验 `git diff --check`，不自动 commit/push；同步向用户提供面向 `70+` 高天花板路线（全联合端到端 `MOTIP`/`FDTA` vs `SAM2MOT` 掩码交互 vs `DINOv2/v3`+多线索 vs `DiT`/生成式）的调研与脑暴选型。


## 2026-12-09 · 立项 S29（方向 A 过夜主战：全联合端到端 `MOTIP + VDA-Adapter` 冲击 `70+` 赛道）

- **路线选型与立项（[S29 任务书](a2a/S29_E2E_MOTIP_VDA_ADAPTER_TRAIN40_TASK.md) / [S29 协议](../manifests/protocols/s29_e2e_motip_vda_adapter_train40_20261209.yaml) / [LATEST](a2a/LATEST.md)）：** 结合 2025–2026 `70+` SOTA 文献核查与 S28 冻结特征实证，用户决定趁夜间算力窗口率先推进方向 A（全联合端到端 `MOTIP`）。复用本机已验证的 `MOTIP@ffc0e905`、`s01-motip` 环境及官方 `train40`-only 权重 `r50_deformable_detr_motip_dancetrack.pth`（S16 实测 `val25 = 64.520 HOTA`，`63.7%` IDSW 为同帧高交叠竞争；零 `val25/test35` 重叠），将 `B2` 邻域条件空间可见性掩码封装为单次前向 DETR 多尺度编码器 `7×7×256` 零初始化残差适配器（`VDA-Adapter`，`<=3%` 新增参数，最后层 `out_proj` 零初始化，严禁对 2D 框坐标或 `trajectory_features` 乘标量 `quality`）。
- **执行与预算边界：** 物理 GPU `1,2,3,4,6,7`（永久禁用 GPU0/5），6 卡 `bf16` 50-step 测速后按 `[4, 3, 2]` 阶梯锁定双臂总墙钟 `<= 11.0h / 66.0 GPUh`（硬上限 `14.0h / 84.0 GPUh`，新增磁盘 `<= 15.0 GiB`），顺序对等全联合微调 `E2E_MOTIP_BASE_FT` 与 `E2E_MOTIP_VDA_FT`（`seed 13`），在 `val25` 零调参双协议（主 `hungarian@0.30`、副 `object-max@0.20`）评测并与冻结 `E2E_MOTIP_OFFICIAL_ZERO_FT` 三方比对，严禁触碰 `test35` 与 `SportsMOT`。
- **未执行 / 下一步：** 校验 S29 YAML 与全部本地归档文档后等待用户确认一并 `commit` 并 `push`，交由服务器过夜启动 S29。

## 2026-12-09 · S29 Stage A工程验收，科学口径待决

- 已快进同步origin/main至`f66c5a0`，读取S29冻结任务与协议，保留S01–S28原始目录，上游MOTIP未改写。官方权重SHA、commit及train40/val25的41,796/25,508帧与哈希、零交集通过。
- 新增单次编码器RoI读取的零初始化Adapter共478,785参数（实际原模型59,141,664的0.8096%）；CPU719个共享状态张量一致。GPU1的220帧真实图像Step-0嵌入/框/ID logits/轨迹一致，物理截断200帧前缀一致。
- 首次elastic分布式rendezvous在worker前SIGSEGV，优化器步数0，失败保留；静态单机rendezvous兼容修复1/2后，BASE v2和VDA v1均通过6rank×50步BF16有限门。VDA首次反向所有指定模块梯度非零。只用GPU1/2/3/4/6/7固定UUID，0/5排除，未触碰test35/SportsMOT。
- 30帧原生片段、4帧DETR训练、anchor_stride4得到10,179片段/轮与1,697步/rank/轮。两臂采样哈希一致；4轮预算暂选投影9.308h/45.631GPUh。尚未运行正式零微调基线、长训或val25科研评测。
- 待决项是S29 det/newborn0.50/0.50与所引用S16 64.520 HOTA实际0.30/0.60不同。已请求用户明确，建议用S29显式阈值重测同口径基线；未擅自修改科学门。下一步在选择后修订协议、验收官方基线并冻结正式日程，再自动推进B–E。
- [Stage A报告](../reports/feasibility/s29_e2e_motip_vda_adapter_train40_20261209/README.md)。原始目录`/media/imc/data/mot-data/runs/s29_e2e_motip_vda_adapter_train40_20261209/`，源快照、失败尝试、逐rank日志、CPU/GPU工程门完整保留。源码静态/编译检查通过，未自动commit/push。

## 2026-12-09 · S29用户确认S29阈值，启动同口径官方基线

- 用户明确“那就按s29,你注明”。协议v2固定所有条件det/newborn=0.50/0.50，主hungarian@0.30、副object-max@0.20保持；S16历史0.30/0.60的64.520仅作背景。同阈值ZERO_FT实测主协议HOTA作为+0.8门参照，其余晋级阈值不变。
- 修订与用户授权在完整S29基线或长训结果出现前保存，原协议和待决报告独立留存。GPU1正在运行官方零微调双协议val25及物理200帧前缀；共享每帧DETR输出的双闭环还在0004前220帧与未改动RuntimeTracker.update逐帧核对。
- 双臂完整4轮样本日程已在CPU冻结，每轮10,179片段/1,697步/rank，4轮每臂6,788步、40,728含DDP补齐的全局片段暴露。后续将以实测基线耗时校核预算锁，然后自动推进双臂顺序训练、双协议评测/画像、官方指标与Stage E报告；GPU0/5排除，test35/SportsMOT/多seed不启用，未commit/push。

<!-- S29_RUNNING_HANDOFF -->
## 2026-12-09 · S29 running

Stage A已通过，锁定4轮/6788步每臂，正在依次执行六卡BASE与VDA联合微调，之后自动双协议val25/画像/导出后停止。 同阈值官方基线与原S16分开记载。证据路径/media/imc/data/mot-data/runs/s29_e2e_motip_vda_adapter_train40_20261209，下一步保持当前作业运行，不重复启动。 [报告](../reports/feasibility/s29_e2e_motip_vda_adapter_train40_20261209/README.md)

<!-- S29_FINAL_HANDOFF -->
## 2026-12-10 · S29 final

Stage E已完成并停止，数值晋级门=False；主协议VDA相对BASE ΔHOTA=+0.297773、ΔAssA=+0.303870。语义完整性与结论审阅待补。 同阈值官方基线与原S16分开记载。证据路径/media/imc/data/mot-data/runs/s29_e2e_motip_vda_adapter_train40_20261209，下一步仅研究端复核报告及待补语义审阅，不扩大实验。 [报告](../reports/feasibility/s29_e2e_motip_vda_adapter_train40_20261209/README.md)

## 2026-12-10 · S29完成后核查与交接

- S29于05:59:49完成并按协议停止，未人工中断训练。两臂各4轮、6,788步/rank，40,728片段暴露/臂；三条件双协议6×25段、各25,508帧全部完成。总墙钟9.174h/45.822GPUh，GPU0/5排除，未扩大scope或commit/push。
- 同阈值det/newborn0.50/0.50主协议：ZERO59.632421、BASE62.253267、VDA62.551039 HOTA；VDA-BASE仅+0.297773 HOTA/+0.303870 AssA，未过65.5/+1.0/+1.5门。副协议VDA-BASE为-0.808674 HOTA/-1.512015 AssA；主协议总IDSW+65、高交叠+105、缺口后+37，13/0/12视频、0058最差-14.501590。不得只报告总体小增益。
- 自动确定性核验通过1,404个官方导出字段、150轨迹和81,456个rank训练更新。新鲜同家族完整性审阅WARN、结果到主张no，均为provisional，未独立训练/推理/评测；审阅直接核对原始TrackEval详细CSV，比例字段受CSV精度影响最多约2.96e-6点，计数一致。
- 完整逐步曲线、两臂各4份模型权重、SHA/CPU重载、推理轨迹与诊断样本均保存于数据盘。初始报告在报告修订目录归档，后补仅为审阅和文档，不修改科学结果。CPU预处理测量差异大于Adapter约2.929ms成本，不能声称VDA计算更快。
- 决定NO_PROMOTION/STOP_CURRENT_VARIANT。下一步仅研究端复核[权威报告](../reports/feasibility/s29_e2e_motip_vda_adapter_train40_20261209/README.md)与既有负结果，另立新假设须新协议；不自动S30/多seed/test35/SportsMOT，也不调阈值或微调补跑。

## 2026-12-10 · S29 研究端复核关闭与 S30（`SAM 2.1` 跨范式像素级可见性蒸馏）立项

- **2022–2026 前沿文献调研与创新性查重归档（[mot_2022_2026_survey_and_novelty_audit_20261209.md](research/mot_2022_2026_survey_and_novelty_audit_20261209.md)）：** 梳理五大 MOT 范式与遮挡/可见性专题先例，明确阶段一 `B2_PAFPN_RT`（官方 `test35 = 61.80 HOTA @ 19.40 FPS / 0.755 GiB / 356K` 参数）的真实独特贡献与表述红线，并确立 `SAM 2.1` 跨范式像素级可见性蒸馏为最高协同论文拓展路线。
- **S29 研究端复核与机理定位（`911442d`）：** 独立核对 `aggregate_metrics.csv`、`per_sequence_metrics.csv`、`learning_curves.csv` 与 `scripts/s29_adapter.py`，确认工程合规、GPU `0/5` 零触碰（`9.174h / 45.822 GPUh`），并定位未过门根因：① `VDA-Adapter` 残差幅值比 `||delta|| / ||original||` 膨胀至第 4 轮均值 `0.716`（`out_proj_norm = 2.58`）且对无遮挡框无条件叠加，导致 `dancetrack0058` 暴跌 `-14.502`、副协议反转 `-0.809 HOTA`（`8/0/17`）；② 两臂 4 轮 `native_id_loss` 均值（`0.235/0.235/0.203/0.239` vs `0.242/0.236/0.201/0.240`）几乎重合。按防陷入规则正式终止当前 `R50-DETR MOTIP` 微调路线，不追加调参补跑。
- **立项 S30（[S30 任务书](a2a/S30_SAM2_PIXEL_VISIBILITY_DISTILLATION_TASK.md) · [S30 冻结协议](../manifests/protocols/s30_sam2_pixel_visibility_distillation_20261210.yaml) · [LATEST](a2a/LATEST.md)）：** 经用户批准，零检测重训启动 `SAM 2.1` 跨范式像素级可见性蒸馏（Teacher–Distillation–Student）：在隔离环境 `/media/imc/data/mot-data/envs/sam2` 安装 `SAM 2.1 (sam2.1_hiera_small)`，离线提取 SportsMOT `train45` 与 DanceTrack `train40` 互斥多目标像素级可见性软标签，蒸馏至推理零开销的 `356K` `B2_PAFPN_RT`（`seeds 13/37/73`），同步完成 SportsMOT 三臂跨视角排球修复验证、DanceTrack `val25` 三种子确认与条件 `test35` 打包、11 段留出 `val` 离线像素可见性对齐诊断及同冻结 S26 `YOLOX-X` 检测上的零 GT 在线教师上界 `TEACHER_YOLOX_SAM2_REF`（预算 `<= 10.0h / 45.0 GPUh / 35.0 GiB`，严禁触碰 GPU `0/5` 与修改现有 MOT 主环境）。
- **未执行 / 下一步：** 本地校验 S30 YAML 与文档链接后等待用户确认 `commit` 并 `push`，交由服务器按 Stage A0 → E 执行 S30。

<!-- S30_RUNNING_STAGE_A1 -->
## 2026-12-10 · S30 RUNNING_STAGE_A1

正在进行预定5段训练视频的教师掩码质量与预算审计；仅A0工程门已通过。 已核验隔离环境/输入与GPU1十帧工程门；原始证据`/media/imc/data/mot-data/runs/s30_sam2_pixel_visibility_distillation_20261210`。限制与精确下一步见[报告](../reports/feasibility/s30_sam2_pixel_visibility_distillation_20261210/README.md)。未自动commit/push或上传。

## 2026-12-10 · S30运行实现与自动续跑已部署

- 已快进58a68f1；隔离SAM2环境为Python3.11.15/torch2.5.1+cu121，SAM2固定2b90b9f5ceec907a1c18123530e92e794ad901a4，small权重SHA256 6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38。原PAFPN实际环境torch2.6.0cu124保留不动，包版本快照核对一致。
- A0 GPU1十帧有限门通过；A1仅GPU1依序完成5段冻结训练视频的全段掩码审计，目前正在第2段。所有GPU尝试保留UUID/PCI/占用/命令/源码哈希及内核错误守卫；物理0/5排除。
- 新增scripts/s30_*.py实现B-E的预算门、6卡分片、同配方3种子训练、完整评测、离线对齐、零GT教师与条件test35打包。CPU验证精确356353/356482参数、原生采样器与SAM2检测索引目标匹配及有限反向；这只有工程意义，尚无S30闭环科研结果。
- Sports完整FP16 ROI约64.6GiB超过35GiB磁盘预算；采用S24已验证的匿名RAM暂存，不改变特征精度/样本/损失，保留检测与索引/哈希并披露ROI生命周期。Stage B前另合并SAM2与特征提取投影，须<=3h才开跑。
- 自动续跑控制器已等待A1门，PASS后自动B→C→D→E，失败保留部分报告；总预算10h/45GPUh/35GiB不扩大。Stage E已安排新鲜同家族审阅与报告核查；不自动commit/push或上传。证据位于/media/imc/data/mot-data/runs/s30_sam2_pixel_visibility_distillation_20261210。下一步保持现有进程，无需重复启动。

<!-- S30_STOPPED_PARTIAL -->
## 2026-12-10 · S30 STOPPED_PARTIAL（含独立只读审阅收尾）

执行停在门禁：RuntimeError('A1_TEACHER_MASK_GATE_NOT_MET')；未运行的下游组明确列为NOT_RUN。 已核验隔离环境/输入与GPU1十帧工程门；A1 5 段掩码质量指标全过（无遮挡 `0.4722`、高遮挡 `0.3102`、对比 `-0.1620 <= -0.05`、与 `y2` L1 分歧 `0.5164`、峰值显存 `<= 1.1558 GiB`），唯一失败项为 6 卡 LPT 掩码推算 `3.0189h > 3.000h`（`0.8489h / 0.7367 GPUh`）。已补全两路独立只读审阅并更新产物索引：`EXPERIMENT_AUDIT = PASS`（`provisional`，确认零 val/test 泄露、`310` 个原 MOT 包零变化、下游表格全为 `NOT_RUN`、GPU `0/5` 零触碰）与 `CLAIMS_FROM_RESULTS = claim_supported: no`（`independent_reproduction: NOT_RUN`）；原始证据 `/media/imc/data/mot-data/runs/s30_sam2_pixel_visibility_distillation_20261210`。限制与精确下一步见 [部分报告](../reports/feasibility/s30_sam2_pixel_visibility_distillation_20261210/README.md) · [实验审计](../reports/feasibility/s30_sam2_pixel_visibility_distillation_20261210/EXPERIMENT_AUDIT.md) · [主张边界](../reports/feasibility/s30_sam2_pixel_visibility_distillation_20261210/CLAIMS_FROM_RESULTS.md)。未启动新 GPU 作业，未自动 commit/push 或上传。

## 2026-12-10 · S30 v1 复核归档与 S30 v2 放行立项（零科学变更，工程提速 + `4.5h` 联合提取门）

- **S30 v1 复核（`9cff216`，`STOPPED_PARTIAL`，`EXPERIMENT_AUDIT=PASS`，`claim_supported=no`）：** 独立核对 `teacher_mask_audit.json` 与 `scripts/s30_masks.py`：隔离 `SAM 2.1` 环境（`/media/imc/data/mot-data/envs/sam2`）与 `sam2.1_hiera_small.pt` 零事故建成，原 MOT 主环境 `310` 包未改动，GPU `0/5` 全程零触碰（`0.849h / 0.737 GPUh`）。5 段诊断训练视频（`3,742` 帧 / `17,719` 目标）全部通过质量与显存硬门（无遮挡覆盖 `0.472`、高遮挡 `0.310`、对比 `-0.162 <= -0.05`、峰值显存 `1.10–1.16 GiB <= 18 GiB`、`y2` L1 分歧 `0.516` 且排球最高 `0.537`），仅因 `1.15×` 安全系数后的 Stage B 预测 `3.0189h > 3.000h`（裸投影 `2.625h`，仅超 68 秒）按门止损，下游 Stage B–D 均标 `NOT_RUN`。代码审阅定位到 `area_grid` 在 1080p 全图上每目标重复 4–5 次 `float64` 2D 积分以及 `offload_state_to_cpu=True` 带来的冗余开销。
- **立项 S30 v2（[S30 v2 任务书](a2a/S30_V2_SAM2_PIXEL_VISIBILITY_DISTILLATION_TASK.md) · [S30 v2 冻结协议](../manifests/protocols/s30_sam2_pixel_visibility_distillation_v2_20261210.yaml) · [LATEST](a2a/LATEST.md)）：** 经用户批准，在无任何 Stage B/C/D 结果前立项不可变新运行 ID `s30_sam2_pixel_visibility_distillation_v2_20261210`（保留 v1 完整不可变），复用已装 `sam2` 隔离环境，授权 `area_grid` 局部整数 ROI 积分（单测误差 `<= 1e-6`）与 `offload_state_to_cpu=False` 两项数学等价提速，并将 Stage A1/B 联合提取墙钟门放宽至 `4.5h`（总预算仍 `<= 10.0h / 45.0 GPUh / 35.0 GiB`），其余科学输入、对照、种子（`13/37/73`）与晋级门零变更。
- **未执行 / 下一步：** 本地校验 v2 YAML 与文档链接并推送至 `origin/main`，交由服务器按 S30 v2 执行 Stage A0 → E。

<!-- S30_V2_RUNTIME_HANDOFF -->
## 2026-12-10 · S30 v2 `COMPLETED_STAGE_E`（审计 `PASS` 暂定 · 主张解离确认 · 决定 `NO_PROMOTION / STOP_ROUTE`）

- **工程与门禁全通过**：遵循 `s30_sam2_pixel_visibility_distillation_v2_20261210.yaml`，物理 GPU `0/5` 全程禁用（`136` 次受保护作业仅使用 UUID 白名单 `1,2,3,4,6,7`），S30 v1 与 `310`-包原 MOT 主环境零变更。A0 核验 `area_grid` 局部整数裁剪数值误差 `0.000e+00 <= 1e-6` 及 10 帧冒烟（`4.54s / 0.754 GiB`）；A1 联合提取推算 `2.158h <= 4.5h`（掩码 `1.812h` + 特征 `0.346h`）过门后自动跑完 Stage B–E 并停机（总耗 `7.191h <= 10.0h`、`33.776 <= 45.0 GPUh`、新增数据盘 `688.6 MB / ~0.641 GiB <= 35.0 GiB`，无自动 `commit/push` 或 CodaBench 上传）。
- **SportsMOT `val45`（`CROSS_TRACKING_DETECTOR_TRANSFER`，`13/37/73`）**：主张 1 = **`FAIL`**。`B2_PAFPN_RT_SAM2_DISTILL` 总体 `58.944 ± 0.293 HOTA / 48.801 AssA / 2,080.3 IDSW` 低于 `B2_PAFPN_RT_Y2`（`59.575 ± 0.500 HOTA / 51.708 AssA / 1,725.7 IDSW`）；排球 `15` 段仅 `66.735 ± 0.608`，低于 `B2_Y2`（`67.389`，`Δ = [-0.155, -0.709, -1.098]`）与 `B1`（`68.225`）。`STRICT_HIGH_EMIT` 校准为 `SAM2` 选出更高 `HIGH=0.58`（`B1/Y2=0.51`），减少 `13,480.3` 跨视野 FP 抬升了 `DetA/MOTA`，但三项运动关联指标 `AssA` 全部下降（`-3.200 / -1.736 / -4.278`）。
- **DanceTrack `val25`（`13/37/73`）**：主张 2 = **`NOT_MET`**（`test35_trigger = False`）。同阈值 `HIGH=0.35 / LOW=0.30` 下，`B2_PAFPN_RT_SAM2_DISTILL` 取得 `59.121 ± 0.141 HOTA / 43.737 AssA / 2,211.0 IDSW @ 19.261 FPS / 0.755 GiB`（`3/3` 胜 `B1 57.064`，`0/3` 胜 `B2_Y2 59.607 ± 0.583 / 44.345 AssA`）。
- **机理对齐与零 GT 在线教师**：11 段留出 `val` 离线对齐（`6,147,099` 网格细胞）**`PASS`**（`L1 0.4626 -> 0.1142`、`AUROC 0.6676 -> 0.9605`、`Pearson r 0.2584 -> 0.8899`，排球 `L1 0.4931 -> 0.1083`）；同冻结 S26 检测上的零 GT `TEACHER_YOLOX_SAM2_REF`（全 `25/25` 段）取得 `30.346 HOTA / 11.665 AssA / 83,115 IDSW @ 1.642 FPS / 5.114 GiB`（含解码与实时双环境 IPC）。
- **独立审阅与决定**：确定性核验 `PASS`（`7,659` 单元格 / `56` 总体行 / `795` 逐视频行零误差）；独立只读审阅 [`EXPERIMENT_AUDIT.md`](../reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/EXPERIMENT_AUDIT.md) = **`PASS`**（暂定，`independent_reproduction: NOT_RUN`），[`CLAIMS_FROM_RESULTS.md`](../reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/CLAIMS_FROM_RESULTS.md) 证实“高像素对齐与闭环关联解离”（将 `~0.80` 盒级可见度稀疏化至 `~0.40` 剪影占空比并同时耦合至空间归一化与质量加权反而不利关联）。**正式决定 `NO_PROMOTION / STOP_ROUTE`（禁止追加 S30 调参或打包 `test35`，下一步仅研究端复核并转向全新机理路线）。**
- **产物**：原始目录 `/media/imc/data/mot-data/runs/s30_sam2_pixel_visibility_distillation_v2_20261210`；权威报告 [README.md](../reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/README.md) · [EXPERIMENT_AUDIT.md](../reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/EXPERIMENT_AUDIT.md) · [CLAIMS_FROM_RESULTS.md](../reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/CLAIMS_FROM_RESULTS.md)。未自动 `commit/push` 或上传。

## 2026-12-10 · S30 v2 研究端复核与 S31（路线 2 `Hybrid-OC` 实时 SOTA 冲击 + 路线 1 机理闭环与 `MOT17`）立项

- **S30 v2 复核归档（`a4ef2b1`，`COMPLETED_STAGE_E`，`EXPERIMENT_AUDIT = PASS`，`NO_PROMOTION / STOP_ROUTE`）：** 独立核对 `seed_summary.csv`、`decision.json`、`efficiency_frontier.csv` 与 `CLAIMS_FROM_RESULTS.md`（`7.191h / 33.776 GPUh / 0.641 GiB`，GPU `0/5` 零触碰）。确认：① 离线像素可见性对齐 `PASS`（`L1 0.4626 -> 0.1142`、`AUROC 0.6676 -> 0.9605`），但因剪影去背景使预测均值从 `0.804` 骤降至 `0.396` 压垮 `det_quality` 与 `7×7` 池化支集，导致闭环 `B2_SAM2_DISTILL` 在 DanceTrack（`59.121` vs `Y2 59.607`）与 SportsMOT（`58.944` vs `Y2 59.575`）均弱于原 `B2_Y2`，正式关闭剪影蒸馏路线；② 同步确证单次前向 `356K` `B2_PAFPN_RT`（`Y2` 版）在 SportsMOT `val45` 3 种子达 `59.575 ± 0.500 HOTA`（胜 `B1 +1.404 HOTA / +2.510 AssA`，篮球 `+3.275`）；③ 零 GT 极简在线 `SAM 2.1` 基线 `TEACHER_YOLOX_SAM2_REF`（全 25 段）实测 `30.346 HOTA @ 1.642 FPS / 5.114 GiB`。
- **立项 S31（[S31 任务书](a2a/S31_HYBRID_MOTION_OCC_MECHANISM_AND_MOT17_TASK.md) · [S31 冻结协议](../manifests/protocols/s31_hybrid_motion_occ_mechanism_and_mot17_20261210.yaml) · [LATEST](a2a/LATEST.md)）：** 经用户批准合并推进路线 2 与路线 1，零检测重训、零 `SAM 2.1` 重提：① Track 1 升级严格因果实时 `Hybrid-OC` 前端（`HMIoU + OCM + ORU + TCM + OCR`）并复用 S27/S30 v2 权重评测 DanceTrack `val25` 与 SportsMOT `val45`（过门条件打包 5 份 `test35` ZIP）；② Track 2 复用 S30 v2 `masks.npz` 构造保留背景的纯像素前后遮挡监督 `B2_PAFPN_RT_SAM2_OCC_ONLY`（3 种子）因果闭环剪影塌缩根因与排球修复；③ Track 3 在 `MOT17-train-half → MOT17-val-half` 开展第三基准零样本与 3 种子域内泛化（带 `BLOCKED_UNAVAILABLE_MOT17` 优雅降级保护）。预算硬顶 `<= 8.0h / 35.0 GPUh / 25.0 GiB`，物理 GPU `0/5` 永久禁用。
- **未执行 / 下一步：** 本地校验 S31 YAML、链接与格式后等待用户确认 `commit` 并 `push`，交由服务器执行 S31。

## 2026-12-10 · S31 Stage A通过，自动开始Track 2

- 已同步7f5cb1d并冻结原协议v1快照；只读核验S26缓存、S27/S30v2三种子权重与85段归档SAM2伪掩码，原MOT环境不修改，物理GPU0/5排除。
- 原型Hybrid-OC的HMIoU解析门、真实缺口ORU状态恢复门及GPU1的B0/B1/B2七组220帧对物理截断200帧前缀门通过；没有科研HOTA评测。核查到原基线已使用ORU，复用底层且不重复回填。OCM按上游角度归一化方向一致项实现，新增部分是其与HMIoU/TCM/OCR和冻结外观头的组合。
- 五段标签审计PASS：无遮挡9910个匹配目标均值0.9985372201886356、高遮挡2620个均值0.7619059136919393；从28×28 uint8归档分数做面积投射，保留背景，排除自身GT，零SAM2调用。只是工程/伪标签质量证据。
- Stage B自动控制器已启动：构造85段OCC目标、匿名RAM重建并逐字节核对Sports PAFPN、训练两域各3种子固定6轮。后续Track 1标定/完整评测/条件打包与报告自动推进，硬预算8h/35GPUh/25GiB，不自动commit/push或上传。
- MOT17本地数据缺失但官方下载HTTP206可用，正在数据盘获取7段FRCNN所需数据。冻结bytetrack_x_mot17是官方full-train test model，不能冒充half-val无泄漏ablation；已请求科学输入选择并保留来源证据，未启动Track 3 GPU。该问题不阻断Track 1/2。下一步保持当前作业，待用户选择后形成精确修订或记录第三轨跳过。原始证据/media/imc/data/mot-data/runs/s31_hybrid_motion_occ_mechanism_and_mot17_20261210。

<!-- S31_B_TRACK2_FEATURES_AND_TRAINING -->
## 2026-12-10 · S31 B_TRACK2_FEATURES_AND_TRAINING

Stage A已过，正执行Track2的特征提取与3种子固定6轮训练；尚无本轮科研结论。 证据`/media/imc/data/mot-data/runs/s31_hybrid_motion_occ_mechanism_and_mot17_20261210`，限制与精确下一步见[报告](../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/README.md)。未自动commit/push或上传。

## 2026-12-10 · S31用户授权仅修订Track 3为v2

- 用户明确仅更换MOT17检测来源：官方ablation优先，获取受阻时自动回退指定纯COCO权重，完整MOT17 test模型继续禁用。已形成协议v2及不可变授权快照，逐字段确认Track 1/2、晋级门、GPU政策和8h/35GPUh/25GiB预算均相同，未暂停6组OCC训练。
- 官方ablation已通过GoogleDrive获取（793MB）、SHA256 26cb8d2808664e5068a4c812d53becbc948b47fd6eacf2b45db049ab40c48b1a、98,995,378参数的CPU严格加载。纯COCO备选SHA按用户指定6ad4cc404c047ba882042debe946928207dc3c10692c1c7817780ca921625161锁定，保留80类头并仅过滤person。
- 官方MOT17数据首轮传输在4.23/5.86GB截断；失败日志和原partial不覆盖，新v2尝试从断点另写归档文件，原失败前缀SHA/字节数保留。仅为数据获取兼容恢复，不进行检测重训或SAM重提。来源声明依据官方文档，无逐帧训练清单证明。下一步完成数据验收后自动执行已授权第三轨，再导出Stage E；无需重新确认。

## 2026-12-10 · S31第三轨依赖已就绪，主训练连续运行

官方MOT17.zip断点续传完成（SHA256 7b486bb2af5cfedbfabc020511ff933a3edbf12182ce4985eec1a210f20f9e06），7段FRCNN共5316帧全部到齐；按冻结floor半切为2657/2659帧。官方ablation权重获取与CPU严格加载通过，第三轨v2 ready gate PASS，未使用完整MOT17 test权重。两域各3种子OCC训练仍按原配置运行，原MOT环境未改，GPU0/5排除。下一步自动继续完整训练/评测、Hybrid标定与测速，再执行第三轨并停在Stage E审阅导出，无需再次确认或重启。

<!-- S31_B_TRACK2_COMPLETED -->
## 2026-12-11 · S31 B_TRACK2_COMPLETED

Track2两域各3种子训练/评测完成，数值门=False；继续Hybrid前端闭环与MOT17，未作最终主张判断。 证据`/media/imc/data/mot-data/runs/s31_hybrid_motion_occ_mechanism_and_mot17_20261210`，限制与精确下一步见[报告](../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/README.md)。未自动commit/push或上传。

<!-- S31_C_HYBRID_COMPLETED -->
## 2026-12-11 · S31 C_HYBRID_COMPLETED

Track1过门=False；Track2数值门=False；MOT17=待执行。自动继续后续冻结阶段。 证据`/media/imc/data/mot-data/runs/s31_hybrid_motion_occ_mechanism_and_mot17_20261210`，限制与精确下一步见[报告](../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/README.md)。未自动commit/push或上传。

<!-- S31_STOPPED_PARTIAL -->
## 2026-12-11 · S31 STOPPED_PARTIAL

执行已停止，失败/未完成原因：CalledProcessError(1, ['/home/imc/anaconda3/envs/mot-det/bin/python', '/home/imc/yzy/MOT/scripts/s31_mot17.py', 'execute'])。 证据`/media/imc/data/mot-data/runs/s31_hybrid_motion_occ_mechanism_and_mot17_20261210`，限制与精确下一步见[报告](../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/README.md)。未自动commit/push或上传。

<!-- S31_STAGE_E_FACTUAL_COMPLETION -->
## 2026-12-11 · S31 Stage E事实核验与部分结果交接

- 完成Track1/2全种子原始结果导出后的核验与报告字段/覆盖补齐，未重新训练、跟踪或TrackEval。Dance Hybrid `60.27058959007263 HOTA`，过B1门但未过绝对/相对Y2晋级门；Sports相对Y2 `−0.8207301298777239`。OCC机理主门与排球附加门失败，Hybrid-OCC/test35未触发。
- MOT17数据与ablation权重可用、7序列5316帧、train/val-half 2657/2659，14组特征完成；迁移plain轨迹6组存在但未评分，Hybrid标定非有限Kalman预测导致6attempt失败/取消，域内训练和共享对照未启动。绝不把未评分轨迹称官方结果。原收据墙钟3.8538134674893487h、14.16856663816505 GPUh；当前原8h预算已过期。
- 实际验证：14,175源指标单元、540种子摘要单元、6拟合/204,390连续有限步骤与final-only权重、55份允许UUID启动归档、310包前后相等、90份Sports ROI哈希回执、93条源码快照记录。Sports原匿名RAM已释放，仅回执可核，不是独立实验复现。初始报告/上下文归档在`/media/imc/data/mot-data/runs/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/review_snapshots/20261211T024724+0800`。
- 两份初次语义审阅配额错误保存在ignored `.aris/traces/`，无实质裁决；用户继续后恢复同一路线，尚待返回。后续父agent的CPU-only取证单列为停机后工程证据，不更改科学输入/门/预算。
- 权威[报告](../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/README.md)、[覆盖](../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/coverage.json)、[核验](../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/post_execution_checks.json)、[实验审计](../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/EXPERIMENT_AUDIT.md)、[主张边界](../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/CLAIMS_FROM_RESULTS.md)。后续由用户确认归档决定，详见下文更新。

<!-- S31_POSTSTOP_CPU_FORENSICS_HANDOFF -->
## 2026-12-11 · S31停止后CPU工程取证、独立审阅完成与正式归档（用户决定不补跑 MOT17）

- **停机后 CPU 取证（非新增科研结果）**：以 `CUDA_VISIBLE_DEVICES=""` 完成 `19.946446515037678` 秒 / `853` 步未改代码的 train-tail 故障回放，定位 `MOT17-02-FRCNN` 源 train 帧 `298`（`cfg=[0.55,0.35,0.30]`）使状态面积降至 `-896.1766892918922`、帧 `299` 转框产生 `NaN`；`0` GPU / optimizer / TrackEval。脱离原实现的候选只通过捕获无效/有效状态测试（`candidate_acceptance_v2.json` 给出 `0/0` 保留与有效预测 bitwise 相等），未安装、未跑 GPU 门。原 `3.853813h / 14.168567 GPUh / 14.537 GiB` 收据不变。证据见 [poststop_cpu_forensics.json](../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/poststop_cpu_forensics.json)。
- **两路独立只读审阅已完成（保留初次配额错误 trace）**：[EXPERIMENT_AUDIT.md](../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/EXPERIMENT_AUDIT.md) = **`WARN`**（Tracks 1/2 数据、指标、55 次 GPU `0/5` 排除与取证全数核验无误，`MOT17` `0/26` 未评分，`independent_reproduction: NOT_RUN`）；[CLAIMS_FROM_RESULTS.md](../reports/feasibility/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/CLAIMS_FROM_RESULTS.md) = **`PARTIALLY_SUPPORTED_PRIMARY_GATES_FAILED / NO_PROMOTION`**。
- **正式归档决定**：**用户决定本轮就此归档、不补跑 MOT17**；S31 以 `STOPPED_PARTIAL / NO_PROMOTION` 归档收口（脱离运行时的 v3 修复草案 `local/s31_mot17_runtime_repair_v3/proposal.yaml` 保持 `DECLINED_BY_USER_ARCHIVED_NO_RERUN` 未执行状态，无 `test35` 新包，原 8h 窗口已过期不续期，不复活 S27/S30/S31 增量变体）。

## 2026-12-11 · S31 研究端复核与 S32（`MOT17` 纯 `B1/B2` 收口 + `TripleJoy/SAM2MOT` 快慢协同冲刺 70+ SOTA）立项

- **S31 独立复核（`d8caaf1`，`STOPPED_PARTIAL / NO_PROMOTION`，`EXPERIMENT_AUDIT = WARN`）：** 核对 `seed_summary.csv`、`decision.json` 与两路审阅报告（`3.854h / 14.169 GPUh / 14.537 GiB`，GPU `0/5` 零触碰，`14,175` 单元零误差）：① Track 1 `B2_HYBRID_PAFPN_RT` 在 DanceTrack `val25` 达 `60.271 ± 0.722 @ 19.14 FPS`（`3/3` 胜 `B1_HYBRID +1.573` 与 `B0_HYBRID +4.480`），但仅差 `0.13` 未过 `60.40 / +0.80` 门且 SportsMOT 因复活 `+18,413` FP 反降 `-0.821`；② Track 2 `B2_SAM2_OCC_ONLY` 虽恢复 `det_quality` 标尺（`0.783 / 0.954`）并在 SportsMOT 将 `AssA` 较剪影版拉回 `+2.110`，仍均弱于原 `B2_PAFPN_RT_Y2`（`-1.025 / -0.463`），正式封口 `B2_PAFPN_RT` 轻量线可见性监督探索；③ Track 3 已完成 `MOT17` 半切分（`2,657/2,659`）、官方零泄露 `bytetrack_ablation.pth.tar`（`26cb8d28...`）与 14 份 `PAFPN` 特征落盘，仅因 `Hybrid` 校准遇负面积 `NaN` 停机未评分。
- **立项 S32（[S32 任务书](a2a/S32_MOT17_CLOSURE_AND_SAM2MOT_FAST_SLOW_SOTA_TASK.md) · [S32 冻结协议](../manifests/protocols/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211.yaml) · [LATEST](a2a/LATEST.md)）：** 经用户批准双阶段并行推进：① Part 1 直接复用 S31 已落盘 `MOT17` 资产，禁跑 `Hybrid-OC`，仅用原版 `PolicyTracker` 完成 `MOT17-val-half` 零样本迁移与 3 种子域内官方评分；② Part 2 在隔离 `sam2` 环境部署官方 AAAI 2026 `TripleJoy/SAM2MOT`（`sam2.1_hiera_large.pt`，回退 `small`）于冻结 S26 `YOLOX-X` 检测，建立 `val25` 高分锚点并受控检验 D1（`SAM2MOT_PLUS_B2_REENTRY` vs `B1_REENTRY` 长缺口表观重连冲刺 70+ SOTA）与 D2（`FAST_SLOW_VIS_GATED_SAM2` vs 黑盒 `SMP_MARGIN_ONLY_CTRL` `<=15%` 帧可见性门控快慢协同），过门自动打包 `test35` ZIP（绝不自动上传）。预算硬顶 `<= 10.0h / 45.0 GPUh / 30.0 GiB`，物理 GPU `0/5` 永久禁用。
- **未执行 / 下一步：** 交由服务器执行 S32。

<!-- S32_RUNTIME_HANDOFF -->
## 2026-12-11 · S32 执行结果与独立审阅收口（`PARTIAL_PART1_COMPLETED_PART2_BLOCKED` · Part 1 `MOT17` 满贯达成 · Part 2 `TripleJoy/SAM2MOT` 上游无源码阻断）

- **工程与安全验收**：在 `tmux` 会话 `s32` 完成预检、Part 1 `MOT17` 全部 `14/14` 组计算与 Stage A2 检出阻断并导出 Stage E（总耗 **`0.266h / 1.028 GPUh / 1.731 GiB`**，`14` 次受保护启动仅使用物理 GPU `1,2,3,4,6,7` UUID，物理 GPU `0/5`、S26–S31 产物与 `310` 包原 MOT 主环境零变动；保留首次 `controls_v1` 前缀元数据 `KeyError` 失败尝试并完成 `controls_v2`）。
- **Part 1 `MOT17-val-half`（`7` 段 FRCNN / `2,659` 帧 · 纯 `PolicyTracker STRICT_HIGH_EMIT`，零 `Hybrid-OC`）**：
  - `B0_OCSORT_USEBYTE = 61.798 HOTA / 64.815 AssA / 268 IDSW`；`B0_KALMAN_MATCHED = 61.688 HOTA / 64.047 AssA / 301 IDSW`。
  - **干净域内 3 种子（`MOT17-train-half` 6 轮，`402` 帧尾段标定）**：`B1_PAFPN_RT_INDOMAIN = 62.322 ± 0.065` vs **`B2_PAFPN_RT_INDOMAIN = 62.713 ± 0.143 HOTA / 65.929 AssA / 72.740 IDF1 / 245.0 IDSW`**（**`3/3` 种子正增量 `+0.391 HOTA` `[+0.438, +0.273, +0.464]`、`+0.735 AssA`、`+0.494 IDF1`**，`6/7` 序列胜出，动态段 `MOT17-11 +1.759`）。
  - **校准迁移 3 种子（复用 S27 Dance 权重，`402` 帧尾段标定）**：`B1_TRANSFER = 62.497 ± 0.331` vs `B2_TRANSFER = 62.683 ± 0.559`（均值 **`+0.185 HOTA / +0.284 AssA`**，`2/3` 正 `[+0.671, -0.455, +0.340]`）。
  - **第 3 章三基准闭环总结（[three_benchmark_summary.csv](../reports/feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/three_benchmark_summary.csv)）**：`B2_PAFPN_RT_Y2` 在 DanceTrack（`+2.544`）、SportsMOT（`+1.404`）、MOT17（域内 `+0.391`）全部正增益且随运动/遮挡复杂度呈现清晰梯度。
- **Part 2 上游阻断（`BLOCKED_UNAVAILABLE_SAM2MOT_CODE`）**：已克隆 `TripleJoy/SAM2MOT`（`7bdae12`）至 `/media/imc/data/mot-data/third_party/SAM2MOT` 并下载官方 `sam2.1_hiera_large.pt`（`898,083,611 B`，SHA-256 `2647878d...`），实查确认仓库仅有 `README.md/LICENSE/assets`（**`0` 个 `.py` 文件**，`README.md` 标明 `Incoming: We will release our code soon`），按协议干净止步且不冒充官方结果，Part 2 全部 `5` 组记 `BLOCKED_NOT_RUN`，`test35` `NOT_TRIGGERED`。
- **独立审阅与下一步**：确定性核验 `PASS`（`1,008` 单元格零误差、`390` 工件字节/哈希全匹配）；[EXPERIMENT_AUDIT.md](../reports/feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/EXPERIMENT_AUDIT.md) = **`WARN`**（Part 1 `PASS`/ACCEPTED，Part 2 `BLOCKED_NOT_RUN`，`independent_reproduction: NOT_RUN`）；[CLAIMS_FROM_RESULTS.md](../reports/feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/CLAIMS_FROM_RESULTS.md) 建议第 3 章正式结题、研究端为 Part 2 在 D2 独立快慢协同 / 真正开源 `70+` 锚点 / 显式自研复现中择路另立 S33。原始目录 `/media/imc/data/mot-data/runs/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211`；未自动 `commit/push` 或上传。


<!-- S33_DESIGN_HANDOFF -->
## 2026-12-11 · S32 研究端复核、路线 B 真实代码/权重审计与 S33（`VG-FSCA` 独立快慢 Pareto + CVPR 2026 `FDTA` 70+ SOTA）立项

- **S32 复核结论**：确认 Part 1 `MOT17-val-half` 全部 `14/14` 组纯 `PolicyTracker` 验收通过（`B2_INDOMAIN 62.713 ± 0.143` vs `B1 62.322 ± 0.065`，`3/3` 全正 `+0.391 HOTA / +0.735 AssA / +0.494 IDF1`，`6/7` 序列胜出），第 3 章 DanceTrack / SportsMOT / MOT17 三基准单调梯度正式结题；确认 Part 2 `TripleJoy/SAM2MOT`（`7bdae12`）上游无 `.py` 代码阻断记录诚实规范，且官方 `sam2.1_hiera_large.pt`（`898,083,611 B`，SHA-256 `2647878d...`）已在隔离 `sam2` 环境就绪。
- **路线 B 上游真实代码与权重实查（直接调 GitHub / HuggingFace API）**：
  - 实查确认 **CVPR 2026 `Spongebobbbbbbbb/FDTA`（`arXiv:2512.02392`）** 具备完整 `.py` 源码（`train.py`、`submit_and_evaluate.py`、`models/fdta/`、`models/Spatial_Adapter/`、`models/runtime_tracker.py`、`models/ops/`）与 HF 官方权重（`checkpoints/DanceTrack.pth` `789,476,548 B`、`checkpoints/SportsMOT.pth` `789,508,422 B`），官方报 DanceTrack `71.7`（`train`）/ `74.4`（`train+val`）、SportsMOT `74.2`（`train`）；
  - 阅读 `submit_and_evaluate.py` 与 `models/runtime_tracker.py` 实锤：① 深度图**仅训练期使用，推理期零深度图依赖**；② 架构直接构建于 `MOTIP + R50-Deformable-DETR`；③ 推理器仍沿用 `object-max`（竞争次优强制变 `newborn`）、无门控特征写入及固定 `MISS_TOLERANCE=30`，与我方可见度门控记忆保洁与快慢冲突仲裁高度互补。
- **立项 S33（`DESIGN_READY_NOT_RUN`，[任务书](a2a/S33_VG_FSCA_FAST_SLOW_AND_FDTA_SOTA_TASK.md) · [冻结协议](../manifests/protocols/s33_vg_fsca_fast_slow_and_fdta_sota_20261211.yaml) · [LATEST](a2a/LATEST.md)）**：经用户批准采用 **A + B1 组合**，设计统一零训练 `VG-FSCA`（共享局部短窗口 `SAM 2.1 Large` 冲突仲裁器）双范式实验：① Part A 在 100% 本地资产 `B2_PAFPN_RT` 上构建 `A0 / A1(黑盒 margin) / A2(可见度+边际双门控)` 快慢 Pareto 前沿；② Part B1 接入 `FDTA` 并内置**强制零泄漏切分审计**（`val25 HOTA > 78.0` 即自动改以干净 `SportsMOT val45` 为未见验证集），在干净未见验证集对比 `B0_FDTA_ORIG / B1_HUNGARIAN_CTRL / B2_VG_HYGIENE / B3_VG_FSCA_SAM2L`，过门条件打包盲测 `test35` ZIP。物理 GPU `0/5` 永久排除，预算硬顶 `<= 10.0h / 45.0 GPUh / 30.0 GiB`。
- **限制与精确下一步**：S33 尚处于 `DESIGN_READY_NOT_RUN` 冻结设计态，未执行任何新 GPU 计算，未执行 `git commit/push`。待用户确认后提交并推送交由服务器执行。

<!-- S33_RUNTIME_HANDOFF -->
## 2026-12-12 · S33 执行结果与独立审阅收口（`COMPLETED_NEGATIVE_PRIMARY_GATES_NOT_MET / CLOSE_S33_POST_HOC_VG_FSCA_ROUTE`）

- **工程与安全验收**：在 `tmux` 会话 `s33` 自动推进完成 `Stage A0 -> A1 -> B -> C -> D(NOT_TRIGGERED) -> E`（总墙钟 `6.815312h`，`61` 次受保护 GPU 启动合计 `8.480607 GPUh`，额外存储 `7.257 GiB` 含隔离环境 `/media/imc/data/mot-data/envs/fdta`、`FDTA` 代码、权重与运行目录）。`61/61` 次受保护启动全部严格绑定物理 GPU `{1,2,3,4,6,7}` UUID，物理 GPU `0/5` 与原 `mot-det`（`310` 包）及历史 S26–S32 产物零变更；保留前期 `s33_a1_part_a_cal`、`r1`、`r2`（`calibration_overbudget_r2.json`）与 `r3` 四次校准失败/超额尝试记录。
- **Part A · 独立快慢 Pareto（DanceTrack `val25` 25 段 / `25,508` 帧，冻结 S27 `B2_PAFPN_RT seed73`）**：
  - `Stage A1` 冒烟门 (`dancetrack0004`) 通过：`A2 = 61.669719` vs `A0 = 61.379665`（`+0.290054` HOTA，`4.463 GiB`，6 卡预计 `0.055h`）。
  - 全量 `val25`：`A0_B2_PAFPN_RT_FAST = 60.246217 HOTA / 45.359015 AssA / 60.893389 IDF1 / 2109 IDSW @ 19.124 FPS / 0.755 GiB`；`A1_SMP_MARGIN_ONLY_CTRL = 60.120159 @ 12.734 FPS`（`val25 SAM2 24.224%`）；`A2_B2_VG_FSCA_SAM2L = 60.145807 @ 13.060 FPS / 4.463 GiB`（`val25 SAM2 22.754%`, `61` 次置换纠偏）。`A2` 虽略优于黑盒 `A1`（`+0.025648` 且更低触发率），但相对快基线 `A0` 净差 **`-0.100410 HOTA`** 且未守住 `<= 15%` 预算，条件 `5%/10%` Pareto 与 `test35` 均未触发（`pass_gate: false`）。
- **Part B1 · CVPR 2026 `Spongebobbbbbbbb/FDTA`（纯 RGB 无深度图推理）**：
  - **强制零泄漏切分审计**：官方 HF `DanceTrack.pth`（`789,476,548 B`, SHA-256 `8fed9a07...`, `start_epoch: 11, global_step: 111749`）在 `val25` 上得分 **`64.638019 HOTA / 55.763865 AssA / 75.275916 DetA / 69.837780 IDF1 / 2694 IDSW`**，处于 `[63.0, 74.5]` 干净区间（`CASE_1_CLEAN_DANCETRACK_VAL25 / CLEAN_TRAIN_ONLY`），并定量记录 `object_max_runnerup_competing_drops=3688`、`late_newborn_births=1475`、`post_gap_miss_tolerance_deletions=1377`。
  - **插件消融对比（`val25`）**：上游简单对照 `B1_FDTA_HUNGARIAN_CTRL` 达 **`64.918709 HOTA / 56.315762 AssA / 2531 IDSW @ 10.510 FPS`**（`+0.280690 HOTA, -163 IDSW` vs `B0`）；事后硬遮蔽与余弦重连 `B2_FDTA_VG_HYGIENE = 63.094282 HOTA / 3244 IDSW @ 10.406 FPS`（`-1.543737` vs `B0`）；`B3_FDTA_VG_FSCA_SAM2L = 63.012350 HOTA @ 6.818 FPS / 4.430 GiB`（`val25 SAM2 48.518%`, `288` 次纠偏）。两项主门均失败（`NO_PROMOTION`），`B3_CTRL` 与 `test35` `NOT_TRIGGERED`。
- **独立核验与两路审阅**：`report_verification.json = PASS`（`1,872/1,872` 单元格与原始 `pedestrian_detailed.csv` 一致，最大误差 `2.97e-06`，`175` 份独立条件回执 `gt_read=false`，`independent_reproduction=false`）；[`EXPERIMENT_AUDIT.md`](../reports/feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/EXPERIMENT_AUDIT.md) = **`WARN`**；[`CLAIMS_FROM_RESULTS.md`](../reports/feasibility/s33_vg_fsca_fast_slow_and_fdta_sota_20261211/CLAIMS_FROM_RESULTS.md) = **`PARTIALLY_SUPPORTED_PRIMARY_GATES_FAILED / NO_PROMOTION`**。
- **精确下一步**：**关闭 `S33` 事后 `VG-FSCA / VG-HYGIENE` 外挂路线（`CLOSE_S33_POST_HOC_VG_FSCA_ROUTE`）**，严禁对 `val25` 进行事后调参或重启同类微调；仅待用户审阅并在需要时显式发起 `git commit/push`。原始运行目录 `/media/imc/data/mot-data/runs/s33_vg_fsca_fast_slow_and_fdta_sota_20261211`。


<!-- THESIS_PAPER_CONVERGENCE_PACK -->
## 2026-12-12 · S33 研究端复核与硕士/小论文核心成果收敛归档（`docs/thesis_paper_pack/`）

- **S33 复核与止损收口**：确认 S33（`6.815h / 8.481 GPUh / 7.257 GiB`，`61/61` 启动排除物理 GPU `0/5`，`1,872/1,872` 单元零误差，`EXPERIMENT_AUDIT = WARN`）完成 Part A 与 Part B1 全量评测：① `FDTA` 官方 `DanceTrack.pth` 通过零泄漏切分审计（`val25 64.638 HOTA @ 10.43 FPS`，`CLEAN_TRAIN_ONLY`），与我方 `356K B2_PAFPN_RT (s73, 60.246 @ 19.12 FPS)` 形成极具说服力的同机跨范式效率对比（快 `1.83×`、`DetA +5.05`、`IDSW -585`）；② 两条事后免训练外挂均未过门（Part A `-0.100`，Part B1 `B2 -1.544 / B3 -1.626`，而内置 `B1 Hungarian` 零成本 `+0.281 / -163 IDSW`），揭示域内得分边际触发器跨分布 `2–4×` 漂移与 E2E 解码器硬掩码失配。按反陷入原则正式关闭 S33 事后外挂支线（`CLOSE_S33_POST_HOC_VG_FSCA_ROUTE`）。
- **论文收敛包落盘（[`docs/thesis_paper_pack/`](thesis_paper_pack/README.md)）**：单开独立目录系统汇总全部论文写作资产：
  - [README.md](thesis_paper_pack/README.md)：硕士 5 章蓝图、小论文定位与学术诚信边界；
  - [01_method_and_architecture.md](thesis_paper_pack/01_method_and_architecture.md)：逐行核对自 `scripts/s26_trackers.py` 的 `B2_PAFPN_RT` 精确结构、`+129` 参数对照证明与数学公式；
  - [02_master_metrics_and_tables.md](thesis_paper_pack/02_master_metrics_and_tables.md) & [tables_master.csv](thesis_paper_pack/tables_master.csv)：7 张可发表级主表/盲测表/消融表/7 范式表/分层表/机理表与机读全精度 CSV；
  - [03_figures_and_story_guide.md](thesis_paper_pack/03_figures_and_story_guide.md)：8 张核心插图蓝图（5 张本地可画 + 3 张需服务器定性渲染）；
  - [04_missing_gaps_and_server_supplement_list.md](thesis_paper_pack/04_missing_gaps_and_server_supplement_list.md)：P0/P1 仓库缺口补充清单；
  - [05_server_backup_specification.md](thesis_paper_pack/05_server_backup_specification.md)：S26–S34 核心资产二次冷备分包规范（必存核心包 + 可选大权重包 + 排除项 + 校验与 `rsync` 下载指引）。
- **立项 S34（`DESIGN_READY_NOT_RUN`，[S34 任务书](a2a/S34_THESIS_PAPER_SUPPLEMENT_AND_BACKUP_TASK.md) · [S34 冻结协议](../manifests/protocols/s34_thesis_paper_supplement_and_backup_20261212.yaml) · [LATEST](a2a/LATEST.md)）**：应用户要求同步冻结轻量补齐与二次备份任务（预计 `< 1.5h`，预算硬顶 `3.0h / 12.0 GPUh / 10.0 GiB`，物理 GPU `0/5` 禁用）：Part 1 补齐 `PAFPN_RT (train40, val25, s73)` `2×2` & $K \in \{1, 3, 5\}$ 消融、统一 `seed 13` `STRICT_HIGH_EMIT` 标定、`FLOPs/MACs` + `MOT17/SportsMOT` GPU 1 FPS/VRAM 及 6 张 300-DPI 论文高清图；Part 2 打包校验两份冷备压缩包。
- **限制与下一步**：本轮为纯研究端文档冻结（`DESIGN_READY_NOT_RUN`），未执行新 GPU 实验、未执行 `git commit/push`。待用户确认后提交推送，交由服务器执行 S34 并完成二次备份，随后再启动下一阶段跳出框架的 SOTA 探索。

<!-- S34_RUNTIME_HANDOFF -->
## 2026-12-12 · S34 执行完成、独立审计通过与论文收敛归档（`COMPLETED` · 审计 `PASS`）

- **工程与安全验收**：在物理 GPU `{1,2,3,4,6,7}` 完成 `Stage A → B → C → D → E` 全流程（墙钟 **`1.542h`** / **`4.827 GPUh`** / 新增磁盘 **`3.560 GiB`** 含双冷备包，均远低于 `3.0h / 12.0 GPUh / 10.0 GiB` 硬顶）。`13/13` 次 GPU 启动（`9` 正式 + `4` 保留早期修复尝试）零触碰物理 GPU `0/5` 且绑定 `PCI_BUS_ID` UUID；`mot-det` `310` 包零改动，S25 备份与 S26–S33 历史目录零覆写，未自动 `commit/push` 或上传 CodaBench。
- **Part 1A（`PAFPN_RT train40, val25, seed 73` `2×2` & $K\in\{1,3,5\}$ 消融）**：严格在 `train40[::8]` 上 `STRICT_HIGH_EMIT` 标定，官方 CPU TrackEval（`25,508` 帧，`gt_read=false`，`200` 帧前缀一致）：`B1_PAFPN_RT = 57.090533 HOTA / 40.754080 AssA` → `PAFPN_QMEM_ONLY_K0 = 57.483345 (+0.393)` → `PAFPN_MASK_ONLY_K3 = 59.127724 (+2.037)` → `B2_PAFPN_RT (K=3) = 60.246217 (+3.156)`（正向 DoD 协同 `+0.726 HOTA / +0.737 AssA`），且 `K=1 (58.182) < K=3 (60.246) > K=5 (58.899)` 呈清晰单峰。
- **Part 1B（零重训 `seed 13` `STRICT_HIGH_EMIT` 统一）**：加载 S26 冻存 `seed 13` 权重并以 `STRICT_HIGH_EMIT` 重标定，选出相同 `[0.4, 0.35, 0.3]` 并复现 `B1 = 56.937432`、`B2 = 59.472531`，统一后 3 种子均值仍为 `59.607 ± 0.583` vs `57.064 ± 0.115`（`+2.544 HOTA / +3.587 AssA`），彻底消除历史口径脚注。
- **Part 1C（精确 `FLOPs/MACs` 与 `MOT17 / SportsMOT` GPU 1 测速）**：`YOLOX-X (800×1440) = 790.27 GFLOPs`；`B2_PAFPN_RT` 关联头仅 `145.07 MFLOPs`（`+9.00 MFLOPs` vs `B1`，端到端占比 `0.0184%`，较 `B2_VIT_T40 225.63 GFLOPs` 低 `1,555×`，较 `MOTIP_V2 2.47 GFLOPs` 低 `17×`）；`FDTA = 907.99 GFLOPs`（`FlopCounterMode 897.69G + 解析 MSDeformAttn 5.95G + T=29 4.34G`）。GPU 1 `batch=1` 实测：`MOT17-11-FRCNN = 17.657 FPS`（含解码 `15.360 FPS`，`0.756 GiB`）；`SportsMOT v_00HRwkvvjtQ_c011 = 4.533 FPS`（含解码 `4.379 FPS`，`1.656 GiB`，因迁移检测器在 `conf=0.10` 输出 `94.6 框/帧`）。
- **Part 1D（6 张 300-DPI 论文插图）**：导出至 `docs/thesis_paper_pack/figures/`（总计 **`6.40 MB`** `<= 8.0 MB`），覆含 `7×7` 热力图对比、DanceTrack/MOT17 交叉保号定性对照、诚实失败边界、7 范式 Pareto 图与三基准单调梯度图。
- **Part 2（S26–S34 二次冷备打包与校验）**：在 `/media/imc/data/mot-data/backups/thesis_convergence_20261212/` 产出并完成 `tar -tzf` 与 `sha256sum -c` 双校验：`mot_thesis_s26_s33_core_must_keep_20261212.tar.gz`（`1.121 GiB`，1,508 文件，`7a01441238fb...`）与 `mot_thesis_s26_s33_aux_sota_weights_20261212.tar.gz`（`2.291 GiB`，5 文件，`fbe4fd4ee0eb...`），排除一切原图帧、大特征缓存、conda 环境与密钥。
- **独立审阅与精确下一步**：[`EXPERIMENT_AUDIT.md`](../reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/EXPERIMENT_AUDIT.md) = **`PASS`**（`0` CSV 误差、`13/13` GPU 合规、`independent_reproduction: NOT_RUN`）；[`CLAIMS_FROM_RESULTS.md`](../reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/CLAIMS_FROM_RESULTS.md) = **`SUPPORTED_WITH_EXPLICIT_SCOPE_BOUNDARIES`**。下一步等待用户审阅并按需通过 `rsync` 下载冷备包、手工 `commit/push` 与视情况补录 CodaBench `test35` 分项。


<!-- S35_DESIGN_READY -->
## 2026-12-12 · Phase 2 启动与 S35 `CA-BiSAM` 冻结立项（`DESIGN_READY_NOT_RUN`）

- **Phase 2 战略定调（跳出框级轻量框架，100% 开放许可冲刺 `75–82+` SOTA）**：在 Phase 1（S21–S34，`B2_PAFPN_RT` 三库收口 + 6 张论文高清图 + 二次冷备 `PASS`）完整封板后，研究端完成 2025–2026 DanceTrack `70–89+` 前沿调研与许可核实：① 明确排除需 Meta 人工审批的 Gated 权重（`SAM 3.1`、`DINOv3`），全链路锁定 **100% Apache 2.0 / MIT 开放可复现技术栈**（已落盘的 `sam2.1_hiera_large.pt` + S26 干净 `train40 YOLOX-X 800×1440` + Apache 2.0 `DINOv2`）；② 锚定 `SAM2MOT (75.5)` 与 `LiAM-SAM (79.55, pure SAM 2)` 仍未解决的两大物理瓶颈——**接触期因果记忆劫持/不可逆误换**与**模态掩码缩水致非模态框 `DetA` 塌缩**。
- **冻结交付物（`DESIGN_READY_NOT_RUN`，未执行任何新 GPU 实验）**：
  - [S35 任务书](a2a/S35_CA_BISAM_NATIVE_SAM21_MOT_TASK.md)
  - [S35 冻结协议](../manifests/protocols/s35_ca_bisam_native_sam21_mot_20261212.yaml)（`protocol_id: s35_ca_bisam_native_sam21_mot_20261212`, `version: 1`）
  - 更新 [LATEST.md](a2a/LATEST.md) 为 S35 当前任务入口（保留 S34 已完成交接记录）。
- **核心五臂受控设计（同冻结 S26 `train40 YOLOX-X` 检测输入，零 `val25` 调参）**：`S0_SAM2_NATIVE_BASE`（干净原生在线 `SAM 2.1 + TMS` 基线）→ `S1_CA_MEM_ONLINE`（M1：严格 0 延迟竞争感知分层记忆保洁）→ `S2_CA_BI_ISLAND`（M1+M2：`<= 45` 帧受控接触岛局部逆向掩码 + 排他可见掩码净化 `DINOv2` + 有状态记忆同步仲裁）→ `S3_RULE_CTRL`（零参数解析非模态框替换对照）→ `S3_CA_BI_AMODAL`（M1+M2+M3：轻量 `<50K` 残差学习型遮挡感知模态-非模态框对齐头）。
- **硬红线与精确下一步**：物理 GPU `0/5` 永久禁用，仅限固定 UUID `{1,2,3,4,6,7}`；硬顶 `<= 8.0h / 36.0 GPUh / 25.0 GiB`；经 `Stage A0 → A1 (dancetrack0020 冒烟) → B (motion_dev8 >= 66.0 闸门) → C (盲测 val25 25 段；在线门 >= 68.0 / 近在线门 >= 70.0) → D (过门条件打包 test35 ZIP，绝不自动上传) → E (双审计后停机)`。未执行 `git commit/push`，待用户确认并推送后交由服务器执行 S35。


<!-- S35_RUNTIME_HANDOFF -->
## 2026-12-12 · S35 `CA-BiSAM` Stage A0–B 执行、止损闸门与 Stage E 审计收口（`STOPPED_AT_STAGE_B_GATE`）

- **执行与合规**：按冻结协议 `s35_ca_bisam_native_sam21_mot_20261212`（`HEAD = 624c8ee`）完成 Stage A0 预检锁、Stage A1 单序列工程冒烟与 Stage B 标定及 `motion_dev8` 五臂受控消融；共消耗墙钟 **`2.002h`**（`<= 8.0h`）、卡时 **`5.967 GPUh`**（`<= 36.0 GPUh`）、新增数据盘 **`0.410 GiB`**（`<= 25.0 GiB`）。`90` 次受保护启动全部仅用物理 GPU `{1,2,3,4,6,7}` UUID，物理 GPU `0/5`、`mot-det` `310` 包、历史 S21–S34 产物及冷备包零改动；盲测 `val25` 与 `test35` 保持 100% 未执行（`SKIPPED`）。
- **Stage A0 / A1 验收（`PASS`）**：离线 staged 100% Apache 2.0 `dinov2_vitb14_reg`（`86,583,552` 参数）与 `sam2.1_hiera_large.pt`（SHA-256 锁定），锁定 `S26 train40/val25` 与 `S27 test35`（`detector_sha256: 72e3803d...`, `gt_read=false`）缓存；`dancetrack0020`（GPU 1）测得 `S0 = 48.589 HOTA @ 3.19 FPS (4.097 GiB)`、`S1 = 51.717 HOTA (>= 50.0 门槛) @ 2.73 FPS (4.421 GiB <= 18.0 GiB)`，投影 6 卡 `val25` 耗时 `0.433h <= 1.5h`，彻底消除 S30 崩盘。
- **Stage B 结果（`train40[::8]` 标定 · `motion_train32` 拟合 12,292 参数 M3 · `motion_dev8` 评估，8 段 / `7,565` 帧）**：
  - `S0_SAM2_NATIVE_BASE`：`49.841 HOTA / 69.802 DetA / 35.866 AssA / 49.673 IDF1 / 77.658 MOTA / 627 IDSW` @ `8.23 FPS / 4.09 GiB`；
  - `S1_CA_MEM_ONLINE`（M1）：`52.222 HOTA (+2.381) / 70.418 DetA / 39.027 AssA (+3.161) / 52.626 IDF1 / 909 IDSW`（`9.05%` 隔离写入，`340` 次 LOST 召回；但 `672/909 = 73.9%` 仍为 `after_gap` IDSW）；
  - `S2_CA_BI_ISLAND`（M1+M2）：`52.222 HOTA`（评估 `761` 岛后 `0` 置换，与 `S1` 等同，耗时与显存升至 `6.04 FPS / 8.27 GiB`）；
  - `S3_RULE_CTRL`：`52.908 HOTA / 72.040 DetA / 80.853 MOTA / 1,008 IDSW`；
  - `S3_CA_BI_AMODAL`（M1+M2+M3）：**`57.066 HOTA (+7.225 vs S0, +4.844 vs S1, +4.158 vs Rule) / 79.084 DetA / 41.334 AssA / 86.293 MOTA / 1,236 IDSW / FP 2,751 / FN 7,129`** @ `5.90 FPS / 8.28 GiB`。
- **止损与审阅**：因最佳臂 `57.066 < 66.0` 硬门槛，依 `on_fail: STOP_BEFORE_VAL25_AND_EXPORT_REPORT` 在 Stage B 洁净止损，导出完整报告包至 [`reports/feasibility/s35_ca_bisam_native_sam21_mot_20261212/`](../reports/feasibility/s35_ca_bisam_native_sam21_mot_20261212/README.md)，通过两路独立只读审阅（`EXPERIMENT_AUDIT = PASS`，`CLAIMS_FROM_RESULTS = PARTIALLY_SUPPORTED_STAGE_B_GATE_NOT_MET`），未自动 `commit/push`。下一步交研究端裁决是否针对 `AssA / M2 / LOST-newborn` 瓶颈发布 `S35-rev2` 修订任务。


<!-- S35_REV2_DESIGN_READY -->
## 2026-12-12 · S35 v1 研究端源码根因复盘与 S35-rev2 夜间终局修复轮立项（`DESIGN_READY_NOT_RUN` · `Round 2 / 2`）

- **S35 v1 复核结论（保留为不可变负门记录）**：核实 S35 v1（`2.002h / 5.967 GPUh / 0.410 GiB`，`EXPERIMENT_AUDIT = PASS`，`val25/test35` 零触碰）已确立一项核心正发现——**仅 `12,292` 参数的 `M3 AmodalRefinerMLP` 在互斥 `motion_train32` 拟合后将 `motion_dev8 DetA` 从 `70.418` 暴拉至 `79.084`（`+8.666 DetA / +8.512 MOTA / +4.844 HOTA`，完胜零参数 `S3_RULE_CTRL +7.045 DetA / +4.158 HOTA`，`8/8` 段胜，`dancetrack0024` 达 `89.16 HOTA / 97.70 MOTA`）**。
- **源码逐行取证锁定 4 项精确根因（`scripts/s35_engine.py`）**：
  1. `L1308 + L969`：检测漏检 `> 2` 帧即打入 `LOST` 且停止 `SAM 2.1` 传播，导致 3 帧遮挡即永久断轨（贡献 `73.9%` `after-gap IDSW`）；
  2. `L623 + L518`：`S1` 将远古高分槽伪装成 `t-2..t-6` 喂入空间记忆注意力破坏 2D 连续性，且 `cond_anchor` `t_pos` 无界除 `15`、`tau_det=0.65 / tau_reid=0.78` 过严（且 `cal5` 与 `dev8` 重叠 `dt0044`）；
  3. `L770 + L660`：`M2` 硬编码 `f_ij=1.0` 对角偏置且排除岛内 `LOST` 与新生号，导致 `0/761` 置换；
  4. 缺少严格在线 `S1_M3_ONLINE` 臂导致无法在同 M3 下对称剥离 M2 净效。
- **冻结 S35-rev2 夜间全自动闭环（`Round 2 of 2` 终局轮，`DESIGN_READY_NOT_RUN`）**：
  - [S35-rev2 任务书](a2a/S35_REV2_CA_BISAM_PERSISTENT_SAM21_TASK.md) · [S35-rev2 冻结协议](../manifests/protocols/s35_rev2_ca_bisam_persistent_sam21_20261212.yaml) · [LATEST](a2a/LATEST.md)。
  - 在 `scripts/s35r2_*.py` 落地上述 4 项修复（不覆写 S35 v1），采用零重叠 `cal6_motion_train32_step6` 标定与 6 臂对称矩阵（`S0 / S1 / S1_M3_ONLINE / S2 / S3_RULE_CTRL / S3_CA_BI_AMODAL`），预算硬顶 `<= 10.0h / 48.0 GPUh / 25.0 GiB`（物理 GPU `0/5` 禁碰，仅用 `{1,2,3,4,6,7}` UUID，100% 开放许可），按 `A0 (含 t_pos 单测) → A1 (dt0020 >= 56.0 & M2非零干预) → B (dev8 >= 66.0) → C (盲测 val25 25 段 6 臂 + 因果截断校验) → D (过门条件打包 test35 ZIP，绝不自动上传) → E (双审计后停机)` 夜间自动推进。未执行 `git commit/push`。


<!-- S35_REV2_RUNTIME_HANDOFF -->
## 2026-12-12 · S35-rev2 Stage A0 `t_pos` 等价单测与 Stage A1 止损收口（`STOPPED_AT_STAGE_A1_GATE`）

- **执行与合规**：严格新建 `scripts/s35r2_*.py`（`HEAD = 3b072af`），零覆写 S35 v1 与 S21–S34，零改动 `mot-det` 310 包；`11/11` 次受保护执行全部使用物理 GPU `1` 允许 UUID（物理 GPU `0/5` 排除）；总耗 **`0.855h`**（`<= 10.0h`）、**`0.789 GPUh`**（`<= 48.0 GPUh`）、新增非符号链接磁盘 **`0.005 GiB`**（`<= 25.0 GiB`）。
- **Stage A0 验收（`PASS`）**：GPU 1 上 `_batched_propagate_tracks` vs `sam.track_step` 在 `t=2..100`（`297` 对象步，含 `t=40..50` 遮挡缺口）实现 `pred_masks` 与 `obj_ptr` **`0.0`** 最大绝对误差（logit 误差 `<= 9.09e-7`）。
- **Stage A1 `dancetrack0020`（`2` 次工程修复收口 → `FAIL / STOP`）**：
  - `S0_SAM2_NATIVE_BASE`：`52.025 HOTA / 61.645 DetA / 44.403 AssA / 58.648 IDF1 / 66.962 MOTA / 194 IDSW` @ `2.76 FPS / 4.107 GiB`（相对 S35 v1 A1 `+3.436 HOTA / +4.925 AssA`, `76` 次持久重锁）；
  - `S1_CA_MEM_ONLINE`：`53.459 HOTA / 61.062 DetA / 47.318 AssA / 62.012 IDF1 / 65.049 MOTA / 357 IDSW` @ `2.58 FPS / 4.401 GiB`（相对 v1 `+1.742 HOTA / +2.621 AssA`, IDSW `910->357`）；
  - `S2_CA_BI_ISLAND`：`53.334 HOTA / 60.837 DetA / 47.280 AssA / 61.731 IDF1 / 317 IDSW` @ `1.73 FPS / 8.267 GiB`（评估 `89` 岛提交 `1 swap + 2 stitch = 3`，降 IDSW `357->317`）。
  - 因 `max(S0, S1) = 53.459 < 56.0`（无 M3 模态框 `DetA ~ 60.8–61.6` 物理上限所致），严守 `on_fail: STOP_AND_REPORT_DIAGNOSTIC` 在 Stage B/C/D 前停机。
- **报告与审阅**：已导出 [`reports/feasibility/s35_rev2_ca_bisam_persistent_sam21_20261212/`](../reports/feasibility/s35_rev2_ca_bisam_persistent_sam21_20261212/README.md)，通过双独立只读审阅（`EXPERIMENT_AUDIT = PASS`，`CLAIMS_FROM_RESULTS = PARTIALLY_SUPPORTED_STAGE_A1_GATE_NOT_MET`），未自动 `commit/push`。交由研究端按 `ROUND_2_OF_2` 纪律决定收口切换路线或显式修订接入 `S1_M3_ONLINE`。


<!-- S35_REV2B_DESIGN_READY -->
## 2026-12-12 · S35-rev2 复核与 S35-rev2b 夜间完整闭环修订立项（`DESIGN_READY_NOT_RUN` · `v3`）

- **S35-rev2 复核结论（保留不可变）**：Stage A0 `t_pos` 批传播等价单测 `PASS`（`297` 步 `0.0` mask/ptr 误差）；Stage A1 (`dt0020`, `0.855h / 0.789 GPUh`) 验证 Fix 1 (`S0 +3.44 HOTA / +4.93 AssA`)、Fix 2 (`S1 +1.74 HOTA / IDSW 910→357`) 与 Fix 3 (`M2 3` 次非零干预) 全部生效，仅因原协议把 `>= 56.0` 设在无 M3 模态框（`dt0020 DetA` 上限 `61.1`）上导致提前停机；同时从 `cases.jsonl` 与 `scripts/s35r2_engine.py L1654/L1702` 定位 `M2` 单边非双射换号删轨 Bug（`+120 FN`）。
- **冻结 S35-rev2b（用户批准选项 A，`DESIGN_READY_NOT_RUN`）**：[S35-rev2b 任务书](a2a/S35_REV2B_CA_BISAM_FULL_OVERNIGHT_TASK.md) · [S35-rev2b 冻结协议](../manifests/protocols/s35_rev2b_ca_bisam_full_overnight_20261212.yaml) · [LATEST](a2a/LATEST.md)。仅做 2 项外科修订（`M2` 闭合双射防删轨约束 + Stage A1 纳入 `S1_M3_ONLINE >= 58.0` 与模态 `>= 52.0`），保持 Stage B (`dev8 >= 66.0`) 与 Stage C (`val25 >= 68/70`) 硬门槛一字不动，硬顶 `9.0h / 45.0 GPUh / 25.0 GiB`（GPU `0/5` 禁碰，零覆写 S35 v1/rev2），未自动 `commit/push`。


<!-- S35_REV2B_RUNTIME_HANDOFF -->
## 2026-12-13 · S35-rev2b Stage A0–B 闭环执行与 `Round 2/2` 正式收口（`STOPPED_AT_STAGE_B_GATE`）

- **执行与合规**：按冻结协议 `s35_rev2b_ca_bisam_full_overnight_20261212`（`HEAD = e0fe181`）落地隔离脚本 `scripts/s35r2b_*.py`，`155/155` 次受保护执行仅使用物理 GPU `{1,2,3,4,6,7}`（`0/5` 零触碰），`mot-det` 310 包、`S21–S34`、`S35 v1` 及 `S35-rev2` 零改动；总耗 **`2.599h`**（`<= 9.0h`）、**`9.188 GPUh`**（`<= 45.0 GPUh`）、新增非符号链接磁盘 **`0.121 GiB`**（`<= 25.0 GiB`）。
- **Stage A0 / A1（均 `PASS`）**：
  - Stage A0：`t_pos` 297 步 `pred_masks`/`obj_ptr` 误差 `0.0`（logit `<= 9.09e-7`）与 `M2` 闭合双射 3 组单测全过；
  - Stage A1（`dancetrack0020`, GPU 1）：`S0 = 52.025`, `S1 = 53.459`, **`S1_M3_ONLINE = 61.195`** (`>= 58.0`), `S2 = 53.793`（`2 swap + 2 stitch = 4`, **`m2_deleted_surviving_tracks = 0`**），显存 `8.275 GiB`、投影 6 卡 `val25` `0.731h`。
- **Stage B（`cal6` 零重叠标定 + `motion_train32` 重训 M3 + `motion_dev8` 6 臂消融 → `FAIL / STOP`）**：
  - `S0_SAM2_NATIVE_BASE`：`56.443 HOTA / 71.289 DetA / 45.098 AssA / 59.029 IDF1 / 78.949 MOTA / 618 IDSW` @ `7.54 FPS / 4.061 GiB`；
  - `S1_CA_MEM_ONLINE`：`54.743 HOTA / 69.936 DetA / 43.138 AssA / 58.088 IDF1 / 75.727 MOTA / 1,822 IDSW` @ `7.40 FPS / 4.438 GiB`；
  - **`S1_M3_ONLINE`**：**`60.206 HOTA / 78.982 DetA / 46.048 AssA / 60.515 IDF1 / 85.775 MOTA / 2,515 IDSW`** @ `7.20 FPS / 4.437 GiB`（超过 `S0` `+3.763` 及 `T2_TH040 = 57.572` `+2.634`，但未达 `>= 66.0` 硬门槛）；
  - `S2_CA_BI_ISLAND`：`53.794 HOTA / 69.726 DetA / 41.795 AssA / 1,828 IDSW` @ `5.55 FPS / 8.284 GiB`（`11 swap + 30 stitch = 41`, `m2_deleted_surviving_tracks = 0`, 低于 `S1` `-0.948`）；
  - `S3_RULE_CTRL`：`54.746 HOTA` · `S3_CA_BI_AMODAL`：`59.094 HOTA / 78.625 DetA / 44.568 AssA / 2,502 IDSW`（低于 `S1_M3_ONLINE` `-1.112`）。
- **报告、双审阅与收口状态**：严格依 `on_fail: STOP_BEFORE_VAL25_AND_CLOSE_SAM21_YOLOX_ROUTE` 在 Stage B 停机，盲测 **`val25` 与 `test35` 100% 未执行**；导出 [`reports/feasibility/s35_rev2b_ca_bisam_full_overnight_20261212/`](../reports/feasibility/s35_rev2b_ca_bisam_full_overnight_20261212/README.md)，通过双独立只读审阅（`EXPERIMENT_AUDIT = PASS`，`CLAIMS_FROM_RESULTS = NEGATIVE_STAGE_B_GATE_CLOSE_SAM21_YOLOX_ROUTE`）；未自动 `commit/push` 或启动 S36。下一步：关闭 `SAM 2.1 + YOLOX-X` 支线，待用户审阅提交后转入新路线设计。


<!-- S36_DESIGN_READY -->
## 2026-12-13 · S35-rev2b 正式收口关闭启发式 `M1/M2` 与 S36 `Amodal-ST-SAM` 新主线冻结立项（`DESIGN_READY_NOT_RUN`）

- **S35-rev2b 研究端复核与路线收口（严格遵守 `ROUND_2_OF_2`）**：核实 S35-rev2b（`2.599h / 9.188 GPUh / 0.121 GiB`，`EXPERIMENT_AUDIT = PASS`，`val25/test35` 零触碰）确立两项正资产与两项负结论：① 干净持久 `S0` 在 `dev8` 较 v1 大涨 `+6.602 HOTA / +9.232 AssA`（仅 `618 IDSW`），在 `cal6` 上不加 `M3` 已达 `72.76 HOTA / 91.79 MOTA`；② 仅 `12K` 参数 `M3 AmodalRefinerMLP` 再次在 `8/8` 段全胜，提供 `+9.046 DetA / +10.048 MOTA / +5.463 HOTA`（`dt0024 = 91.69 HOTA / 98.36 MOTA`）；③ 启发式 `DINOv2` Re-ID（`M1`）与换号（`M2`）在同装束人群中严重误连（`IDSW 618→1,822`, `dt0033 -16.58 / -5.36`），故正式永久关闭启发式 `M1/M2` 支线。
- **冻结全新学习型主线 S36（`s36_amodal_sam2_st_idc_mot_20261213`, `Round 1 of 2`, `DESIGN_READY_NOT_RUN`）**：
  - [S36 任务书](a2a/S36_AMODAL_SAM2_ST_IDC_MOT_TASK.md) · [S36 冻结协议](../manifests/protocols/s36_amodal_sam2_st_idc_mot_20261213.yaml) · [LATEST](a2a/LATEST.md)。
  - 彻底弃用启发式 `DINOv2` 阈值，在未见 `DanceTrack val25`（25 段 / `25,508` 帧）上建立 6 臂受控矩阵：`A0_S0_PERSISTENT_SAM2` → `A1_S0_RULE_CTRL` → **`A2_S0_M3_ONLINE`（严格在线主力）** → `A3_KIN_LINK_CTRL`（零参数双向运动学连轨对照）→ **`A4_ST_IDC_LINK`（学习型 `~400K` 参数群体时空身份纠错滑窗 `W<=60f` 纯连轨）** → **`A5_ST_IDC_SPLIT_LINK`（重遮挡碰撞拆轨+学习重连）**。全部标定与训练严格限于 `train40`（零 `val25` 泄漏），硬顶 `<= 8.0h / 36.0 GPUh / 25.0 GiB`（物理 GPU `0/5` 禁碰，仅用 `{1,2,3,4,6,7}` UUID，100% Apache 2.0/MIT），过门条件打包盲测 `test35` ZIP（绝不自动上传），未自动 `commit/push`。


<!-- S36_RUNTIME_HANDOFF -->
## 2026-12-13 · S36 Stage A0–A1 未见 `val25` 在线验底（`A2 = 66.972 HOTA`, `STOPPED_AT_STAGE_A1_GATE`）

- **执行与合规**：按冻结协议 `s36_amodal_sam2_st_idc_mot_20261213`（`HEAD = 0c8294a`）编写独立脚本 `scripts/s36_*.py`（零启发式 `DINOv2`、零 Meta 受限权重），`27/27` 次受保护执行严格使用物理 GPU `{1,2,3,4,6,7}`（`0/5` 排除），`mot-det` 310 包与 `S21–S35` 零修改；总耗 **`0.686h`**（`<= 8.0h`）、**`2.429 GPUh`**（`<= 36.0 GPUh`）、新增磁盘 **`0.281 GiB`**（`<= 25.0 GiB`）。
- **Stage A0（`PASS`）**：GPU 1 上 `S0 t_pos` 297 步 `pred_masks`/`obj_ptr` 最大误差 `0.0`（logit `<= 9.09e-7`）；`STIDCNet` `478,338` 参数、合成 `260f -> 200f` 截断零误差、`max_lookahead = 60 <= 60`。
- **Stage A1（`train40` 缓存+M3 拟合 → 未见 `DanceTrack val25` 25 段 / `25,508` 帧实测，`seed=73`）**：
  - `A0_S0_PERSISTENT_SAM2`：`64.057 HOTA / 75.321 DetA / 54.694 AssA / 67.921 IDF1 / 83.645 MOTA / 1,025 IDSW` @ `12.14 FPS / 2.170 GiB`（`dt0004`）；
  - `A1_S0_RULE_CTRL`：`64.310 HOTA / 75.763 DetA / 54.797 AssA / 68.105 IDF1 / 84.417 MOTA / 1,102 IDSW` @ `12.12 FPS / 2.170 GiB`；
  - **`A2_S0_M3_ONLINE`**：**`66.972 HOTA / 79.447 DetA / 56.616 AssA / 68.863 IDF1 / 87.504 MOTA / 1,413 IDSW (937 HighOvl / 821 AfterGap)`** @ `11.93 FPS / 2.170 GiB`（`25/25` 序列全胜 `A0 +2.914` 与 `A1 +2.661`，领先 CVPR 2026 `FDTA 64.919 +2.053`、`B2 59.607 +7.365`，峰值显存 `<= 5.862 GiB`，3 臂 `200f` 因果截断误差均为 `0`）。
- **守规停机与审阅**：因 `66.972 < 68.0` 硬门槛，依 `on_fail: STOP_AND_REPORT_VAL25_ANCHOR` 在解锁 Stage B 前停机，Stage B/C/D 跳过且 `test35` 未运行；导出 [`reports/feasibility/s36_amodal_sam2_st_idc_mot_20261213/`](../reports/feasibility/s36_amodal_sam2_st_idc_mot_20261213/README.md)，通过两路独立只读审阅（`EXPERIMENT_AUDIT = PASS`，`CLAIMS_FROM_RESULTS = PARTIALLY_SUPPORTED_STAGE_A1_GATE_NOT_MET`），未自动 `commit/push` 或启 S37。已冻存 `train40` + `val25` `obj_ptr` 缓存待研究端决策是否签发修订解锁 Stage B→C `ST-IDC`。


<!-- S36_REV2_DESIGN_READY -->
## 2026-12-13 · S36 v1 复核突破与 S36-rev2 解锁 `ST-IDC` + `test35` 打包立项（`DESIGN_READY_NOT_RUN`）

- **S36 v1 复核结论（保留不可变）**：`0.686h / 2.429 GPUh`，`EXPERIMENT_AUDIT = PASS`。未见 `DanceTrack val25`（25 段 / `25,508` 帧）严格在线实测：`A0 = 64.057` → `A1 = 64.310` → **`A2_S0_M3_ONLINE = 66.972 HOTA / 79.447 DetA / 56.616 AssA / 87.504 MOTA`**（`25/25` 胜 `A0/A1`，超 CVPR 2026 `FDTA_HUNGARIAN = 64.919` `+2.053`、超 Phase 1 `B2 = 59.607` `+7.365` @ `11.93 FPS / 2.170 GiB`，`200f` 截断 `0` 误差）；CLEAR 确认 `821 / 1,413 (58.1%)` IDSW 为 `after-gap` 断轨。仅因原 Stage A1 门槛设 `68.0` 而暂停于 Stage B 前。
- **冻结 S36-rev2（`s36_rev2_st_idc_unlock_and_test35_20261213`, `version: 2`, `DESIGN_READY_NOT_RUN`）**：[S36-rev2 任务书](a2a/S36_REV2_ST_IDC_UNLOCK_AND_TEST35_TASK.md) · [S36-rev2 冻结协议](../manifests/protocols/s36_rev2_st_idc_unlock_and_test35_20261213.yaml) · [LATEST](a2a/LATEST.md)。只读复用 S36 v1 `cache/{train40,val25}` 与 `m3_train32/40.pt`（零覆写、零重复 `train40/val25` `SAM 2.1` 前向），直接执行 Stage B（`motion_train32 → dev8` 标定 + 全 `train40` 训 `478K` `ST-IDC`）→ Stage C（未见 `val25` 补齐 `A3/A4/A5` 6 臂总评与 `260f→200f` 因果截断校验）→ Stage D（打包 `A0`/`A2` 及条件打包胜出 `ST-IDC` 盲测 `test35` ZIP，绝不自动上传）→ Stage E（双审计停机），硬顶 `<= 4.5h / 20.0 GPUh / 15.0 GiB`（GPU `0/5` 禁碰），未自动 `commit/push`。


<!-- S36_REV2_RUNTIME_HANDOFF -->
## 2026-12-13 · S36-rev2 `ST-IDC` 6 臂 `val25` 收口与盲测 `test35` 打包完成（`A5 = 68.548 HOTA`, `COMPLETED_STAGE_C_AND_D_PASS`）

- **执行与合规**：按冻结协议 `s36_rev2_st_idc_unlock_and_test35_20261213`（`version: 2`, `HEAD = c41f2d1`）新建隔离脚本 `scripts/s36r2_*.py`，只读复用 S36 v1 `147` 项缓存/模型/轨迹（SHA-256 `0` 篡改，零重复 `train40/val25` `SAM 2.1` 前向）；`28/28` 次受保护执行仅用物理 GPU `{1,2,3,4,6,7}`（`0/5` 零触碰），保留两例修复轨迹（`c_prof_a3_kin_link_ctrl_r1` 修复 `s36_worker.py` `torch` 作用域与 `d_causal_a2_s0_m3_online_r1` 分离同口径 `24` 行跨管道浮点边界差异）；`mot-det` 310 包与 `S21–S36 v1` 零改动；总耗 **`1.441h`**（`<= 4.5h`）、**`2.058 GPUh`**（`<= 20.0 GPUh`）、新增磁盘 **`0.283 GiB`**（`<= 15.0 GiB`）。
- **Stage B（零碰 `val25`）**：`motion_train32` 训 `478,338` 参数 `STIDCNet`（`loss 0.3703 -> 0.0951`），`motion_dev8` 锁定 `A3=0.35 (62.349)`, `A4=0.40 (62.329)`, `A5=0.45 (62.371 vs A2 61.927)`；全 `train40` 终训 `STIDCNet`（`1,400` 窗，`loss 0.3755 -> 0.1169`）。
- **Stage C（未见 `DanceTrack val25` 25 段 / `25,508` 帧，`seed=73`）**：
  - `A0 = 64.057`, `A1 = 64.310`, `A2_S0_M3_ONLINE = 66.972`（全精严格对齐 S36 v1 `0.0` 误差）；
  - `A3_KIN_LINK_CTRL`（零参数运动学对照）：`68.533 HOTA / 79.188 DetA / 59.471 AssA / 71.790 IDF1 / 87.524 MOTA / 1,368 IDSW` @ `11.93 FPS / 2.170 GiB`；
  - `A4_ST_IDC_LINK`：`68.439 HOTA / 79.007 DetA / 59.436 AssA / 72.423 IDF1 / 87.523 MOTA / 1,358 IDSW` @ `11.88 FPS / 2.170 GiB`；
  - **`A5_ST_IDC_SPLIT_LINK`**：**`68.548 HOTA / 79.182 DetA / 59.501 AssA / 72.153 IDF1 / 87.519 MOTA / 1,380 IDSW`** @ `11.84 FPS / 2.170 GiB`（过 `>= 68.0`、`+0.80 HOTA / +1.50 AssA` vs `A2` 及 `> A3` 突破门；`260f->200f` 截断 `0` 误差、`max_lookahead = 60`）。其中 `+1.56` HOTA 跃升主要由 `W<=60f` 有界连轨驱动（`A5` vs `A3` HOTA `+0.015`，`IDF1 +0.364`，`A4 IDF1 +0.633`）。
- **Stage D（盲测 `test35` 打包，`gt_read=False`，未自动上传）**：已生成并核验 `A0_S0_PERSISTENT_SAM2_test35.zip`（`277,287` 行）、`A2_S0_M3_ONLINE_test35.zip`（`277,287` 行）与 **`A5_ST_IDC_SPLIT_LINK_test35.zip`**（`277,246` 行）于 `/media/imc/data/mot-data/submissions/s36_rev2/`（均过 `35/35` 序列、`38,551` 帧及 `dt0003` 同口径截断 `0` 误差）。
- **报告、双审阅与收口状态**：导出 [`reports/feasibility/s36_rev2_st_idc_unlock_and_test35_20261213/`](../reports/feasibility/s36_rev2_st_idc_unlock_and_test35_20261213/README.md)（`27/27` SHA-256 零误差、`0.0` 表格偏差），通过双独立只读审阅（`EXPERIMENT_AUDIT = PASS`，`CLAIMS_FROM_RESULTS = SUPPORTED_WITH_EXPLICIT_BOUNDARIES_AND_KINEMATIC_PARITY_NUANCE`，`independent_reproduction: NOT_RUN`）；未自动 `commit/push` 或启动 S37。下一步：待用户审阅确认提交推送，可选人工提交 `test35` ZIP 至 CodaBench。


<!-- S36_REV2_CODABENCH_TEST35_MILESTONE -->
## 2026-12-13 · S36-rev2 DanceTrack 官方 `test35` CodaBench 盲测完整五项指标归档（`A5 = 73.5 / A2 = 72.8 / A0 = 69.6`）

- **官方盲测回执（用户人工上传至 CodaBench `competitions/14885`，`2026-12-13 17:23–17:24`，`35` 段 / `38,551` 帧，零 GT 盲测）**：
  - `A0_S0_PERSISTENT_SAM2_test35.zip`（ID `1108782`, `sha256: 258f2583...`）：**`HOTA 69.6 | DetA 79.4 | AssA 61.2 | MOTA 88.6 | IDF1 73.5`**；
  - `A2_S0_M3_ONLINE_test35.zip`（ID `1108785`, `sha256: 9fc8cb21...`，严格在线 `0f`，`12,292` 参数 `M3`）：**`HOTA 72.8 (+3.2) | DetA 83.8 (+4.4) | AssA 63.4 (+2.2) | MOTA 91.7 (+3.1) | IDF1 74.3 (+0.8)`**；
  - `A5_ST_IDC_SPLIT_LINK_test35.zip`（ID `1108786`, `sha256: 30a323d6...`，近在线 `<=60f`）：**`HOTA 73.5 (+3.9 vs A0 / +0.7 vs A2) | DetA 83.6 | AssA 64.7 (+3.5 / +1.3) | MOTA 91.7 | IDF1 76.7 (+3.2 / +2.4)`**。
- **核心里程碑意义与诚实边界**：在**同冻结 `train40 YOLOX-X 800×1440` 检测底座 + 100% Apache 2.0 `SAM 2.1 Large`**、零 `val25/test35` 训练的干净口径下，Phase 2 相对 Phase 1 同底座 `B2_PAFPN_RT (61.80)` 净跃升 **`+11.7` HOTA**（`A2` 在线即 `+11.0`）；`A5` 在 `HOTA/DetA/AssA/MOTA` 四项全面超过 CVPR 2026 `FDTA (train-only 71.7 / 81.0 / 63.5 / 91.3)`，且 `A5` `AssA = 64.7` 已追平 `SAM2MOT (~64.5)`，剩余 `~2.0` 分差距主要来自检测底座上限（`DetA 83.6–83.8` vs `SAM2MOT Co-DINO-L ~88.5`）。保留 `CLAIMS_FROM_RESULTS.md` 边界：`A3` 未提交 CodaBench、`val25` 上 `A3` 解释了 `A5` 相对 `A2` 约 `99%` HOTA 增益而 `ST-IDC` 主要差异化在 `IDF1`；当前为单种子（`seed=73`）与单一基准。
- **里程碑文档**：[dancetrack_test35_s36_rev2_codabench_20261213.md](milestones/dancetrack_test35_s36_rev2_codabench_20261213.md)（历史 S36-rev2 报告包保持不可变；未执行 `git commit/push`）。下一步：待用户拍板 **S37** 方向（强开放检测器冲 `78–82+ test35` + 3 种子 & SportsMOT `val45` 跨库验证）。


<!-- S37_DESIGN_READY -->
## 2026-12-13 · S37 跨检测器普适冲顶（Apache 2.0 `D-FINE-X`）+ 3 种子 + `SportsMOT val45` 冻结立项（`DESIGN_READY_NOT_RUN`）

- **冻结交付物（经用户批准方案 A，`DESIGN_READY_NOT_RUN`，未执行任何新 GPU 运行或 `git commit/push`）**：
  - [S37 冻结协议](../manifests/protocols/s37_dfine_universal_amodal_sam_and_sportsmot_20261213.yaml)（`protocol_id: s37_dfine_universal_amodal_sam_and_sportsmot_20261213`, `version: 1`）
  - [S37 服务器任务书](a2a/S37_DFINE_UNIVERSAL_AMODAL_SAM_AND_SPORTSMOT_TASK.md)
  - 更新 [LATEST.md](a2a/LATEST.md) 为 S37 当前入口。
- **三大核心支柱（100% Apache 2.0/MIT 开放许可，零 Meta 受限权重、零启发式 `DINOv2`）**：
  1. **支柱 1（Stage B0）**：只读复用 S36 v1 `YOLOX-X + SAM 2.1` 缓存，零重复 SAM 2.1 前向补齐 `DanceTrack val25` 3 种子（`13, 37, 73`）`A0..A5`；
  2. **支柱 2（Stages A1 → C1 → D）**：新建隔离 `/media/imc/data/mot-data/envs/dfine` 环境（`mot-det` 310 包与 `sam2` 38 包零改动），引入 ICLR 2025 Spotlight Apache 2.0 **`ustc-community/dfine-xlarge-obj2coco`（59.3 AP）**，在未见 `motion_dev8` 上零样本 vs `motion_train32` 精调对决（保留 80 类预训练 `person` 头，含 1 次 `960×960` 回退），过门后跑 `DanceTrack val25` 6 臂 3 种子并条件打包盲测 `test35` 4 份 ZIP（`A0 / A2 / A3 / 最佳 ST-IDC`, `seed=73`）至 `/media/imc/data/mot-data/submissions/s37/`（绝不自动上传）；
  3. **支柱 3（Stage C2）**：在 **SportsMOT `val45`**（Overall / Basketball / Football / Volleyball，100% 竞赛规范干净 `Objects365+COCO -> SportsMOT train45` 精调）评测 7 臂（含零样本 DanceTrack `M3` 迁移与 3 种子域内 `M3 + ST-IDC`），检验对 Phase 1 排球俯拍负增益的彻底修复。
- **预算与安全**：物理 GPU `0/5` 禁碰，仅用 `{1,2,3,4,6,7}` UUID；硬顶 `<= 9.5h / 45.0 GPUh / 30.0 GiB`。待用户审阅确认提交推送后交由服务器端执行。


<!-- S37_RUNTIME_HANDOFF -->
## 2026-12-14 · S37 `YOLOX-X` 3 种子确认 + `D-FINE-X` 跨检测器门控 + `SportsMOT val45` 跨基准全闭环（`COMPLETED_PARTIAL_OR_MIXED_GATES` · 审计 `PASS`）

- **执行与合规**：按冻结协议 `s37_dfine_universal_amodal_sam_and_sportsmot_20261213`（`version: 1`, `HEAD = e9df8b1`）落地隔离脚本 `scripts/s37_*.py` 与隔离环境 `/media/imc/data/mot-data/envs/dfine`（`59` 包，`mot-det` `310` 包与 `sam2` `38` 包及 S21–S36-rev2 产物零改动，S36 v1 `147/147` 复用文件 SHA-256 零篡改）；`147/147` 守卫仅使用物理 GPU `{1,2,3,4,6,7}`（GPU `0/5` 零触碰，峰值显存 `6.068 GiB <= 22.0 GiB`），总耗 **`7.797h`**（`<= 9.5h`）、**`21.727 GPUh`**（`<= 45.0 GPUh`）、新增磁盘 **`7.634 GiB`**（`<= 30.0 GiB`）。完整披露工程修复（Stage B0 首轮特征对齐修复、Stage A1 D-FINE `bfloat16`/离线 `kernels`/`DfineCollator` 修复、Stage C2 AppleDouble `._*.jpg` 过滤及 `s37_st_idc.py` `link_tracklets_bounded` 同批 2-环死锁预防），全部 `15` 次失败尝试均完整保留于 `guards/` 与 `run_manifest.json`。
- **支柱 1（Stage B0，`DanceTrack val25` 3 种子 `{13, 37, 73}` `YOLOX-X` 确认）**：`seed 73` 与 S36-rev2 `val25` 六臂精确 `0.0` 差对齐；3 种子统计：`A0 = 64.057 ± 0.000`、`A1 = 64.310 ± 0.000`、**`A2_S0_M3_ONLINE = 66.970 ± 0.007`**（`79.447 DetA / 56.613 AssA / 87.501 MOTA`，`3/3` 种子与每种子 `25/25` 序列全胜 `A0/A1`）、`A3_KIN_LINK_CTRL = 68.525 ± 0.083 (59.464 AssA / 71.990 IDF1)`、`A4_ST_IDC_LINK = 68.371 ± 0.092 (72.294 IDF1 最高 / 1,354.0 IDSW 最低)`、`A5_ST_IDC_SPLIT_LINK = 68.435 ± 0.171`（保持真实边界：DanceTrack `YOLOX-X` 上 `A2->A3/A4/A5` 主要由 `W<=60f` 有界连轨驱动）。
- **支柱 2（Stage A1 `motion_dev8` 静态 `DetA` 对决 → 条件跳过 Stage C1 / D）**：`D0_YOLOX_TRAIN40 = 87.049033 (th=0.35)` vs `D1_DFINE_X_ZEROSHOT = 63.685874 (th=0.50)` vs `D2_DFINE_X_M32_FT_640 = 75.387232 (th=0.60)` vs `D2_DFINE_X_M32_FT_960 = 78.726636 (th=0.60)`（`delta = -8.322398 < +0.50`）。严格依 `on_fail` 跳过 Stage C1 与 Stage D（未触碰 `val25/test35` D-FINE 推理，未生成 `test35` ZIP，未自动上传）；科学边界限定为受限于 6 轮 `stride=2` `motion_train32` 预算，不对 `D-FINE-X` 在更长 MOT 训练下的上限作过度否定。
- **支柱 3（Stage C2，`SportsMOT val45` `45` 段 / `26,970` 帧 × 3 种子，纯净 `Objects365+COCO -> train45` `D-FINE-X` 微调）**：内部 `5` 序列 `holdout5` `DetA = 86.7990 >= 72.0` 锁定 `tau_det = 0.55`；未见 `val45` 全量官方评测通过全部 4 项晋级门——`SP_A0 = 72.203`、`SP_A1 = 72.782`、**零样本跨域迁移 `SP_A2_M3_ZERO_SHOT_DANCE = 77.081 (+4.878 vs A0, 45/45 全正)`**、**`SP_A2_M3_INDOMAIN = 77.316 ± 0.009 (+5.113 vs A0, 3/3 种子全正；排球 74.552 -> 80.177 [+5.624])`**、`SP_A3 = 78.069 ± 0.014`、**`SP_A4_ST_IDC_LINK = 78.630 ± 0.038 (72.693 AssA / 82.979 IDF1 / 604.7 IDSW, 3/3 种子在总体与篮球/足球/排球三类全超 A3 +0.560 HOTA / +1.032 AssA / +1.116 IDF1)`**、`SP_A5 = 78.571 ± 0.033 (篮球 80.677 最高)`；GPU 1 `v_00HRwkvvjtQ_c011` 实测 `7.17–7.57 FPS / 3.745 GiB`，`200f` 与 `260f->200f` 因果截断 `0` 误差（`max_lookahead = 60`）。
- **报告、双审阅与交接**：导出 [`reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/`](../reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/README.md)（`31/31` SHA-256 零误差、`10/10` CSV `0.000e+00` 偏差、`151/151` `gt_read=false`），通过双独立只读审阅（[`EXPERIMENT_AUDIT.md`](../reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/EXPERIMENT_AUDIT.md) = **`PASS`**，[`CLAIMS_FROM_RESULTS.md`](../reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/CLAIMS_FROM_RESULTS.md)，`independent_reproduction: NOT_RUN`）；未自动 `commit/push`、未自动上传 CodaBench、未启动 S38。下一步：待用户审阅确认提交推送并决策是否围绕全预算强检测器或论文收口规划后续工作。



<!-- S38_DESIGN_READY -->
## 2026-12-14 · S37 复核与 S38 原生 `SAM 2.1 TMS+CoI` 破局冲顶 + Phase 2 论文总装冷备冻结立项（`DESIGN_READY_NOT_RUN`）

- **S37 复核与源码诊断**：S37（`7.797h / 21.727 GPUh / 7.634 GiB`, `EXPERIMENT_AUDIT = PASS`）确立了 `DanceTrack YOLOX-X` 3 种子稳健性（`A2 = 66.970 ± 0.007`, `A3 = 68.525 ± 0.083`, `A4 IDF1 = 72.294`）以及 **`SportsMOT val45` 跨基准大满贯**（`SP_A2_ZERO_SHOT_DANCE = 77.081 [+4.878, 45/45 全胜]` 同时证明 `12K M3` 跨检测器 `YOLOX→D-FINE` 与跨库普适性；`SP_A2_INDOMAIN = 77.316 ± 0.009` 排球 `+5.624` 治愈 Phase 1 负增益；`SP_A4 = 78.630 ± 0.038` 3/3 种子全三类胜 `SP_A3 +0.560 HOTA / +1.032 AssA / +1.116 IDF1`）。进一步对比 S36-rev2 盲测 `test35`（`DetA 83.8 / MOTA 91.7` 已超 `SAM2MOT 80.3 / 89.2`，全差距仅在 `AssA 64.7 vs 71.3`）并审计 `scripts/s36_engine.py (L770–857)`，精准定位 `unmatched_det_frames > 2` 过早静音、`t_lost = 25` 过短、`tau_mem = 0.0` 无 `CoI` 记忆污染防护与缺质量重构四大瓶颈。
- **冻结 S38 整夜终局闭环（`s38_sam2_tms_coi_sota_and_phase2_closure_20261214`, `version: 1`, `Round 2 of 2`, `DESIGN_READY_NOT_RUN`）**：
  - [S38 冻结协议](../manifests/protocols/s38_sam2_tms_coi_sota_and_phase2_closure_20261214.yaml) · [S38 服务器任务书](a2a/S38_SAM2_TMS_COI_SOTA_AND_PHASE2_CLOSURE_TASK.md) · [LATEST](a2a/LATEST.md)。
  - 零检测重训、零 `DINOv2`、零环境改动：先在 `motion_dev8` 做 6 档 `S0_V2_TMS_COI` 加性消融，过门后推进至 `DanceTrack val25` 3 种子 + 条件打包盲测 `test35` 4 份 ZIP（`/media/imc/data/mot-data/submissions/s38/`，绝不自动上传）与 `SportsMOT val45` `S0_V2` 3 种子验证；并在 Stage P 必产出 4 张 300-DPI Phase 2 论文高清图（`fig7..fig10.png`）与 S35–S38 二次冷备校验包，硬顶 `<= 9.0h / 42.0 GPUh / 25.0 GiB`（GPU `0/5` 禁碰）。待用户审阅确认提交推送。


<!-- S38_RUNTIME_HANDOFF -->
## 2026-12-14 · S38 `SAM 2.1 TMS+CoI` 负门止损 + Phase 2 论文总装四图与冷备收官（`COMPLETED_PARTIAL_OR_NEGATIVE_GATES_WITH_CLOSURE` · 审计 `PASS`）

- **执行与合规**：按冻结协议 `s38_sam2_tms_coi_sota_and_phase2_closure_20261214`（`version: 1`, `HEAD = 1930173`, `Round 2 / 2`）落地隔离脚本 `scripts/s38_*.py`，三环境（`mot-det` `310` 包、`sam2` `38` 包、`dfine` `59` 包）及历史 `S21–S37` 零变更；`38/38` 守卫（`37 COMPLETED`, `1 FAILED` 首轮 `a0_unit_g1_r1` 已保留）仅使用物理 GPU `{1,2,3,4,6,7}`（GPU `0/5` 零触碰，峰值显存 `8.476 GiB <= 22.0 GiB`），总耗 **`0.716h`**（`<= 9.0h`）/ **`2.100 GPUh`**（`<= 42.0 GPUh`）/ **`1.180 GiB`** 新增磁盘（`<= 25.0 GiB`）。
- **Stage A0（`PASS`）**：GPU 1 `dancetrack0004` `297` 步（`1,176` 行）`V2_C0_REF` 与 S36 原生 `S0` 实现 **`0.0` ID/坐标/置信度误差**；`ST-IDC` 同批 2-环防护单测通过；本地只读确认 `SPORTSMOT_TEST_NOT_LOCAL`（无 `SportsMOT test`）。
- **Stage B（`motion_dev8` `7,565` 帧 6 档 `TMS+CoI` 加性消融 · 干净负结果）**：冻结 `S36 m3_train32.pt`（与 `dev8` 严格互斥）评分：`V2_C0_REF_M3 = 61.926651 HOTA / 48.253 AssA / 61.141 IDF1`（精确 `0.0` 差对齐 S36-rev2 锚点）→ `V2_C1_PERSIST60 = 60.943651 (-0.983, FN 降而 IDSW 升至 880)` → `V2_C2_COI_MEM = 56.864035 (-5.063, tau_mem=2.0 + tau_nu_mem=0.50 致 FIFO 记忆饥饿, AssA 降至 40.939)` → 最佳候选 **`V2_C3_SELF_COI = 61.019909`**（`1,218` 帧自跟踪挽救 `C2 +4.156 HOTA / +6.542 AssA` 并获全组最高 **`61.358 IDF1`**，但因叠加 `C1+C2` 回归仍低于 `C0 -0.907 HOTA`）→ `V2_C4_FULL_QR = 54.248261` / `V2_C5_STRICT_COI = 54.561281`（`mb_iou < 0.35` 对正常窄高人体过触发 `30,143`/`29,469` 次重提示，虽将 `DetA` 推至 `80.937`、`MOTA` 推至 `89.100`，却破坏时间一致性致 `AssA` 跌至 `36.518`）。严格按 `on_fail` 跳过 `Stage C1 / D / C2`（零 `val25/test35/val45` 泄露、未生成 `test35` ZIP、未自动上传）。
- **Stage P（必跑 Phase 2 论文总装与冷备 · `PASS`）**：从已验证 CSV/JSON 生成 4 张 300-DPI 高清图 [`fig7..fig10.png`](../docs/thesis_paper_pack/figures/)（总计 **`0.6923 MB <= 8.0 MB`**），并生成校验 `/media/imc/data/mot-data/backups/phase2_closure_20261214/mot_thesis_s35_s38_phase2_core_20261214.tar.gz`（**`570` 文件 / `925.69 MiB`**，`tar -tzf = 570`、`LC_ALL=C sha256sum -c OK`，零原图、零特征缓存、零环境目录、零 `local/` 密钥）。
- **报告、双审阅与收口**：导出 [`reports/feasibility/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/`](../reports/feasibility/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/README.md)（`36/36` `artifacts.json` SHA-256 零误差、`12/12` Stage B 指标 `0.0` 偏差），通过两路独立只读审阅（[`EXPERIMENT_AUDIT.md`](../reports/feasibility/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/EXPERIMENT_AUDIT.md) = **`PASS`**，[`CLAIMS_FROM_RESULTS.md`](../reports/feasibility/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/CLAIMS_FROM_RESULTS.md)，`independent_reproduction: NOT_RUN`）；S36-rev2（`test35 73.5 / 72.8`）与 S37（`SportsMOT val45 78.630`）保持 Phase 2 权威结果；未自动 `commit/push` 或启动 S39。



<!-- PHASE2_THESIS_PACK_CLOSURE -->
## 2026-12-14 · Phase 1 + Phase 2 论文总装包整合与 `fig7_v2 / fig8_v2` 口径修正收官（本地零 GPU）

- **视觉核查与后校验修正**：核查 S38 Stage P 生成的 4 张 300-DPI 图，发现原 `fig7_phase1_vs_phase2_frontier.png` 右图给 Phase 1 `B2` 填充了未核实的 `test35 DetA/AssA` 柱子（仅 `HOTA=61.80` 为官方已回传值）。为保持 S38 原始审计文件不可变，新增本地修正脚本 [`scripts/s38p_fix_figures_local.py`](../scripts/s38p_fix_figures_local.py) 导出 [`fig7_phase1_vs_phase2_frontier_v2.png`](thesis_paper_pack/figures/fig7_phase1_vs_phase2_frontier_v2.png)（明确标注 `B2` 与 `SAM2MOT` 分项 `not verified`、文献值斜纹区分）与 [`fig8_amodal_m3_cross_domain_ablation_v2.png`](thesis_paper_pack/figures/fig8_amodal_m3_cross_domain_ablation_v2.png)（优化标签防遮挡并补标零样本 `+4.88`），并生成 `figures_v2_manifest.json` 哈希清单。
- **论文总装包全面升级（`docs/thesis_paper_pack/`）**：更新 [`README.md`](thesis_paper_pack/README.md)（6 章优硕完整框架 + 两篇小论文定位）、[`02_master_metrics_and_tables.md`](thesis_paper_pack/02_master_metrics_and_tables.md)（新增表 8–11 完整收纳 Phase 2 DanceTrack 3 种子/盲测 `test35` 五项、SportsMOT `val45` 3 种子四分层与零样本 `M3`、S35/S37/S38 机理边界及双范式全景对比）、[`03_figures_and_story_guide.md`](thesis_paper_pack/03_figures_and_story_guide.md)（全 10 张已落地高清图清单与图注）及 [`05_server_backup_specification.md`](thesis_paper_pack/05_server_backup_specification.md)（补入 Phase 2 `925.69 MiB` 冷备包与 Phase 1+2 一键 `rsync` 下载校验命令）。
- **状态**：全部 Phase 1 + Phase 2 实验、冷备与论文总装包已圆满闭环；保留可审阅工作树，未执行自动 `git commit/push`。下一步：待用户确认后提交推送，即可开始本地拉取冷备与论文正文撰写。


<!-- S39_DESIGN_READY -->
## 2026-12-14 · S39 `SAM 3.1 Object Multiplex` + 即插即用 `12K M3` & `ST-IDC` 跨代基础模型扩展立项（`DESIGN_READY_NOT_RUN`）

- **冻结交付物（用户已获批 `SAM 3.1` 权重，`DESIGN_READY_NOT_RUN`，未执行任何新 GPU 运行或自动 `git commit/push`）**：
  - [S39 冻结协议](../manifests/protocols/s39_sam31_multiplex_amodal_m3_dancetrack_20261214.yaml)（`protocol_id: s39_sam31_multiplex_amodal_m3_dancetrack_20261214`, `version: 1`）
  - [S39 服务器任务书](a2a/S39_SAM31_MULTIPLEX_AMODAL_M3_DANCETRACK_TASK.md)
  - 更新 [LATEST.md](a2a/LATEST.md) 为 S39 当前入口（保留 Phase 1 + Phase 2A Apache 2.0 封板成果 100% 独立不可变）。
- **核心设计**：新建隔离环境 `/media/imc/data/mot-data/envs/sam31` 与 `third_party/sam3`（`mot-det 310 / sam2 38 / dfine 59` 零改动），接入 `sam3.1_multiplex.pt`（严禁写 Token 至 Git/日志）；经 GPU 1 `dancetrack0004` 显存/速度/精度冒烟后，在 DanceTrack `val25` 评 7 臂 × 3 种子（含**零样本跨代迁移 `SAM 2.1 -> SAM 3.1` `12K M3`** 与域内 3 种子 `M3 + ST-IDC`），过门条件打包 4 份盲测 `test35` ZIP 至 `/media/imc/data/mot-data/submissions/s39/`（绝不自动上传），硬顶 `<= 9.5h / 45.0 GPUh / 25.0 GiB`（GPU `0/5` 禁碰）。待用户审阅确认提交推送。


<!-- S39_RUNTIME_HANDOFF -->
## 2026-12-14 · S39 `SAM 3.1 Object Multiplex` Stage A0/A1 执行与止损诊断（`STOPPED_AT_STAGE_A1_DIAGNOSTIC` · 审计 `PASS`）

- **执行与合规**：同步 `HEAD = f09771c`，构建隔离环境 `/media/imc/data/mot-data/envs/sam31`（`70` 包、`torch 2.10.0+cu128`）与 `/media/imc/data/mot-data/third_party/sam3`（`e5c4f025`），锁定用户上传 `sam3.1_multiplex.pt`（`3,502,755,717` 字节，`sha256: 0567debe...`，`Meta_SAM_License_User_Approved_Gated_Weights`）；三环境（`mot-det 310 / sam2 38 / dfine 59`）与 `S21–S38` 零变更、`0` Token 泄露；`5/5` 守卫仅使用物理 GPU `1`（GPU `0/5` 零触碰；3 个早期失败试跑已完整保留），总耗 **`0.118h` / `0.121 GPUh` / `7.408 GiB`**（含 `envs/sam31` `7.276 GiB`、`third_party/sam3` `0.128 GiB`、`RUN` `0.004 GiB`）。
- **Stage A0（`PASS`）**：解决 upstream `init_state(offload_state_to_cpu)` 与 `max_frame_num_to_track` 边界及 Ada `sm89` 显存适配（`use_fa3=False`, `max_num_objects=128`, `batched_grounding_batch_size=4`, `postprocess_batch_size=4`）后，GPU 1 `dancetrack0004` `30` 帧单测提取 **`109/109` 真实 256d `obj_ptr`**（`0` 零填充）与 `22` 维 M3 特征（全有限），`ST-IDC` 同批 2-环单测通过。
- **Stage A1（GPU 1 `dancetrack0004` `1,203` 帧 · `GATE_FAIL -> 严格停机`）**：`peak_vram_gib = 21.622 <= 22.0`（PASS）、`4.303 FPS` 推算 6 卡 `train40+val25 = 0.724h <= 4.0`（PASS），`4,854/4,854` 真实 256d `obj_ptr` 提取、零 NaN；但 `M31_A0_NATIVE_SAM31` 得 `59.504 HOTA (75.667 DetA / 46.960 AssA / 63.072 IDF1 / 82.338 MOTA / 22 IDSW / 528 FP / 260 FN)` 未过 `>= 62.0` 门槛（核对 `S36-rev2 A0 dt0004 = 57.997`，`M31_A0` 实际 `+1.507 HOTA / +4.048 AssA`，主因开放词 `"person"` 检出 `4,854` vs `4,586` GT 框致 `FP = 528`）。严格按 `on_fail: STOP_AFTER_A1_AND_EXPORT_DIAGNOSTIC_REPORT` 跳过 `Stage B/C/D`（零 `val25` 其余 24 段或 `test35` 触碰）。
- **只读 CPU 缓存诊断（单段可行性信号，不替代门控结论）**：零额外耗卡评估 `M31_A2_M3_ZERO_SHOT_SAM2 = 61.279 HOTA (79.404 DetA / 47.369 AssA / 87.048 MOTA)`，较 `A0` **`+1.775 HOTA / +3.737 DetA`（`FP 528->420, FN 260->152`）**，胜于 `M31_A1_RULE_CTRL = 59.754`。
- **导出与双审阅**：完成 [`reports/feasibility/s39_sam31_multiplex_amodal_m3_dancetrack_20261214/`](../reports/feasibility/s39_sam31_multiplex_amodal_m3_dancetrack_20261214/README.md)（`19/19` `artifacts.json` SHA-256 零误差），通过双独立只读审阅（[`EXPERIMENT_AUDIT.md`](../reports/feasibility/s39_sam31_multiplex_amodal_m3_dancetrack_20261214/EXPERIMENT_AUDIT.md) = **`PASS`**，[`CLAIMS_FROM_RESULTS.md`](../reports/feasibility/s39_sam31_multiplex_amodal_m3_dancetrack_20261214/CLAIMS_FROM_RESULTS.md)，`independent_reproduction: NOT_RUN`）；保留可审阅工作树，未自动 `commit/push`。下一步：由研究端决定是否修改协议门控与 FP 抑制/密集显存测试以启动 `S39-rev2 (Round 2 / 2)`。


## 2026-12-14：S39-rev2（`Round 2 / 2`）`SAM 3.1 Object Multiplex` 校准与全库 `val25/test35` 方案冻结立项（`DESIGN_READY_NOT_RUN`）

### 已完成（仅研究端立项与协议冻结，尚未在服务器执行）

- 结合 S39 v1（`HEAD = 9f14b32`, `AUDIT = PASS`）在 `dancetrack0004` 上的实测与止损诊断（`M31_A0 = 59.504` 已超 S36 `A0 = 57.997` `+1.507 HOTA / +4.048 AssA`，零样本 `SAM 2.1 M3` 直接推至 `61.279 [+1.775]`，真实 `256` 维 `obj_ptr` `4,854/4,854` 提取；仅因单视频 `62.0` 门偏高、开放词 `"person"` `FP=528` 与 `batch=4` 占 `21.622 GiB` 触发止损），起草并冻结 **S39-rev2** 协议 [`manifests/protocols/s39_rev2_sam31_multiplex_val25_and_test35_20261214.yaml`](../manifests/protocols/s39_rev2_sam31_multiplex_val25_and_test35_20261214.yaml)（`version: 2`, `Round 2 of 2`）与任务书 [`docs/a2a/S39_REV2_SAM31_MULTIPLEX_VAL25_AND_TEST35_TASK.md`](a2a/S39_REV2_SAM31_MULTIPLEX_VAL25_AND_TEST35_TASK.md)。
- 明确两项定向修订：1）将 `batched_grounding_batch_size` / `postprocess_batch_size` 降至 `2`（`>21.0 GiB` 自动回退 `1`）并在 GPU 1 用 `train40` 最密集序列做显存压测；2）在 `motion_dev8`（零碰 `val25`）上 6 卡扫描 `default_output_prob_thresh in {0.50, 0.60, 0.70}`，以 `>= S36_A0_dev8 + 1.00 (57.827)` 过门后顺序执行 `train40` 3 种子训练、未见 `val25` 7 臂 × 3 种子评测、条件打包 4 份盲测 `test35` ZIP（绝不自动上传）及 Stage E 双独立只读审计。
- 更新 `docs/a2a/LATEST.md` 为当前任务入口；严格保持 GPU `0/5` 禁碰、四环境（`mot-det 310 / sam2 38 / dfine 59 / sam31 70`）及 `S21–S39 v1` 不可变。

### 限制与下一步

- 本次仅完成协议与任务书冻结（`DESIGN_READY_NOT_RUN`），尚未在服务器运行、尚未产生新实验指标、未执行 `git commit/push`。
- 下一步：待用户确认后提交推送，交由服务器端新建隔离脚本 `scripts/s39r2_*.py` 执行 S39-rev2 至 Stage E 停机。


<!-- S39_REV2_RUNTIME_HANDOFF -->
## 2026-12-15 · S39-rev2（`Round 2 / 2`）`SAM 3.1 Object Multiplex` 密集显存与 `motion_dev8` 阈值校准止损收官（`STOPPED_AT_STAGE_A1_DIAGNOSTIC` · 审计 `PASS_WITH_DISCLOSURES`）

- **执行与合规**：按冻结协议 [`s39_rev2_sam31_multiplex_val25_and_test35_20261214.yaml`](../manifests/protocols/s39_rev2_sam31_multiplex_val25_and_test35_20261214.yaml)（`version: 2`, `HEAD = f8b9a50`, `Round 2 of 2`）新建完全隔离脚本 `scripts/s39r2_*.py`；四环境（`mot-det 310 / sam2 38 / dfine 59 / sam31 70`）、`third_party/sam3 (e5c4f025)` 与历史 `S21–S39 v1` 100% 不可变，`0` Token 泄露；`35/35` 守卫仅使用物理 GPU `{1,2,3,4,6,7}`（GPU `0/5` 零触碰），总耗 **`2.776h`**（`9995.31s <= 9.5h`）/ **`5.490 GPUh`**（`<= 45.0`）/ **`0.215 GiB`** 新增磁盘（`<= 25.0`）。
- **工程诊断与无损修复（均保留失败日志且零改 `third_party/sam3`）**：
  1. **密集显存 OOM 修复**：定位上游 `video_tracking_multiplex.py:1427` 笔误导致 `offload_output_to_cpu_for_eval=True` 未能将复用后历史帧退回 CPU、且重条件化向 `output_dict_per_obj` 持续堆积张量；在 `scripts/s39r2_sam31_engine.py` 合入无损 `t - 10` 滑动窗口 + 每百帧清扫 CPU offload（`dancetrack0004` 200 帧实测与原版 `789/789` 行精确等价）并在 `scripts/s39r2_worker.py` 启用 `expandable_segments:True`，将 40 人并发 `dancetrack0020 (bs=2)` 峰值显存从 OOM 降至 **`12.285 GiB`**、1203 帧 `dancetrack0044` 降至 **`14.098–14.101 GiB`**（`<= 22.0`）。
  2. **移除前 `obj_ptr` 捕获与空桶重重置保护**：分别解决 Step 4 `_tracker_remove_objects` 提前删映射造成的极少数（`<0.05%`）`obj_ptr` 漏采与上游 `video_tracking_multiplex_demo.py:2571` 空桶 `_reset_tracking_results` 误重置崩溃，实现 Stage A1 全 `24` 次 `dev8` 推理 **`293,173 / 293,173` 真实 256 维 `obj_ptr`（`0` 零填充）** 与 `0` NaN。
- **Stage A0 & Stage A1 实测结果（零 `val25/test35` 泄露）**：
  - 硬件与速度门全过：密集压测 **`12.285 GiB <= 22.0`**、6 卡 `train40+val25` 投影 **`1.357h <= 4.0h`**；
  - `motion_dev8`（`8` 段 / `7,565` 帧）三阈值官方 TrackEval + CLEAR 扫描：
    - `th=0.50`：`M31_A0 = 31.870565`（`51,838 FP / 31,613 FN / 2,217 IDSW`）→ `M31_A2_ZS = 35.395747`（**`+3.525183` HOTA / `+6.264 DetA` / `-8,570 FP & FN`**）；
    - `th=0.60`：`M31_A0 = 30.715042`（`53,990 FP / 32,850 FN / 2,352 IDSW`）→ `M31_A2_ZS = 33.989361`（**`+3.274319` HOTA**）；
    - **胜出 `th=0.70`**：`M31_A0 = 31.992519`（`36.518 DetA / 28.484 AssA / 31.850 IDF1 / 1.496 MOTA / 2,043 IDSW / 43,177 FP / 34,666 FN`）→ **`M31_A2_ZS = 35.061350`**（**`+3.068832` HOTA / `+5.395 DetA` / `-6,866 FP & FN`**）。
  - 机理对照：稀疏 `dancetrack0024`（6 人）达 `86.769 -> 91.420 HOTA`，而拥挤重遮挡 `dt0044/53/20` 因开放词 `"person"` + `recondition_every_nth_frame=16` 大量新生重复/半遮挡碎框，分别跌至 `21.259 / 18.465 / 23.526 HOTA`。因 `31.993 < 57.827`（较 `S36_A0_dev8 = 56.827` 低 **`-24.834`**），严格执行 `on_fail: STOP_AFTER_A1_AND_EXPORT_DIAGNOSTIC_REPORT` 跳过 `Stage B/C/D`，`val25` 与 `test35` 零触碰、零 ZIP 生成或自动上传。
- **报告、双独立审阅与交接**：导出 [`reports/feasibility/s39_rev2_sam31_multiplex_amodal_m3_val25_test35_20261214/`](../reports/feasibility/s39_rev2_sam31_multiplex_amodal_m3_val25_test35_20261214/README.md)（`25/25` `artifacts.json` SHA-256 零误差、`0.000e+00` CSV 偏差），通过双独立只读审阅（[`EXPERIMENT_AUDIT.md`](../reports/feasibility/s39_rev2_sam31_multiplex_amodal_m3_val25_test35_20261214/EXPERIMENT_AUDIT.md) = **`PASS_WITH_DISCLOSURES`**，[`CLAIMS_FROM_RESULTS.md`](../reports/feasibility/s39_rev2_sam31_multiplex_amodal_m3_val25_test35_20261214/CLAIMS_FROM_RESULTS.md)，`independent_reproduction: NOT_RUN`）；未自动 `commit/push`。
- **精确下一步**：由用户审阅本次报告与 `git status` 并决定是否提交推送；研究侧按 `Round 2 of 2` 收官边界停止开放词 `"person"` `SAM 3.1` 扩训，保持 Phase 1（`61.80`）+ Phase 2A（Apache 2.0 `SAM 2.1 + 12K M3 + ST-IDC`, DanceTrack `test35 = 73.5`, SportsMOT `val45 = 78.63`）为论文主力贡献，并将 S39/S39-rev2 作为“基础模型尺度扩展与 `12K M3` 零样本跨代泛化边界”实证材料收归论文。

## 2026-12-15：S39-rev2 审阅收口与 `docs/thesis_paper_pack/` 全课题（S21–S39-rev2）统一归档

### 已完成

- 拉取并核验服务器端 **S39-rev2** 完整归档（commit `6bf68d7`，`STOPPED_AT_STAGE_A1_DIAGNOSTIC`，审计 `PASS_WITH_DISCLOSURES`）：
  - 密集压测 `dancetrack0020`（40 人并发、`max_obj=68`）经无损旧帧 CPU 卸载后峰值显存 **`12.285 GiB`**（`motion_dev8` 最高 `14.101 GiB`），`293,173/293,173`（100%）真实 256 维 `obj_ptr` 提取，`0` 非有限事件；
  - `motion_dev8` 开放词 `text_prompt="person"` 三阈值校准胜出 `th=0.70`（`M31_A0 = 31.993` vs 锚点 `S36_A0_dev8 = 56.827` / 门控 `57.827`），触发 `Stage A1` 止损并干净跳过 Stage B/C/D（零 `val25/test35` 泄露）；揭示稀疏（`dt0024 86.77 -> 91.42`）vs 密集（`43K–54K FP`）的结构性边界，同时验证冻结 `SAM 2.1` `12K M3` 跨基础模型零样本迁移 **`24/24`（100%）全正增益**（`+3.069 ~ +3.525 HOTA`）。
- 将 S39 / S39-rev2 作为 **Phase 2B 基础模型扩展与迁移边界** 同步合入 `docs/thesis_paper_pack/README.md` 与 `docs/thesis_paper_pack/02_master_metrics_and_tables.md`（新增 **表 12**，透明披露 Meta 许可、`hotstart_delay=15` 及仅测开放词提示的范围边界），保持 Phase 1（`B2_PAFPN_RT`）与 Phase 2A（100% Apache 2.0 `SAM 2.1`）主线 100% 封板不可变。

### 限制与下一步

- 按 `Round 2 of 2` 边界正式终止开放词 `SAM 3.1` 扩展，不再执行额外调参或 GPU 任务；当前工作树保留待用户审阅，未自动 `git commit/push`。
- 下一步：待用户确认后提交推送本地论文包更新，正式进入硕士学位论文与小论文成稿阶段。

## 2026-12-15 · 硕士论文研究量、方法创新性与 ICML 2027 投稿准备度审阅

本次为研究审阅，基于 `1f74332`，未启动实验、修改历史报告或提交测试。现有成果足以支撑以遮挡下的表征与定位为主线的硕士论文写作。尚无完整学位论文、院系细则及匿名投稿稿件可评。按 [ICML 2027 评审指南](https://icml.cc/Conferences/2027/ReviewerInstructions)，目前最主要的风险是方法差异和收益归因。

### 核查范围和结果

- 从 S27、S30 v2、S32 的 aggregate 和 per-sequence 导出按条件核查种子及覆盖。B2 对 B1 的三种子平均 HOTA 增量在 DanceTrack val25、SportsMOT val45、MOT17 val-half 分别为 +2.544、+1.404、+0.391。按每段先跨种子取均值，分别胜 17/25、27/45、6/7。S34 已补齐最终模型的单种子消融与 s13 标定复核。空间分支同时改变邻居、池化和训练损失，质量值还参与成对打分，不能将全部增量归因于 129 个参数。
- 核对 [S37 报告](../reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/README.md) 的两域总体及体育分组共 34 行种子汇总，六项指标均值与导出一致。A2 相对 A0 在 DanceTrack 每个种子胜 25/25，SportsMOT 域内每个种子胜 45/45。迁移 M3 在目标域精调检测器下胜 45/45，保留域内 HOTA 增量约 95.4%。按序列名去掉末尾片段编号，体育 45 段只对应 13 个前缀，不能默认独立。种子变化主要针对新增头，A0/A1 为固定参照。
- [输出代码](../scripts/s36_engine.py) 对 A0/A2 复用帧与轨迹 ID。HOTA 在两域分别增加 2.913 和 5.113，CLEAR IDSW 却从 1025 升至 1407.3、从 629 升至 690.7。逐段跨种子平均后分别有 18/25、24/45 段切换计数增加。DanceTrack 0063 的 HOTA 从 33.821 升至 34.557，IDSW 从 159 升至 242。坐标改变会影响评测匹配，不能据此直接推断底层身份决策变化。A5 对 A3 在 DanceTrack 平均 HOTA 为 −0.090，SportsMOT 的 A4 对 A3 为 +0.560。
- [测试记录](milestones/dancetrack_test35_s36_rev2_codabench_20261213.md) 中三份 ZIP 的哈希字符串与 S36-rev2 打包记录相符。69.6、72.8、73.5 为单种子回报，最后一组使用最多 60 帧前视，A3 无盲测。S36 初版未过 68.0 在线门，修订后复用了已知验证集。S37 Stage B0 协议 M3 为 20 轮，实际按 16 轮对齐历史锚点，审计已披露。S39-rev2 的 24 个配对是同 8 段的三个阈值，五项比率指标均升，21 个配对 IDSW 增加，止损结论不变。
- 检查 S27、S30 v2、S32、S34、S36-rev2、S37、S38、S39-rev2 共 228 项 Git 工件，188 项原字节 SHA-256 一致，另 40 项在内存还原 CRLF 后一致。未改写文件，未访问服务器原始轨迹或 CodaBench 后台，未独立复跑 TrackEval、推理、训练或全量时序截断测试。

### 论文修订优先级

1. [TAO-Amodal §4.1](https://arxiv.org/pdf/2312.12433) 已用插件式残差完整框回归，[HyperDAM §4.3](https://arxiv.org/html/2609.34396v1) 已用冻结 SAM 的时序特征扩框。M3 应突出 22 维状态、无额外外观嵌入、双向有界修正与跨域迁移。尚无充分证据排除简单尺度校正或检测框融合解释。检索脚本未成功聚合，改用公开原文定向核查，记录在本机忽略目录 `local/review_20261215/`。
2. [SAM2MOT 表 1](https://arxiv.org/pdf/2504.04519) 的 Co-DINO-L 和 Grounding-DINO-L 对应 DetA 为 80.3 和 79.7，AssA 为 71.3 和 72.2。历史里程碑将 88.5 误作 DetA。正式论文须纠正，并撤回差距主要来自检测器的推断。测试分数高于验证分数也不能证明无过拟合。
3. 下一步先重写论文主表与摘要的贡献归因，将 B2、A2 和 A3/A4/A5 分开陈述，显式列出前视、种子、训练数据、IDSW 和负结果。该审阅未立项新实验。

## 2026-12-15 · 论文材料修订、毕业与 ICML 分线、S40 设计

- 保存[审查报告与行动计划](thesis_paper_pack/06_thesis_and_icml_review_20261215.md)，更新论文包索引、方法、表格、图注、收尾清单、两份测试里程碑和文献综述。依 SAM2MOT 表 1 纠正分项错列与检测器归因。补入最终版 S34 消融、固定 ID 的 M3 评价边界、S37 协议偏差、A3 强对照和两域 IDSW 代价。修复机读表三条盲测记录多余空列，单次运行标准差改留空。
- [S40 任务书](a2a/S40_M3_OUTPUT_CONTROLS_TASK.md)与 [v1 协议](../manifests/protocols/s40_m3_output_controls_v1_20261215.yaml)只供后续下发。ICML 第一轮限定复用已存 S0，CPU 七臂、单种子、开发集筛选，末步导出后停止。未实现服务器入口、未下发、无新成绩。
- 本地核验 YAML 解析、切分 SHA-256、32/8 段互斥及帧数、历史训练样本数与开发锚点、7/56 行计划、预算、论文表格列数和相对链接。复算 S37 整体与分层共 34 行六指标均值和 IDSW 增段数。未重新运行 TrackEval、核查服务器缓存实物或登录盲测平台。历史实验包、模型和原图未改。未提交或推送。
- 下一步为毕业论文按修订后的表 3、8、9 写第 3、4 章。ICML 如进入执行，先按 S40 LOCK 验收 40 份缓存和 train32 权重，缺失先查既存资产，禁止自动重提特征或扩大计算。


<!-- S40_RUNTIME_HANDOFF -->
## 2026-12-15 · S40 固定 `S0` 轨迹下 `M3` 与简单坐标对照诊断收官（`COMPLETED` · 门控 `STOP_MECHANISM_ROUTE_NO_RETUNING` · 审计 `PASS_WITH_CAVEATS`）

### 已完成

- **隔离 CPU 执行与资源合规**：按冻结协议 [`manifests/protocols/s40_m3_output_controls_v1_20261215.yaml`](../manifests/protocols/s40_m3_output_controls_v1_20261215.yaml)（`HEAD = a905de4`, `version: 1`）新建独立 CPU 脚本 `scripts/s40_{common,controls,score,run}.py` 并顺序完成 `LOCK -> FIT -> SCORE -> EXPORT`（`CUDA_VISIBLE_DEVICES=""`、`0.0 GPUh`、`0.3549 CPUh`、`319.402s` 阶段总耗时 / `6.65m <= 240m`、`0.0262 GiB <= 5.0 GiB` 新增磁盘）。期间仅用尽 1 次非科学工程重试（`s40_export_r1` 因 `uv` 配置的 `sam2` 环境无 `pip` 模块失败，保留失败记录与既有 `LOCK/FIT/SCORE` 产物，由 `s40_export_r2 --export-only` 改用 `importlib.metadata` 成功导出）；物理 GPU `0/5` 零触碰、`S21–S39` 与 `s36_amodal.py` / `m3_train32.pt` 100% 不可变，未触碰 `val25`、`test35`、`SportsMOT` 或 `MOT17`。
- **LOCK & 合成边界验收（`PASS`）**：只读锁定 `S36` 原生缓存（`motion_train32` 32 段 / `34,231` 帧 / `259,811` 对；`motion_dev8` 8 段 / `7,565` 帧 / `81,099` GT 框-帧），合成单元测试全过；所有 7 臂（`A0, A1, SCALE, MIX, LIN22, NO_CONTEXT, M3`）在 `dev8`（每臂 `78,549` 行）冻结完全一致的 `(frame, original_tid, score)` 键序，`M3` 与 `S36-rev2 dev8` 锚点精确对齐（`HOTA = 61.92665100097656`, `IDSW = 814`, `0.0` 差）。
- **`motion_dev8`（`COMBINED_SEQ`, `7,565` 帧, `seed=73`）官方 TrackEval + CLEAR 实测**：
  - `A0 = 56.827003` (`71.098536 DetA / 45.848048 AssA / 59.430748 IDF1 / 78.783955 MOTA / 630 IDSW`)
  - `SCALE`（2 标量 `w=1.027957, h=1.002385`）= `57.234681` (`46.067926 AssA / 637 IDSW`)
  - `A1 = 57.514518` (`46.008769 AssA / 681 IDSW`)
  - `LIN22`（92 参数 / `8,128` 步）= `60.792071` (`77.796882 DetA / 47.801259 AssA / 60.893967 IDF1 / 943 IDSW`)
  - `M3`（12,292 冻结参数）= `61.926651` (`79.838884 DetA / 48.253384 AssA / 61.140760 IDF1 / 87.952996 MOTA / 814 IDSW / 3203 FP / 5753 FN / 1538 Frag`)
  - `NO_CONTEXT`（置零 `roll_wh=(0,0)` 与 `nbr_box=None`，11,812 实际梯度参数 / `8,128` 步）= `61.987484` (`79.963434 DetA / 48.264560 AssA / 61.140760 IDF1 / 816 IDSW`)
  - **最强简单对照 `C = MIX`**（1 标量 `alpha = 0.907653`，`has_det` 样本对 `258,786`）= **`63.122654`** (`82.406479 DetA / 48.508042 AssA / 61.422630 IDF1 / 89.705175 MOTA / 925 IDSW / 2437 FP / 4987 FN / 1300 Frag`)
- **门控与逐 GT 帧 CLEAR 对账（`0/5` 过门 -> `STOP_MECHANISM_ROUTE_NO_RETUNING`）**：
  - `M3 - MIX`：`HOTA = -1.196003` (`< +0.50`)、`AssA = -0.254658` (`< 0.0`)、`IDF1 = -0.281870` (`< 0.0`)、`strict_seq_wins = 0/8` (`< 6/8`)、`M3 - NO_CONTEXT = -0.060833` (`< +0.20`)。
  - 全 `81,099` GT 帧 `M3 vs MIX` 对账：`both_matched=75,070`, `baseline_only_matched=1,042`, `m3_only_matched=276`, `both_unmatched=4,711`, `new_idsw=120`, `removed_idsw=231`, `shared_idsw=694` (`120 - 231 = -111 == ΔIDSW`)；`M3 vs A0`：`new_idsw=390`, `removed_idsw=206` (`net +184 == ΔIDSW`)。

### 验收、双独立审阅与产物

- 报告包：[`reports/diagnostics/s40_m3_output_controls_v1_20261215/`](../reports/diagnostics/s40_m3_output_controls_v1_20261215/README.md)（`17/17` `artifacts.json` SHA-256 零误差、`0.000e+00` CSV 偏差、`6/6` `cases.jsonl` 对账样本、`independent_reproduction: NOT_RUN`）。
- 双独立只读审阅：[`EXPERIMENT_AUDIT.md`](../reports/diagnostics/s40_m3_output_controls_v1_20261215/EXPERIMENT_AUDIT.md)（**`PASS_WITH_CAVEATS`**）、[`CLAIMS_FROM_RESULTS.md`](../reports/diagnostics/s40_m3_output_controls_v1_20261215/CLAIMS_FROM_RESULTS.md)。
- 同步更新 `reports/README.md` 与 `docs/a2a/LATEST.md`；保留工作树未自动 `commit/push`。

### 限制与下一步

- `motion_dev8` 与 `YOLOX-X` `train40` 微调重叠且在 `S35–S39` 多次审视；单种子 `73`；`NO_CONTEXT` 联合消融 `roll_wh` 与 `nbr_box`；`--export-only` 进程仅记录子进程 `ru_maxrss = 0.021 GiB`。
- **精确下一步**：审阅工作树与 S40 诊断结论后决定是否提交推送；严格执行 `STOP_MECHANISM_ROUTE_NO_RETUNING`，不自动扩跑 Round 2、3 种子、`val25`、`test35` 或 GPU 任务。

## 2026-12-15 · S40 研究端回传复核

- 本地快进至 `a5f44bc`，对照原协议和源代码复核 [S40](../reports/diagnostics/s40_m3_output_controls_v1_20261215/README.md)。7/7 组、56/56 段记录齐全，9 项 M3 指标与 S36-rev2 一致，A0、M3 各 9 项与 S38 参照一致。逐段复算两组比较的 144 个指标差值，核对 CLEAR 分母、匹配、切换计数、训练步数和暴露。五项门槛均未过，M3 − MIX 为 −1.196003 HOTA，0/8 胜。维持停止。
- 清单 12 个 Git 文件中 9 个直接匹配，3 个按 CRLF 还原后匹配。4 个脚本、协议与切分哈希一致。服务器 5 项原件未访问，未重跑训练、TrackEval 或逐帧匹配。首次导出失败并重试，累计阶段 319.402 秒，首尾 399.281 秒，内存峰值仅记录导出子进程。
- 更新[审查报告](thesis_paper_pack/06_thesis_and_icml_review_20261215.md#review-s40)、[表 13](thesis_paper_pack/02_master_metrics_and_tables.md#s40)、写作清单与交接索引。修正上文及服务器主张文件关于 IDSW 的过强归因。两方法在 GT 11 上同一换号的计数时点相差一帧，无法由当前案例说明全部 +111 的成因。原始包和协议不改。
- 下一步只取服务器现有 `score_summary.json#clear_overlap` 字段，缺失则标未知。停止 M3 机制路线，不启动第二轮。

## 2026-12-15 · S41 评测研究查新与服务器任务设计（未执行）

- 对照 HOTA/Online HOTA、TrackEval 12c8791b、Local Metrics、TETA、CAST、TAO-Amodal 和指派灵敏度文献。广义现象已有直接先例。候选问题为只改后段坐标时未改前段的换配与逐边稳定保证。见[查新报告](research/s41_icml_evaluation_novelty_20261215.md)。聚合索引响应异常、等待过久后停止，以论文原文、公开片段和代码定向核读，不能保证首创。分步记录在忽略目录 local/review_s41_20261215/。
- 写入[创新台账](research_governance/innovation_registry.md)、[任务书](a2a/S41_HOTA_PREFIX_AUDIT_TASK.md)、[协议](../manifests/protocols/s41_hota_prefix_audit_v1_20261215.yaml)及 [LATEST](a2a/LATEST.md)。A 只核对既有文件，B 需独立授权。未发令、未建结果包、未访问服务器原始输入、未运行新的 TrackEval 或 GPU，未提交推送。
- [提取器](../scripts/s41_extract_s40.py)和[测试](../tests/test_s41_evidence.py)经本地 unittest 四项通过，覆盖模拟源表、预测缺失、计数越界、源哈希异常及两帧有理数构造。核对 YAML、来源与切分哈希、8 段 7,565 帧、56 行历史覆盖、预算、停止条件、文档链接及 git diff --check。数学构造不代表真实换配率，B 实现归服务器。
- 下一步仅下发 S41-A v1。回传 clear_overlap、逐段键与哈希核验后停止。A 缺证标不确定，B 不自动启动，S40 不重开。


<!-- S41A_RUNTIME_HANDOFF -->
## 2026-12-15 · S41-A S40 既有证据只读补交与预测锁定核验完成（`A_PASS_STOP_FOR_REVIEW` · 纯 CPU `0.000 GPUh` · S41-B 未下发）

### 已完成

- **纯 CPU 只读合规与单测验收**：同步 `origin/main`（`HEAD = 6b50ece`）后严格按 [`s41_hota_prefix_audit_v1_20261215.yaml`](../manifests/protocols/s41_hota_prefix_audit_v1_20261215.yaml)（`A_ONLY`）先在 `s01-motip` CPU 环境跑通 `tests/test_s41_evidence.py`（`4 passed`），随后运行 [`scripts/s41_extract_s40.py`](../scripts/s41_extract_s40.py) 与只读核验导出脚本 [`scripts/s41a_verify_and_export.py`](../scripts/s41a_verify_and_export.py)。全程 `CUDA_VISIBLE_DEVICES=""`、`gpu_probed = false`、`0.0 GPUh`、`1.398s`（`<= 30m`）、峰值 RAM `1.0497 GiB <= 2.0`、零 GT 读取、零 TrackEval/重训/重评、零修改 S40 原件，未触碰 S41-B。
- **A0（源锁与哈希）**：锁定并核对 S40 `artifacts.json`（`4,711 B`, `25a800871aabd986ea256005d4ccf11c2c85924bc9b301f93fb6cdf9e848ac89`）、切分（`2,786 B`, `dd0b7fef...`）及服务器 4 份源 JSON（`score_summary.json` `58,747 B` `4a3284a2...`、`fit_summary.json` `10,928 B` `71a3abb1...`、`lock_summary.json` `6,615 B` `03c622ef...`、`reconciliation_id_maps.json` `16,441 B` `5f784d71...`），与 S40 清单和 S41 协议 100% 一致；`56/56` 预测文件 SHA-256 与 `locked_prediction_sha256` 全部吻合（`all_predictions_verified = true`）。
- **A1（CSV、逐行键序与 `clear_overlap` 实测提取）**：
  - S40 `aggregate_metrics.csv`（`7/7`）与 `per_sequence_metrics.csv`（`56/56`）相对 `score_summary.json` 最大绝对差 `0.000e+00`；`56/56` 预测 `.txt` 每臂总行数严格等于 `78,549`、帧号全部落在 `[1, seqLength]`、`0` 重复 `(frame, id)` 键，全 `8` 序列在全部 `7` 臂间 `(frame, id, score)` 顺序完全一致；
  - 提取 `evidence/s40_existing.json` 与 `evidence/prediction_checks.json`：7 臂总体 `(idsw / after_gap / consecutive / high_overlap_iou030)` 分别为 `A0 (630 / 504 / 126 / 430)`、`A1 (681 / 505 / 176 / 464)`、`SCALE (637 / 510 / 127 / 442)`、`MIX (925 / 484 / 441 / 667)`、`LIN22 (943 / 552 / 391 / 715)`、`NO_CONTEXT (816 / 502 / 314 / 587)`、`M3 (814 / 505 / 309 / 585)`，精确匹配 `A0/M3/MIX idsw = 630/814/925`、`A0/M3 after_gap = 504/505`（S38 参考口径）与 `consecutive = idsw - after_gap`。同时确认服务器磁盘仅有按 `(arm, seq)` 分组的整型计数，无落盘逐事件 CLEAR 表或 `after_gap × high_overlap_iou030` 交叉表。

### 验收与产物

- 报告包：[`reports/engineering/s41a_s40_existing_evidence_20261215/`](../reports/engineering/s41a_s40_existing_evidence_20261215/README.md)（含 `README.md`、`run_manifest.json`、`checks.json`、`diagnostics.json`、`environment_summary.json`、`dirty_source_record.json`、`artifacts.json` 及 `evidence/{s40_existing,prediction_checks}.json`）。
- 同步更新 `docs/a2a/LATEST.md` 与 `reports/README.md`；工作树保留待审阅，未执行 `git commit/push`。

### 限制与下一步

- 本阶段仅验证现有 S40 产物完整性与 CLEAR 边际汇总（因无逐事件表，不可推测 `after_gap` 与 `high_overlap_iou030` 的交叉重叠分布）；S40 `M3` 机制路线维持 `STOP_MECHANISM_ROUTE_NO_RETUNING`。
- **精确下一步**：呈报研究端与用户审阅 S41-A 交付包（`A_PASS_STOP_FOR_REVIEW`），待研究端复核且用户另行显式下发指令后才决定是否开展 S41-B（未经授权绝不自动运行 B、不动 GPU、不提交推送）。

## 2026-12-15 · S41-A 复核通过，研究端建议下发一次 B

- 快进至 `092e81a`。核对 [S41-A 包](../reports/engineering/s41a_s40_existing_evidence_20261215/README.md) 内 8 项 Git 文件和 4 项源文件锁。4 项服务器 JSON 哈希记录与 S40 清单一致，56 项预测的两份回传记录、键序、帧范围及每组 78,549 行一致。复算 7 组 × 8 段 CLEAR 并核对 S40 IDSW、S38 A0/M3 分项，4 项本地单测通过。
- MIX 比 M3 净增 111 次切换，连续帧 +132、间隔后 −21。MIX 比 A0 的连续帧切换 8/8 段增加，高重叠且连续帧切换的总数至少多 86。计算与边界见[研究端决定](research/s41_icml_evaluation_novelty_20261215.md#s41a-review)。同步论文清单、研究台账与交接入口。
- 本地无服务器原始预测和四份源 JSON，未重新跑 TrackEval。无事件交叉表，不能作个体归因。导出器中单测、提取起止时间是占位数据，1.398 秒不代表 A 全程。上述限制不影响 B 输入验收。
- 下一步仅为用户单独下发 [S41-B v1](a2a/LATEST.md)。保持原门槛及 CPU 预算，B 未启动，未提交或推送。


<!-- S41B_RUNTIME_HANDOFF -->
## 2026-12-15 · S41-B 固定前半段下后半段改框 HOTA 配对审计收官（`COMPLETED` · 门控 `STOP_PREFIX_CLAIM_NO_RETUNING` · 审计 `PASS_WITH_CAVEATS`）

### 已完成

- **纯 CPU 隔离运行与重试谱系**：同步 `origin/main`（`HEAD = 3f4cce5`），新建独立脚本 `scripts/s41b_{common,matcher,stages,run}.py` 并按 [`s41_hota_prefix_audit_v1_20261215.yaml`](../manifests/protocols/s41_hota_prefix_audit_v1_20261215.yaml) 完成 `B0 -> B1 -> B2 -> B3 -> B4`（`CUDA_VISIBLE_DEVICES=""`、`gpu_probed = false`、`0.0 GPUh`、阶段累计 `210.249s` / 端到端跨度 `359.161s = 5.99m <= 240m`、峰值进程 RAM `1.0529 GiB <= 16.0`、新盘 `0.0155 GiB <= 3.0`）。初轮 `s41b_b2_r1` 在 684 阈值校验捕获 `dt0020 α=0.65` 相差 `1 TP`（源于 `s41b_matcher.py` 将 TrackEval 原生 `float32` `similarity_scores` 提前转 `float64`）；保留失败日志并以唯一允许重试修复后完成 `s41b_b1_r2 -> s41b_b2_r2 -> s41b_b3_r1 -> s41b_b4_export_r2`。
- **`B0` / `B1` / `B2` 验证全过（`100%` 对齐）**：锁定 S41-A（`3c837d04...`）、S40 24 份预测与 `MOTIP/TrackEval (ffc0e905)`，生成 `32` 份 `{R0, X0, R3, X3}`（每组 `78,549` 行，前段 `1..floor(T/2)` 逐字节不变，后段仅换第 3–6 列）；通过全部 6 项单元测试与 2 帧严格翻转正对照；官方 TrackEval `R0 == S40 A0` 与 `R3 == S40 M3`（`0.0` 差），`684/684` 阈值校验 **`0` 计数差 / `0.0` 比值差**；4 项负对照（`identity_copy`, `prefix_only`, `frozen_global_alignment`, `clear_prefix`）均 **`0` 变化**。
- **`B3` 实测结果（`motion_dev8`, `α = 0.50`, `40,734` 前段 GT 目标帧）与 `0/3` 门控**：
  - 官方全片：`R0 = 56.827003 -> X0 = 59.767801 (+2.940798)`；`R3 = 61.926651 -> X3 = 62.482983 (+0.556332)`。
  - 主比较 `R0_vs_X0`（`α = 0.50`）：严格换配 **`0 / 36,154 (0.000000 / 1000)`**、`0 / 8` 序列、退出 `1` 次与进入 `4` 次，前段诊断 `AssA = 67.195605 -> 67.190937 (Δ = -0.004668)`；全 19 阈值 `0.05..0.95` 上均为 `0` 异 ID 换配。
  - 次比较 `R3_vs_X3`（`α = 0.50`）：严格换配 **`0 / 37,897 (0.000000 / 1000)`**、`0 / 8` 序列、退出 `2` 次与进入 `4` 次，前段诊断 `AssA = 68.606872 -> 68.600778 (Δ = -0.006094)`；仅低阈值 `0.05..0.40` 在 `dancetrack0044` 出现 `1–2` 次严格换配（`<= 0.0516 / 1000`），`>= 0.45` 全为 `0`。
  - 稳定性证书（`α = 0.50`, `[P, P+K]` 区间）：`R0_vs_X0` 认证 **`20,825 / 36,155 (57.60%)`**（`cand>=2`: `970/2,915 = 33.28%`），`R3_vs_X3` 认证 **`21,468 / 37,899 (56.65%)`**（`cand>=2`: `1,228/3,768 = 32.59%`），双方均 **`0` 违反**。
  - **门控判定**：`0/3` 通过（且 `8/8` 留一子集均 `0/3`）→ **`STOP_PREFIX_CLAIM_NO_RETUNING`**。

### 验收、双独立审阅与交接

- 报告包：[`reports/diagnostics/s41_hota_prefix_audit_v1_20261215/`](../reports/diagnostics/s41_hota_prefix_audit_v1_20261215/README.md)（`20/20` `artifacts.json` SHA-256 零误差、`independent_reproduction: NOT_RUN`）。
- 双独立只读审阅：[`EXPERIMENT_AUDIT.md`](../reports/diagnostics/s41_hota_prefix_audit_v1_20261215/EXPERIMENT_AUDIT.md)（**`PASS_WITH_CAVEATS`**）、[`CLAIMS_FROM_RESULTS.md`](../reports/diagnostics/s41_hota_prefix_audit_v1_20261215/CLAIMS_FROM_RESULTS.md)。
- 同步更新 `docs/a2a/LATEST.md` 与 `reports/README.md`；保留可审阅工作树，未自动 `commit/push`。

### 限制与下一步

- `certificates.csv` 第 2–9、11–18 行与 `cases.jsonl` 的 `"sequence"` 字段因 `stage_b3` 传参写入 `pair_id`（不影响数值、`case_id`、`source_locators` 或 `SEQS` 顺序映射）；`dev8` 与 `train40` 重叠且共享上游 SAM 2.1 ID。
- **精确下一步**：审阅工作树与 S41-B 结论后决定是否提交推送；严格执行 `STOP_PREFIX_CLAIM_NO_RETUNING`，停止 S41-B 实证扩跑，按 `06_thesis_and_icml_review_20261215.md` 继续完成硕士毕业论文写作。

## 2026-12-15 · S41-B 回传研究端复核（STOP_PREFIX_CLAIM_NO_RETUNING）

- 快进至 `baf446e`。对[完整 B 包](../reports/diagnostics/s41_hota_prefix_audit_v1_20261215/README.md)复核 16 项 Git 文件、6 项源文件与锁、4+32 行指标、18 行 S40 锚点、684 个阈值对齐单元、342 行前段统计、16 行留一、18 行证书、6 条案例定位和对照状态。本地未读取服务器预测与阶段 JSON，未重跑训练或评测。
- 主阈值 0.50，R0/X0 严格换配 0/36,154，0/8 段，前段诊断 AssA −0.004668 点。次比较 0012 第 338 帧，同一预测 ID 11 在两组分别配给 GT 9 和 GT 6，按 GT 分区计一退一进，不能替换预定主判据。
- [研究报告](research/s41_icml_evaluation_novelty_20261215.md#s41b-review)披露 0.65 下 0020 与汇总的分区、TP 差 1，证书与案例序列名错标，B2 重评及运行库版本差异。0.50 的分区全部自洽。保留原始包，更新交接、台账和论文索引。
- 决定停止，不调切点或阈值，不扩至完整验证或测试。下一步将有限负结果和案例放入学位论文第 4 章。无新执行指令，未提交推送。

## 2026-12-15 · ICML 冲榜方向评估与 S42 草案（未下发）

- 以 `baf446e` 为本地依据，保存[查新与研究判断](research/icml_sota_decision_20261215.md)、[任务草案](a2a/S42_ASSOCIATION_VALUE_TASK.md)、[版本化协议](../manifests/protocols/s42_association_value_v1_20261215.yaml)和[复算脚本](../scripts/audit_icml_sota_decision.py)。更新 LATEST、报告索引和创新台账。维持 S41-B 停止。
- 执行 `python3 scripts/audit_icml_sota_decision.py`，S37 六份 CSV 在内存恢复 CRLF 后符合清单。核对 312+552 行 A2–A5 三种子覆盖、帧数、计数和种子均值。已知结果下按视频理想选择 A3/A4/A5 相对固定强臂的宏平均收益为 Dance +0.305042、Sports +0.219103，仅作事后描述。没有重跑 TrackEval、独立复现跟踪器或读取服务器原件。动态总榜与 SAMTrack 自报结果未独立核实。
- Ruby 解析 YAML，确认切分及 S40 清单 SHA-256、32/8 序列互斥及帧数、9 个系统与 7 个分块条件和 1 个独立 GT 诊断。Python 有理数核对 3,000 种纯净同人/异人长度特例，检查两份新文档的本地链接，git diff --check 通过。尚无执行实现、运行锁、训练或实验指标。未探测 GPU、提交盲测、commit 或 push。
- 下一步仅审议是否下发 S42 一轮 CPU 筛选。明确下发并更新入口前无待执行任务。通过后仍需研究端另行决定第二轮，失败不调参。

## 2026-12-15：S42 Round 1 补全 4 维全历史纯净度特征（20→24 维）并获批冻结待下发（`DESIGN_READY_NOT_RUN`）

### 已完成（仅执行前协议完善与授权记录，尚未在服务器运行）

- 复核 [icml_sota_decision_20261215.md](research/icml_sota_decision_20261215.md) 与 S42 草案后，针对“原 20 维特征仅含历史末 8 行端点统计、难以识别长历史内部污染/混杂”的盲点，在执行前按用户批准向 [S42_ASSOCIATION_VALUE_TASK.md](a2a/S42_ASSOCIATION_VALUE_TASK.md) 与 [s42_association_value_v1_20261215.yaml](../manifests/protocols/s42_association_value_v1_20261215.yaml) 补入 4 维严格因果全历史纯净度/漂移特征（`21: hist_low_nu_frac`、`22: hist_ptr_early_late_cos`、`23: hist_ptr_dispersion`、`24: hist_gap_ratio`），三个等容量回归器 `[E, S, V]` 同步更新为 `Linear(24,64)->ReLU->Linear(64,32)->ReLU->Linear(32,1)`（各 `3,713` 可训练参数，零新增缓存字段、零未来/GT/ID 泄露）。
- 更新 [LATEST.md](a2a/LATEST.md) 将 S42 Round 1（纯 CPU `0 GPUh`，Stage A 全通过后自动进入 Stage B 并强制停机）设为当前已获批待下发任务。

### 限制与下一步

- 尚未在服务器执行、尚未产生 S42 指标、未自动 `git commit/push`。
- 下一步：待用户确认提交推送后，交由服务器端纯 CPU 执行 S42 Round 1 至停机回传。

## 2026-12-15：S42 Round 1 服务器执行（Stage A `PASS` · Stage B 因修复预算耗尽于计分前安全停机）

### 已完成

- **Stage A 工程锁定与全面校验（`PASS` · 纯 CPU `0.0 GPUh` · `383.265s`）**：
  - 新建隔离脚本 `scripts/s42_{common,features_and_targets,decoders,score_helper,run}.py`（导入前硬锁 `CUDA_VISIBLE_DEVICES=""`，零 GPU 探测/使用，零触碰 `val25/test35/SportsMOT/MOT17`）。
  - 完成 `train40` 缓存、`train40` GT、`seqinfo.ini`、S40（`fit_summary`/`artifacts`、`clamped_alpha = 0.9076528040395438`）及 S36/S36-rev2 权重的 SHA-256 锁定，仅导出 `train32` GT（`stage_a/train32_gt.npz`）。
  - 完成 S40 `MIX` 全量 `78,549` 行键/框/分 Parity 与 `M3/MIX/K3/K4/K5` 五锚点 TrackEval Parity（`max_abs_diff = 0.0`，整数计数 `0` 差）。
  - `attempt_001_stage_a_initial` 因合成零指针单测行数构造错误停机（保留于 `attempts/attempt_001_failed_stage_a/`）；使用协议单次允许修复（`compatibility_retry_total = 1`）完成 `attempt_002_stage_a_repair` 后，纯同/异人 $U=\pm h$（`8.88e-16`）、穷举 $\sum U=\Delta\Phi$（`6.66e-16`）、24 维全历史纯净度/漂移特征边界及 `dancetrack0012` 81 块 × 7 解码器前缀截断一致性全部 `PASS`。
- **Stage B 停前产出与安全停机（`STOPPED_STAGE_B_REPAIR_BUDGET_EXHAUSTED`）**：
  - 发出 `DET / MK3 / MK4 / MK5` 轨迹并构建 `train32` 教师集（`197,375` 候选边），完成 `E / S / V`（各 `3,713` 参数，`12` 轮 / `4,632` 步）收敛拟合（`E: 0.1273 -> 0.0503`, `S: 0.1345 -> 0.0573`, `V: 0.0414 -> 0.0245`），零 `dev8` 泄露。
  - 在 `NEW` 解码器首段逐行断言 `scripts/s42_run.py:402` 因 `_rows_from_arrays` 的 `float64(y2)-float64(y1)` 与检查中的 `float32(y2-y1)` 存在 `3.051758e-5 > 1e-6` 误差触发 `AssertionError`（保留于 `attempts/attempt_002_failed_stage_b/`）。因协议唯一 1 次修复额度已在 Stage A 耗尽，严禁未经授权二次修复，立即在 `dev8` 预测锁、TrackEval 计分及 `dev8` GT 读取**之前**洁净停机并导出 `STOPPED` 报告包与双独立只读审阅。

### 产物、局限与精确下一步

- **报告包与审计**：[S42 报告](../reports/feasibility/s42_association_value_v1_20261215/README.md) · [实验审计 (`PASS_WITH_CAVEATS`)](../reports/feasibility/s42_association_value_v1_20261215/EXPERIMENT_AUDIT.md) · [主张边界](../reports/feasibility/s42_association_value_v1_20261215/CLAIMS_FROM_RESULTS.md)（`13/13` `artifacts.json` SHA-256 校验通过；`independent_reproduction: NOT_RUN`）。
- **局限**：`0/16` 可部署条件与 `0/8` `ORACLE` 序列尚无 `dev8` TrackEval 评分及反事实 $\Delta U$ 结论；未自动 `commit/push`。
- **精确下一步**：请用户审批修复 `scripts/s42_run.py:401-402` 的 `float64` 减法断言并批准新尝试额度以续跑 Stage B（全部科学输入与训练配置保持不变）。

## 2026-12-15 · S42 停机回传复核与 004 恢复交接

- 只快进 bb3c48e → bcf2e07。核对[原包](../reports/feasibility/s42_association_value_v1_20261215/README.md) 13 项哈希（10 直接，3 恢复 CRLF），5 个原始脚本、5 个锚点差异记录、7×81 块检查记录及 36 行训练曲线。汇总和逐段均空，尚无 VALUE 成绩或判门。实际耗时字段不自洽，须补核累计消耗。详见[复核报告](research/s42_round1_return_review_20261215.md)。
- 用户批准一次额外兼容修复，保留旧尝试、权重、资源上限和全部科学条件。仅修改 s42_run.py 第 401–402 行，五个脚本语法编译通过。用标准库模拟 float32 并调用实际行生成函数和新旧断言，双轴均复现 2⁻¹⁵ 误差，修复后通过，下限通过，故意扰动 1e−4 被拒。未在本机读取服务器原件或复跑 TrackEval。
- [增补任务](a2a/S42_STAGE_B_RESUME_004_TASK.md)与[v1.1 协议](../manifests/protocols/s42_stage_b_resume_004_v1_1_20261215.yaml)已核验继承关系、SHA-256 和文档路径。交接包 local/S42_stage_B_resume_004.zip 保持在 Git 外。下一步服务器接收后实现隔离恢复入口并完成 R0/R1 核验，复用 4 组已有结果、3 份权重和标准化参数，仅续 B 第 3 步起剩余工作。未启动 004，未用 GPU，未提交或推送。

## 2026-12-15：S42 Stage B 续跑 `attempt_004_stage_b_resume` 完成与闭环止损（`FAIL_CLOSE_S42_NO_RETUNE`）

### 已完成

- **R0–R2 隔离复用、精度回归与因果校验（`PASS` · 纯 CPU `0.0 GPUh` · 续跑 `369.298s`）**：
  - 新建独立恢复脚本 [scripts/s42_resume_004.py](../scripts/s42_resume_004.py)，只读锁定并零修改复用 `OLD_RUN` / `OLD_REPORT`（继承 SHA-256 全匹配）、`40` 份 Stage A 锚点预测、`32` 份 `DET/MK3/MK4/MK5`、以及 `E/S/V` 末轮权重与标准化参数（`0` 新增优化器步数与训练暴露）。
  - 累计资源严格在协议预算内：总主动时长 `931.121s <= 21600s`、Stage B 累计 `471.856s <= 10800s`、累计运行盘 `86,802,235` B（`<= 5 GiB`）、Stage B 累计 `64,885,757` B（`<= 4 GiB`）、最高 RAM `1,114.266 MiB`、零 GPU 探测。
  - **R1**：合成真实 `float32` `256+2^-15..800` 双轴检查复现旧检查误差 `2^-15 = 3.051758e-5`、新检查误差 `0.0`、并拒绝 `+1e-4` 人工扰动；`dancetrack0012` 第 `855` 帧及全量 `78,549` 行 `MIX` 新检查误差均为 `0.0`。
  - **R2**：独立滚动生成 `NEW / CONST / KEEP / EDGE / LENGTH / SIGN / VALUE` 全部 `78,549` 行预测，通过 `dancetrack0012` 训练后权重 `7×81` 块因果前缀截断校验，并在计分前锁死全量 `128` 份预测文件 SHA-256。
- **R3 官方 `motion_dev8` TrackEval 评测、离线 `ORACLE` 与同状态反事实**：
  - **16 个可部署条件（`16+128` 行，`max_abs_diff = 0.000e+00`）**：九系统 `C = MK3 = 63.527089 (49.275419 AssA / 62.956838 IDF1 / 904 IDSW)`（`MK5=63.329`, `DET=63.172`, `MK4=63.147`, `MIX=63.123`, `K5=62.371`, `K3=62.349`, `K4=62.329`, `M3=61.927`）；六同结构对照 `L = KEEP = 63.122654`（与 `MIX` 一致）、`SIGN=62.316579`、`LENGTH=62.232322`、`EDGE=61.794734`、`CONST=46.160647`、`NEW=12.170406`；**`VALUE = 62.086964 (82.259083 DetA / 47.023714 AssA / 59.722640 IDF1 / 89.575704 MOTA / 1,030 IDSW)`**。
  - **8 项联合门控（`1/8 PASS -> FAIL_CLOSE_S42_NO_RETUNE`）**：仅 `VALUE - R DetA = +0.107944 >= -0.30` 通过；`VALUE - C = -1.440126 HOTA / -2.251706 AssA / -3.234198 IDF1`，`VALUE - L = -1.035690 HOTA / -1.484329 AssA`，对 `R = MK3` 仅 `2/8` 序列严格胜出且 `IDSW +126`。
  - **独立离线 `ORACLE`（`1+8` 行，非可部署上界）**：`80.247450 HOTA (77.863050 AssA / 87.327120 IDF1 / 1,052 IDSW)`。
  - **同状态反事实（`VALUE` 决策前 `509` 块）**：`pure` 变更全组为 `0`；`VALUE_vs_KEEP` 在 `345` 块一致、`164` 变更块净亏 `total_delta_U = -72.733121`（`mixed 141 块 -42.336`, `incomplete 23 块 -30.397`）；相对 `EDGE/LENGTH/SIGN` 则分别实现 `total_delta_U = +446.31 / +344.87 / +83.94` 但仍未能超过简单 `KEEP` 与 `MK3`。

### 产物、局限与精确下一步

- **权威报告与双审阅**：[S42 续跑完整报告](../reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/README.md) · [实验审计 (`PASS_WITH_CAVEATS`)](../reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/EXPERIMENT_AUDIT.md) · [主张边界](../reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/CLAIMS_FROM_RESULTS.md)（`19/19` `artifacts.json` SHA-256 精确通过；`independent_reproduction: NOT_RUN`）。
- **局限**：仅基于 `motion_dev8`（`YOLOX-X train40` 内部开发集）与 `seed 73`；`val25/test35/SportsMOT/MOT17` 零触碰，未自动 `commit/push`。
- **精确下一步**：严格遵守 `FAIL_CLOSE_S42_NO_RETUNE` 关闭 S42 路线（不做调参、多种子、验证或测试扩展），待用户审阅确认是否提交推送并归档毕业论文/研究线收官结论。

## 2026-12-15 · S42 续跑 004 研究端复核并关闭

- 本地从 4b569a0 快进至 1c08f88。[权威回传](../reports/feasibility/s42_stage_b_resume_004_v1_1_20261215/README.md)与[研究端复核](research/s42_resume_004_review_20261215.md)已关联，旧失败包及新回传原件不变。
- 19 项文件哈希中 14 项直接、5 项在内存恢复 CRLF 后匹配，8 份源码与设计文件一致。核对 R1 的 78,549 行汇总、128 个预测锁记录及 72 个复用条目、16+128 行指标及独立 1+8 行 ORACLE、旧锚点、21 行反事实分层和 39 个案例，重新计算 C/L/R 与八个门槛。仅有 Git 小型证据，未在本机独立重跑 TrackEval。前期用时部分为估算，续跑 369.3 秒，无新增训练。
- VALUE 对 MK3 为 −1.440 HOTA、−2.252 AssA、−3.234 IDF1、+126 IDSW，对 KEEP 为 −1.036 HOTA、+105 IDSW。仅 DetA 过门。单种子 dev8 与检测器训练有重叠。下一步将 S42 归入学位论文负消融，维持停止，不扩集。未派发新实验，未提交或推送。

## 2026-12-15 · Phase 3 ICML 研究设计交付，S43 未运行

- 以 `5358696` 为基准。交付[研究判断与相关工作](research/phase3_icml_identity_recovery_20261215.md)、[S43 实验端任务书](a2a/S43_SHARED_VIEW_CYCLES_TASK.md)、[版本化 v1 协议](../manifests/protocols/s43_shared_view_cycles_v1_20261215.yaml)和[整数单测夹具](../manifests/fixtures/s43_cycle_contract_v1.json)。更新 LATEST、创新台账与报告索引。S42 关闭决定保持不变。
- 研究端对照 9 个仓库依赖散列，解析 YAML，核对 32/8 段互斥、34,231/7,565 帧、S42 004 MK3 九项聚合、历史权重记录、允许设备映射表、12 个标定规则、14 个开发臂、8 项判门和四阶段总预算。用整数穷举、消元与环上动态规划验证 72 个构造和随机样例，留存 7 个夹具，再以种子 73 验证 300 个随机例。数学自检没有访问视频或训练模型，不是跟踪实验。
- 限制为定向查新、预训练暴露未知、反复使用开发集、仅作用于持续 ID。未连接服务器核验当前权重、环境、GPU 或耗时，尚无实现和 S43 成绩。交接副本保存在 Git 忽略的 local/S43_research_handoff_v1.zip。未提交推送。
- 下一步仅在用户将 v1 交给实验端后启动 A，先完成只读资产锁、MK3 复现和 CPU 机会门。按门自动推进或停止，累计最多 2.5 GPUh。D 结束后必须回研究端复核。不得自动进入确认、扩集或盲测。

## 2026-12-15：S43 Round 1 Stage A 完成与机会门终止（STOP_SUPPORT）

- 从 `origin/main`（`HEAD = 62290e6394cc76e014d8536f1524e16ec34800f3`）按 [S43_SHARED_VIEW_CYCLES_TASK.md](a2a/S43_SHARED_VIEW_CYCLES_TASK.md)、[s43_shared_view_cycles_v1_20261215.yaml](../manifests/protocols/s43_shared_view_cycles_v1_20261215.yaml) 与 [s43_cycle_contract_v1.json](../manifests/fixtures/s43_cycle_contract_v1.json) 落地隔离脚本 `scripts/s43_{common,mk3,graph,solver,features,stage_a,export}.py`，仅在 CPU 模式（`CUDA_VISIBLE_DEVICES=""`，`gpu_probed = false`，`0.0 GPUh`，物理 GPU 0/5 零接触）执行 Stage A。
- `attempt_001_failed_stage_a` 与 `attempt_002_failed_stage_a` 因非科学兼容故障失败并按要求原样保留于 `/media/imc/data/mot-data/runs/s43_shared_view_cycles_v1_20261215/attempts/`（用尽 `2/2` 工程修复预算）；`attempt_003_stage_a_pass_eng_stop_support`（`task-2994`，`111.205 s`，`max_rss_mib = 1141.312`，运行目录 `0.1235 GiB`）全部通过 Stage A 工程门槛：`7/7` 夹具 + `300/300` 随机穷举 DP 单测（`seed 73`）、渲染与离线 `dinov2_vitb14_reg`（`86,583,552` 参数，`sha256: 73182a08...`）前向校验、`dev8` MK3 与 S42-004 `stage_r2_prediction_lock.json` `8/8` 文件字节级一致（`78,531` 行）、`train32`/`dev8` 盲图冻结早于 GT 读取（`train32`：`2,303` 块、`2,271` 切口、`2,025` 候选切口、`3,444` 个 `<=8` 连通分支、`24,025` 环、`13,392` 节点/`40,176` 行裁剪；`dev8`：`509` 块、`501` 切口、`347` 候选切口、`629` 个 `<=8` 连通分支、`9,971` 环、`2,974` 节点/`8,922` 行裁剪）。
- 隔离 `train32`（`34,231` 帧）官方 TrackEval 机会门结果为 `BASE = 81.272388 HOTA (90.401530 DetA / 73.091614 AssA / 83.240683 IDF1 / 95.816392 MOTA / 1,027 IDSW)` 对比 `WITNESS`（`tau=0` 下仅选中 `46` 个环 / `95` 个移动顶点）`= 82.483053 HOTA (90.271378 DetA / 75.391787 AssA / 84.925673 IDF1 / 95.808178 MOTA / 1,063 IDSW)`：增量 `HOTA +1.210666`（未达 `+2.00`）、`AssA +2.300173`（未达 `+3.00`）、序列胜场 `12/32`（达到 `>= 8`），`1/3 PASS -> STOP_SUPPORT`。按协议停止条件自动终止，Stage B（单卡 DINOv2 特征提取）、Stage C（48 组 `train32` 标定）与 Stage D（14 组 `dev8` 对比与 `dev8` GT 读取）均严格未运行（`NOT_RUN`）。
- 报告包与双独立只读审阅已归档至 [reports/feasibility/s43_shared_view_cycles_v1_20261215/](../reports/feasibility/s43_shared_view_cycles_v1_20261215/README.md)（`artifacts.json` `18/18` 校验精确通过、`max_csv_diff = 0.000e+00`），审阅结论见 [EXPERIMENT_AUDIT.md](../reports/feasibility/s43_shared_view_cycles_v1_20261215/EXPERIMENT_AUDIT.md)（`PASS_WITH_CAVEATS`，`independent_reproduction: NOT_RUN`）与 [CLAIMS_FROM_RESULTS.md](../reports/feasibility/s43_shared_view_cycles_v1_20261215/CLAIMS_FROM_RESULTS.md)；已同步更新 [reports/README.md](../reports/README.md) 与 [docs/a2a/LATEST.md](a2a/LATEST.md)。未执行 `git commit/push`。
- 下一步：维持 `STOP_SUPPORT` 结论，不重调切口/阈值或运行 Stages B/C/D；等待研究端复核 Stage A 证据及用户决定是否提交当前工作区。

## 2026-12-15 · S43 A 阶段研究端复核，关闭本轮

- 快进至 `5ff5a15`。对照[原报告](../reports/feasibility/s43_shared_view_cycles_v1_20261215/README.md)与冻结协议，保存[复核与补档清单](research/s43_round1_review_20261215.md)，同步交接入口、报告索引、原研究计划及创新登记。
- 核对 18 项归档（16 项直接匹配、2 项 CSV 在内存恢复 CRLF）、7 份脚本、9 份协议依赖、任务与协议、8 项 MK3 哈希记录、40 段帧数、2+64 行成绩和 14 个未跑占位。CPU 求解器通过 7 个夹具、300 组矩阵和另 300 个随机图的枚举及冲突选择对拍。
- train32 的 WITNESS 对 BASE 提升 1.210666 HOTA、2.300173 AssA，12 胜、14 平、6 负，IDSW 增加 36，机会门只过 1/3。维持 `STOP_SUPPORT`。未独立复跑 TrackEval，未评测 SHARED 或 dev8，未启动 GPU。
- 下一步仅在下次同步时从 Stage A 原计分文件、候选图和既有预测核对落盘 CSV 并补选环明细。缺件标缺，不重跑。

## 2026-12-15 · S43 Stage A 只读补档完成并停机（维持 `STOP_SUPPORT` · 纯 CPU `0.000 GPUh`）

- 从 `origin/main`（`HEAD = e402d7a`）按 [s43_round1_review_20261215.md](research/s43_round1_review_20261215.md) 第 4 节新建只读脚本 [s43_stage_a_addendum.py](../scripts/s43_stage_a_addendum.py)，在纯 CPU（`CUDA_VISIBLE_DEVICES=""`、`gpu_probed = false`、`0.0 GPUh`）下直接读取来源尝试 `attempt_003_stage_a_pass_eng_stop_support` 的既有 `stage_a/` 与 `attempts/` 产物，未重跑预测/TrackEval、未读取 `dev8` GT、未修改原报告 `s43_shared_view_cycles_v1_20261215` 或启动 B/C/D。
- 计分与修复留证：`train32_{base,witness}_scores.json` 读回全量 `2 + 64` 行（`594` 项指标）与落盘 `aggregate_metrics.csv`/`per_sequence_metrics.csv` 逐值核对 **`max_abs_float_diff = 0.0`**（`0` 偏差、`14/14` `dev8` 占位行均空）；`attempt_001_failed_stage_a/task-2979.log` 与 `attempt_002_failed_stage_a/task-2986.log` 原件日志全文与 SHA-256 已归档至 `repair_records.json`（`compatibility_repairs_used = 2`）。
- 盲态图与逐切点选环分解：从 `candidate_graphs.pt` 导出 `40` 段（`32 train32 + 8 dev8`）逐视频统计并与 `train32/dev8_graph_stats.json` 总和精确相等；逐行比对 `32` 组 `train32_predictions/{BASE,WITNESS}` 确认仅 ID 列变更、每块映射唯一双射、Block 0 恒等、持久共享 ID 按左出右入输出 ID 闭合分解无孤立弧，且 `100%` 匹配锁定候选图环并经 `propagate_ids_from_cut_cycles` 正向回放零行差还原，精确得到 **`44` 个切口共 `46` 环（`2: 43, 3: 3, 4: 0`）、`95` 移动顶点次**（`14` 个平局段全部为 `0` 选环 / `0` 改行）。
- 补档报告与事后时间戳哈希已归档至 [reports/feasibility/s43_stage_a_evidence_addendum_v1/](../reports/feasibility/s43_stage_a_evidence_addendum_v1/README.md)（`generated_post_hoc: true`，`missing_or_unavailable: []`，`artifacts.json` `8/8` SHA-256 精确通过），同步更新 [docs/a2a/LATEST.md](a2a/LATEST.md) 与 [reports/README.md](../reports/README.md)。未执行 `git commit/push`。
- 下一步：维持 `STOP_SUPPORT` 结论，等待研究端复核本补档并由用户指示是否提交推送。

## 2026-12-15 · S43 补档研究端验收与结案

- 快进至 `89bc012`，接收[只读补档](../reports/feasibility/s43_stage_a_evidence_addendum_v1/README.md)。核对原包 18 项与补档 8 项、盲态图哈希、两次失败日志、40 段构图统计和 32 段动作表。按切点重建映射，确认 44 个切点、46 个环、95 个移动顶点次。14 段平局均无换号。
- [复核报告第 5 节](research/s43_round1_review_20261215.md#s43-evidence-review)说明证据边界。594 个指标值与原件完全相符由服务器报告，研究端未读取原轨迹、候选图或计分 JSON，未重新评测。更新交接及报告索引，维持 `STOP_SUPPORT`。
- 服务器无待办。下一步由研究端对照已有断轨重连案例与简单运动学链接结果，不启动新实验。

## 2026-12-15 · S44 夜间首轮设计与交接，未执行

- 对照 S06、S35、S36、S42 和 S43 的重连效果与失败案例，记录[研究判断](research/s44_icml_decision_20261215.md)。拟用反向跟踪产生另一套连接，在合法交换组合上比较整轨收益监督。方法使用全片，限离线。已更新创新台账、[最新交接](a2a/LATEST.md)和报告索引。
- 交付[任务书](a2a/S44_EXCHANGE_CREDIT_TASK.md)、[v1 协议](../manifests/protocols/s44_exchange_credit_v1_20261215.yaml)和[数学夹具](../manifests/fixtures/s44_exchange_credit_v1.json)。本地验证 YAML、23 项仓库依赖哈希、历史 MK3 九项指标、32/8 段与帧数、学习维数、20 个标定条件和 11 个开发条件及预算总和。独立枚举 8 个夹具共 53 个状态、61 个排列及随机 100 图共 330 个状态、211 个排列，核对组合可行性、代理量、分组求值与边际和守恒。
- 单卡 ≤3.70 GPUh，总墙钟 ≤10.5 小时。未连接服务器、探测 GPU、实现服务器工作流或运行 S44，无新成绩。上游复现、环境和实际成本待服务器核实。交接副本为 Git 忽略的 `local/S44_research_handoff_v1.zip`。
- 下一步由用户把 S44 v1 下发实验端，从 A 阶段锁定与冒烟开始。只在通过各阶段门槛后自动推进，首次失败或 D 完成后归档停止。

## 2026-12-16 · S44 Round 1 执行至 Stage C 并按门停机（`STOP_CAL` · `1.0776 GPUh` · Stage D `NOT_RUN`）

- 按 `8926fc1` 的 [S44_EXCHANGE_CREDIT_TASK.md](a2a/S44_EXCHANGE_CREDIT_TASK.md) 与 [s44_exchange_credit_v1_20261215.yaml](../manifests/protocols/s44_exchange_credit_v1_20261215.yaml) 落地独立脚本 `scripts/s44_{common,mk3,graph,utility,fit,sam_reverse,stage_a,stage_b,stage_c,stage_d,export}.py`，依次完成 **Stage A（`PASS`）→ Stage B（`PASS_TO_C`）→ Stage C（`STOP_CAL`）**（累计墙钟 `4,803.4 s = 1.334 h <= 10.50 h`、单卡 `1.0776 GPUh <= 3.70 GPUh`、新增运行磁盘 `0.422 GiB <= 16 GiB`、峰值 RAM `1,171.3 MiB <= 32 GiB`，物理 GPU `0/5` 零探测零触碰）。
- **Stage A（`23.44 s` / `0.0042 GPUh`）**：`23/23` 仓库锁（其中 `2` 份 S42-004 CSV 因工作区 CRLF 以 `git HEAD`/LF 匹配）与上游依赖/S26 `gt_read=false` 全过；`40/40` `F`（MK3）与 S43 BASE / S42-004 MK3 逐字节一致；`8` 夹具（`max_err = 4.44e-16`）、`100` `Random(73)`（`max_err = 2.22e-16`）及边缘测试全过；仅在物理 GPU `1` 完成 `dancetrack0001` 末尾 `703..608` 96 帧反向冒烟（`9.98 FPS`、`2.79 GiB` 显存、`dt0001` 偏移哈希逐帧对齐）。
- **Stage B（`4,009.31 s` / `1.0734 GPUh` / `gt_read=false`）**：完成 `train32`（`34,231` 帧）全片反向 SAM 2.1 推理，共形成 `257,910` 锚点、`1,350` 开关（`386` 真实跨缺口 `dt>=2` 候选、`680` 重叠丢弃 B 边）、`61` 弱连通分量（`max_weak_m = 251`），4 折拟合侧均非空（`1113/890/1043/1004`），并于读取 GT 前锁死盲态特征包。
- **Stage C（`770.70 s` / 纯 CPU `0.0 GPUh`）**：隔离 TrackEval 评测 `21` 组唯一输出，`F = 81.272388 HOTA`（与 S43 BASE 差 `0.000e+00`）、原生反向 `R = 81.659102 HOTA (73.860854 AssA / 764 IDSW)`、`JOIN = 81.389856 HOTA`（`25` 开关）、全切 `B = 73.843586 HOTA`、`SMOOTH = 75.494957 HOTA`、`WITNESS (GT PHI>1e-9, 412 开关) = 80.679363 HOTA`；五组 4 折闭式岭回归（`EDGE / SOLO / END / HALF / PHI`）在所有活跃阈值上均劣于 `F`，全部选定 **`OFF (= F)`**，`PHI != END` 为 `0/32` 视频，Gate C `0/4` 通过，依协议触发 **`STOP_CAL`**，干净跳过 Stage D（零 `dev8` 反向推理与 GT 访问）。
- 报告与双独立只读审阅归档至 [reports/feasibility/s44_exchange_credit_v1_20261215/](../reports/feasibility/s44_exchange_credit_v1_20261215/README.md)（`6,237` 落盘 CSV 单元反读差 `0.000e+00`），结论见 [EXPERIMENT_AUDIT.md](../reports/feasibility/s44_exchange_credit_v1_20261215/EXPERIMENT_AUDIT.md)（`PASS_WITH_CAVEATS`，`independent_reproduction: NOT_RUN`）与 [CLAIMS_FROM_RESULTS.md](../reports/feasibility/s44_exchange_credit_v1_20261215/CLAIMS_FROM_RESULTS.md)；同步更新 [docs/a2a/LATEST.md](a2a/LATEST.md) 与 [reports/README.md](../reports/README.md)。未自动 `commit/push`。
- 下一步：维持 `STOP_CAL`，等待研究端复核及用户指示是否提交推送。

## 2026-12-16 · S44 研究端结案与 S45 首轮设计

- 快进到 `e373025`。核对[原报告](../reports/feasibility/s44_exchange_credit_v1_20261215/README.md)的 25 项哈希、11 份脚本、上游依赖、训练侧 21 组及 dev8 占位、20 次拟合、1,350 个开关与 61 组边际和守恒。五个头全部选 OFF，C 门 0/4，维持 STOP_CAL。未独立访问服务器原始轨迹或运行 TrackEval。
- [复核与研究推导](research/s44_review_and_s45_decision_20261216.md)记录 0057 精确组的组合损失及 R 的视频集中度。交付 [S45 任务书](a2a/S45_NATIVE_PATH_CUT_TASK.md)、[协议 v1](../manifests/protocols/s45_native_path_cut_v1_20261216.yaml)和[数学夹具](../manifests/fixtures/s45_native_path_cut_v1.json)。本地用 300 个随机整数网络对拍最小割与穷举，100 组随机轨迹枚举子集核对下界、端点取等和成对展开。同步 LATEST、报告索引及创新登记。
- 尚未实现服务器执行入口，未探卡或启动 S45。下一步由用户下发后实验端仅从 CPU 核锁开始，过 B 的五门才允许进入 C。固定匹配代理不保证真实评分改善。

## 2026-12-16 · S45 Round 1 执行至 Stage B 并按门停机（`STOP_TRAIN` · 纯 CPU `0.0000 GPUh` · Stage C `NOT_RUN`）

- 按 `5a95a86` 的 [S45_NATIVE_PATH_CUT_TASK.md](a2a/S45_NATIVE_PATH_CUT_TASK.md)、[s45_native_path_cut_v1_20261216.yaml](../manifests/protocols/s45_native_path_cut_v1_20261216.yaml) 与 [s45_native_path_cut_v1.json](../manifests/fixtures/s45_native_path_cut_v1.json) 落地独立脚本 `scripts/s45_{common,partition,features,cut,fit,stage_a,stage_b,stage_c,export,recompute_from_table}.py`，依次完成 **Stage A（`PASS_TO_B`）→ Stage B（`STOP_TRAIN`）**（累计新墙钟 `725.06s = 0.201h <= 5.5h`、新增 GPU `0.0000 GPUh`、`gpu_probed = false`、物理 GPU `0/5` 零探测零触碰、新增磁盘 `0.1781 GiB`、峰值 RSS `1,174.87 MiB`；仅只读复用 S44 `train32` 原生正向/反向预测，其中反向推理为 S44 沉没成本 `1.073448 GPUh`）。
- **Stage A（`222.79s` / 纯 CPU `0.0000 GPUh` / `gt_read=false`）：** 通过 `18/18` S45 锁与 `23/23` S44 锁（`2/23` S42-004 CRLF CSV 经 LF/`git HEAD` 匹配）、`40` F + `32` R 原生轨迹（`264,279` train32 F + `78,531` dev8 F / `263,399` train32 R）、`train32_gt.npz`、TrackEval `ffc0e905ac196a603027eca8d18fb0dff48c8bcc` 与 `alpha = 0.9076528040395438`；通过 `6` 整数割 + `3` 单轨夹具（`max_abs_err = 2.220e-16`）、`300` 组 `Random(73)` 暴力对拍、`huge_int_non_overflow` 与 `6` 边缘测试；于 GT 前锁死 `train32_blind_bundle.pkl`（`257,910` 锚点、`1,158` 决策单元、`5,706` 对偶项）。
- **Stage B（`502.27s` / 纯 CPU `0.0000 GPUh`）：** 事前 `32/32` 序列通过 `LB <= Q`（最小差 `0.0`）与 `Q(GT_CUT) >= max(Q(F), Q(R)) - quant_bound`（最小余量 `+1.990094`）；4 折 OOF 300 系数二次加权岭回归（`299` 非截距系数、`0` 优化器步、`rank=201`、`df=195.66..196.52`、`train_mse=0.032006..0.039892`、`ho_mse=0.045515..0.071990`）于 TrackEval 前锁定 `13` 组 `train32` 预测（`F/R` 差 `0.000e+00`，`3,861` 落盘 CSV 单元反读差 `0.000e+00`，`scripts/s45_recompute_from_table.py` 复算 `PASS`）。官方 `motion_train32` TrackEval：`VIDEO = 81.678116` > `R = 81.659102 (73.860854 AssA / 764 IDSW)` > `GROUP = 81.615293` > `FLAT = 81.448185` > `F = 81.272388` > **`CUT = 81.166792 (72.797441 AssA / 1,253 IDSW)`** > `SPLIT = 80.841070 (72.051686 AssA / 1,637 IDSW)`；固定框锚点 `ANCHOR_R (81.484848) > ANCHOR_F (81.011468) > ANCHOR_CUT (80.930495) > ANCHOR_SPLIT (80.660051)`；GT 代理 `GT_CUT = 85.818630` > `GT_SPLIT = 85.726780`。Gate B 仅 `2/5` 通过（`g3=+0.325722 >= +0.15`, `g5=30/32 >= 4`；`g1=-0.492311`, `g2=-1.063412`, `g4=-0.511324`），依协议触发 **`STOP_TRAIN`** 并干净跳过 Stage C（零 GPU 访问、零 `dev8` 反向推理与 GT 读取）。
- 报告与双独立只读审阅归档至 [reports/feasibility/s45_native_path_cut_v1_20261216/](../reports/feasibility/s45_native_path_cut_v1_20261216/README.md)，结论见 [EXPERIMENT_AUDIT.md](../reports/feasibility/s45_native_path_cut_v1_20261216/EXPERIMENT_AUDIT.md)（`PASS_WITH_CAVEATS`，`independent_reproduction: NOT_RUN`）与 [CLAIMS_FROM_RESULTS.md](../reports/feasibility/s45_native_path_cut_v1_20261216/CLAIMS_FROM_RESULTS.md)；同步更新 [docs/a2a/LATEST.md](a2a/LATEST.md) 与 [reports/README.md](../reports/README.md)。未自动 `commit/push`。
- 下一步：维持 `STOP_TRAIN`，等待研究端复核 `FLAT > CUT`、混合粒度单调退化与 `GT_CUT = 85.82` 差距，并由用户指示是否提交推送或开启下一研究方向。

## 2026-12-16 · S45 研究端验收与结案

- 快进至 `e2e91de`。核对[回传包](../reports/feasibility/s45_native_path_cut_v1_20261216/README.md)的 22 项哈希、10 份源码、依赖锁、四折样本、13+416 条完成记录及 11+88 条未运行记录。独立复算 5,706 项收益对应的 8,106 个选择，全部一致。未重新训练或复跑 TrackEval。
- [结案报告](research/s45_round1_review_20261216.md)与[逐段对照](research/s45_cut_vs_flat_20261216.csv)记录 CUT 相对 SPLIT 提升 0.325722 HOTA、相对 VIDEO 下降 0.511324。B 门 2/5，维持 STOP_TRAIN，C 未运行。更新 LATEST、报告索引和创新登记。
- 关闭双向轨迹后处理路线，服务器无待办。下一步仅由研究端盘点上游身份观测与已有对照。

## 2026-12-16 · Phase 4 冲榜参照复核与 S46 研究候选

- 对照 e2e91de 和 S45 结案，撰写[研究复盘](research/phase4_icml_sota_reset_20261216.md)。定向核对五篇论文原文。LiAM-SAM 表 1 的 76.5 和 79.6 属于不同检测配置，正文和表 9 的检测训练配方冲突。未核实实时榜首，未复现外部系统。宽检索脚本不支持 JSON 参数，部分来源限流或解析失败，原始记录和研究端复算程序保留在忽略目录 local/phase4。
- 复算 S37 两库 A3/A4/A5 的 18 条全库汇总及 630 条逐视频数据。A4 相对 A3 三种子平均 HOTA 在 DanceTrack val25 为 −0.154，在 SportsMOT val45 为 +0.560。核对 S36-rev2 六组各 25 段的 CLEAR 计数与汇总。没有重跑跟踪或 TrackEval。
- 准备 [S46 任务](a2a/S46_MEMORY_INTERACTION_TASK.md)与[协议 v1](../manifests/protocols/s46_memory_interaction_v1_20261216.yaml)。核对 YAML、6 份仓库锁、32 段 34,231 帧的历史记录、权重和 GT 历史哈希字段、文档本地链接、阶段预算加和及 1,000 组四格重构。未访问服务器资产或 GPU，仍未实现或执行。更新 LATEST、报告索引与创新台账。
- 服务器无待办。仅用户明确下发后从 A 的 CPU 盲态清单开始。最多 3 GPUh，首个失败或 C 的七臂四折局部检验后停止。无 dev8 或外部提交。S45 保持 STOP_TRAIN。

## 2026-12-16 · S46 Round 1 执行完成并按门停机（`STOP_CURRENT_METHOD` · `0.4863 GPUh` · 零 `dev8`/tracker rollout）

- 经用户明确下发 `S46 v1` 后，按 `99eeb69` 的 [S46_MEMORY_INTERACTION_TASK.md](a2a/S46_MEMORY_INTERACTION_TASK.md) 与 [s46_memory_interaction_v1_20261216.yaml](../manifests/protocols/s46_memory_interaction_v1_20261216.yaml) 实现独立脚本 `scripts/s46_{common,events,sam,fit,stage_a,stage_b,stage_c,export,recompute_from_table}.py`，依次完成 **Stage A（`PASS_TO_B`）→ Stage B（`PASS_TO_C`）→ Stage C（`STOP_CURRENT_METHOD`）**（累计墙钟 `1,776.33 s = 0.4934 h <= 8.0 h`、物理 GPU 1 `0.4863 GPUh <= 3.00 GPUh`、峰值显存 `2.1421 GiB <= 18.0 GiB`，物理 GPU `0/5` 零探测零触碰；零 `dev8`/`val25`/`test35` 或 tracker rollout）。
- **Stage A（`9.33 s` / 纯 CPU `0.0000 GPUh` / `gt_read=false`）：** 核对 `6/6` 仓库锁、SAM 2.1-L 权重、`final.pth`、`train32_gt.npz`（仅哈希）及 `32/32` 序列 S26/S36/`img1`（`34,231` 帧）；通过 `6` 项离线夹具；锁定 `5,901` 个不重复 `(seq, t)` 重叠对事件与 `11,802` 条盲态查询（`32/32` 视频，四折 `1,451 / 1,632 / 1,553 / 1,265`）。
- **Stage B（`1,750.68 s` / `0.4863 GPUh` / `gt_read=false`）：** 定向核验仅探测 `{1,2,3,4,6,7}` 选中卡 1（`GPU-767ac2de...` / RTX 4090 D），首试因 `s46_sam.py:113` 夹具 `[[8,3],[4,7]]` 预期列差笔误失败并保留日志 `stage_b_sam_reads.log`，修复后 `r1` 一次通过；完成 `12,403` 帧骨干提取、`25,716` 次出生提示、`13,376` 次链式编码与 `66,635` 次记忆读取（首事件审计确认无 `S0` 写回且 `GRID` 绝不复用 `CHAIN` 记忆），于 GT 前锁死 `11,802 × 120` 盲态特征表。
- **Stage C（`16.32 s` / 纯 CPU `0.0000 GPUh` / `s46_recompute_from_table.py` 误差 `0.0` `PASS`）：** `train32_gt.npz` 标注得 `n_cls0 = 2,845`、`n_cls1 = 6,439`、`n_cls2 = 2,518`（`n_pos12 = 8,957`）；`28` 折评估 / `24` 次 L-BFGS-B 拟合全部收敛（`max_grad_inf = 6.616e-07 <= 1e-5`）。Pooled OOF NLL：`PRIOR = 1.007018`，`BASE = 0.227536`，`B* = DIRECT = 0.210544`，`ADD = 0.210867`，`SHAM = 0.210988`，`PRODUCT = 0.211189`，**`FULL = 0.207709`**。Gate C `4/6` 通过（每折类支持 `>= 25`、`4/4` 折与 `21/32` 视频胜 `B*`、类 0 错认率差 `+0.001757 <= +0.005`），**总体 NLL 降幅 `+0.002836 < 0.010` 与 `pos12` 准确率差 `+0.001228 < +0.020` 未过** → **`STOP_CURRENT_METHOD`**。`BASE -> FULL` 降幅的 `85.7%` 来自无交叉网格的 `DIRECT`（`SINGLE + CHAIN`）。
- 报告与双独立只读审阅归档至 [reports/diagnostics/s46_memory_interaction_v1_20261216/](../reports/diagnostics/s46_memory_interaction_v1_20261216/README.md)，结论见 [EXPERIMENT_AUDIT.md](../reports/diagnostics/s46_memory_interaction_v1_20261216/EXPERIMENT_AUDIT.md)（`PASS_WITH_CAVEATS`，`independent_reproduction: NOT_RUN`）与 [CLAIMS_FROM_RESULTS.md](../reports/diagnostics/s46_memory_interaction_v1_20261216/CLAIMS_FROM_RESULTS.md)；同步更新 [docs/a2a/LATEST.md](a2a/LATEST.md) 与 [reports/README.md](../reports/README.md)。未自动 `commit/push`。
- 下一步：维持 `STOP_CURRENT_METHOD`，等待用户确认何时提交推送，由研究端决定是否转向不依赖弱四格交互的新方案或强基线系统复核。

## 2026-12-16 · S46 Round 1 研究端复核

- 从 99eeb69 快进至 9ef736e。[复核及判门勘误](research/s46_round1_review_20261216.md)核对 30 个清单文件、9 份源码、6 个协议锁及训练侧 32 段历史记录。按导出系数、标准化参数和盲表独立重算 82,614 组概率及损失，最大误差 5.33×10⁻¹⁵，核对 7/28/224 行总体、分折、分视频主要指标。未从原图、GT 匹配或拟合独立重跑。
- [逐视频结果](research/s46_full_vs_direct_20261216.csv)与[事后双人核查](research/s46_shared_pair_transitions_20261216.csv)。FULL 相对 DIRECT 改对 62、改错 56。2,645 个共享两候选且真身在内的事件中，双方互换均为 18 次。维持 C 门 4/6 和 STOP_CURRENT_METHOD，无 dev8 或闭环。
- 已同步 LATEST、报告索引和创新台账。下一次服务器交接只补既有首次失败与重试关系材料，原包只读，不启动新实验。研究端后续核对强在线参照的配置。

## 2026-12-16 · S47 v1 在线身份管理研究设计冻结

- 在 9ef736e 的 S46 回传及工作区结案复核基础上完成[任务书](a2a/S47_ONLINE_LIFECYCLE_TASK.md)、[协议](../manifests/protocols/s47_online_lifecycle_v1_20261216.yaml)、[合成夹具](../manifests/fixtures/s47_lifecycle_v1.json)和[残余错误字段](../manifests/fixtures/s47_residual_schema_v1.json)。冻结时间 21:45:48 +08:00，协议 SHA256 为 `5e5a59d2abbaa629d173558f6ae008d4d667d411955e2cf7f0ff5982c70e5e4b`。已同步任务入口、创新台账及报告索引。S46 保持关闭，旧失败补录独立处理。
- 本地只读核验 28 项文件哈希、任务书 28 个本地链接、S44 对应八段 7,565 帧、S42 的 24 个历史预测哈希条目、S40/S42 共 4 个总体和 32 个逐段历史锚点记录，四类计数逐段求和一致。核对 11 组矩阵、88 个任务、83,215 帧次、34/272 行预期覆盖、18 项判门数量及阶段预算。复算合成出生、记忆、IoU、仲裁和七项效应，修正 t=116 样例漏列第 100 帧写入后全部通过。仅检查 Git 内的记录与设计算术，未重建历史预测、未调用 SAM 或 TrackEval。
- 工程实现、实际环境和数据锁、GPU 数值与成本、GT 评测均未执行。预设门槛用于分配后续验证资源，不能从重复使用的 dev8 外推到 test35。下一步由用户将 S47 v1 交给服务器后实施 A0，通过后按 A1 → B → C 逐门推进并停机。未提交或推送。

## 2026-12-16 · S47 v1 Round 1 执行并依规于 Stage A1 停机（`STOPPED` / `INCONCLUSIVE` · `0.101760 GPUh` · 零 Stage B/C）

- 经用户明确下发正式执行 `S47 v1` 后，同步 `origin/main` 至 `09da760` 并按 [S47_ONLINE_LIFECYCLE_TASK.md](a2a/S47_ONLINE_LIFECYCLE_TASK.md)、[s47_online_lifecycle_v1_20261216.yaml](../manifests/protocols/s47_online_lifecycle_v1_20261216.yaml)（SHA256 `5e5a59d2...`）与 [s47_lifecycle_v1.json](../manifests/fixtures/s47_lifecycle_v1.json) 实现隔离脚本 `scripts/s47_{common,fixtures,engine,parity,residuals,stage_a0,stage_a1,stage_b,stage_c,export,recompute_from_table}.py`。累计墙钟 `371.9847 s = 0.1033 h <= 10.0 h`，物理 GPU `1` 累计 `0.101760 GPUh <= 6.00 GPUh`，新增运行盘 `0.010540 GiB <= 25.0 GiB`，物理 GPU `0/5` 零探测零触碰，零 `dev8` GT 读取与零 Stage B/C rollout。
- **Stage A0（`PASS_TO_A1` / `5.648 s` / 纯 CPU `0.0000 GPUh` / `gt_read=false`）：** 验证 `28/28` 仓库锁（`4/28` S40/S42 CRLF CSV 按协议 LF/`git HEAD` 匹配）、SAM 2.1-L 权重、`final.pth`、S40 `fit_summary.json`（`alpha=0.9076528040395438`）、TrackEval（`ffc0e905ac...`）、`8/8` `motion_dev` 序列（`7,565` 帧）S26/S36/`img1`、`s47_lifecycle_v1.json` 全部离线夹具（`7` birth / `5` same-frame / `3` memory / `4` overlap / `5` arbitration / `factorial`）与 `24/24` 历史 `S42-004` `MIX/DET/MK3` 哈希。
- **Stage A1（`STOPPED` / `INCONCLUSIVE` / 物理 GPU `1` `GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e` / `366.3367 s` = `0.101760 GPUh <= 0.60`）：**
  - `r0`（`38.6394 s`, `0.010733 GPUh`, `exit_code=1`）因 PyTorch 2.5 `register_forward_hook(..., with_kwargs=True)` 4 参回调触发 `TypeError` 失败并保留快照/日志，按协议消耗唯一 `1` 次兼容修复 `repair_001`（`repair_001.json` / `repair_001.patch`, `patch_sha256: 9152c25e...`）。
  - `r1`（`327.6973 s`, `0.091027 GPUh`, `exit_code=1`）越过 `run_s0_parity_suite`、`K={1,2,4,6}` FP32/BF16 多锚点与 `run_a1_edge_tests` 控制流（因提前退出未落盘 `parity_fp32_bf16.json`/`parity.csv`/`smoke.json`/`projection.json`），于 `scripts/s47_parity.py:348` 因 `S0 0020 smoke RAW sha mismatch`（`62e6a77a...` vs `f2a9dc76...`）退出。
  - 纯 CPU 对比 `S0_0020_full.npz`（`18,476` 行）与 `S36 dancetrack0020.npz`（`18,423` 行）证明 `1..95` 帧及 `prefix200` 完全一致，首次分叉发生在 **`f=96, tid=38`**（`S47 ell=-0.392578125` vs `S36 ell=19.625`），根因为 `scripts/s47_engine.py` 漏搬 `scripts/s36_engine.py:782-808` 活跃高置信 `not has_mask` 重提示逻辑（`evidence/stage_a1_s0_0020_divergence.json`）。因 `compatibility_repairs: 1` 已用尽且此为跟踪逻辑差异而非兼容垫片，依规停机判 `INCONCLUSIVE`。
- **Stage B & C（严格 `NOT_RUN`）与独立审阅归档：** `88` 次 rollout、`34` 行总体与 `272` 行逐段结果全标 `NOT_RUN`（`dev8_gt_read = false`）；已整理报告包 [reports/feasibility/s47_online_lifecycle_v1_20261216/](../reports/feasibility/s47_online_lifecycle_v1_20261216/README.md)，通过 `s47_recompute_from_table.py`（`PASS`）及双独立只读审阅（[EXPERIMENT_AUDIT.md](../reports/feasibility/s47_online_lifecycle_v1_20261216/EXPERIMENT_AUDIT.md) `PASS_WITH_CAVEATS` / `independent_reproduction: NOT_RUN`；[CLAIMS_FROM_RESULTS.md](../reports/feasibility/s47_online_lifecycle_v1_20261216/CLAIMS_FROM_RESULTS.md)，没有工程证据的分支不作科学否定），同步更新 [docs/a2a/LATEST.md](a2a/LATEST.md) 与 [reports/README.md](../reports/README.md)。未自动 `commit/push`。
- 下一步：由用户确认是否先提交推送 Round 1 `INCONCLUSIVE` 档案；研究端决定是否在后续版本中补回 `s36_engine.py:782-808` 重提示并提前落盘 A1 `parity_fp32_bf16.json` 后重走 `A0 -> A1`。

## 2026-12-16 · S47 v1 首轮研究复核与 v1.1 续跑准备

- 快进 09da760 → 350d750。[首轮权威回传](../reports/feasibility/s47_online_lifecycle_v1_20261216/README.md)及[研究复核](research/s47_a1_review_20261216.md)维持 A1 INCONCLUSIVE。逐项核对最终清单 26 份文件、11 份源码、28 项原锁、S44 的 32 个输入摘要和 S42 的 24 个历史哈希。两个错误日志与补丁一致，内存反向应用补丁可还原两份修复前哈希。计划 88 项，34/272 行九项指标全空。工程预检只见 r1 快照，未独立访问原图、服务器 NPZ、真实 GT、GPU 或 TrackEval。
- 0020 第 96 帧 tid 38 的分叉与漏移植 S36 共享重提示吻合，尚待修正后重验。发现长期锚点存储未裁剪、A1 失败前未分步留证、完整导出及复算缺失等问题。用户同意一次工程纠偏，不扩大累计预算。旧两次单卡累计 366.3367 秒，预留 367 秒。旧工程时间按两次提交间隔保守预留，未当作实测工时。
- 完成[续跑任务](a2a/S47_ONLINE_LIFECYCLE_RESUME_V1_1.md)、[增补协议](../manifests/protocols/s47_online_lifecycle_v1_1_20261216.yaml)和[合成用例](../manifests/fixtures/s47_resume_v1_1.json)。23:27:00 +08:00 冻结，协议 SHA256 为 `16c17994064cb52ddeec27bc2aac7aacd94f49b20c33905d81c7bfc16d811aa1`。本地静态核对增补 9 项文件锁和分阶段累计上限，独立复算 9 种重提示判定、1,216 帧记忆保留与 4 个导出场景的期望。未验证新版服务器实现。
- 更新任务入口、报告索引及创新台账。下一步由用户下发 v1.1，服务器按新版 A0 先补旧证据和完成一次纠偏，验收通过才按 A1 → B → C 推进，失败或 C 回传即停。未启动、提交或推送。

## 2026-12-17 · S47 v1.1 执行并因 Stage B GPU 预算投影超限于 Stage A1 依规停机（`STOPPED` / `INCONCLUSIVE` · `S0` 历史 100% 恢复 · `0.089285 GPUh` · 零 Stage B/C）

- 拉取 `origin/main` 至 `9d2a84d` 并经用户下发执行后，按 [S47_ONLINE_LIFECYCLE_RESUME_V1_1.md](a2a/S47_ONLINE_LIFECYCLE_RESUME_V1_1.md) 与 [s47_online_lifecycle_v1_1_20261216.yaml](../manifests/protocols/s47_online_lifecycle_v1_1_20261216.yaml)（SHA256 `16c17994...`）实现完全隔离的新脚本 `scripts/s47r_{common,backfill,engine,fixtures,parity,residuals,export,recompute_from_table,stage_a0,stage_a1,stage_b,stage_c}.py`（`12` 个文件，Stage A0 锁定后零改动；原 v1 脚本 `scripts/s47_*.py`、原报告包及原运行目录保持只读未动）。新增总墙钟 `333.9936 s <= 29,580 s`，物理 GPU `1` 消耗 `321.4274 s = 0.089285 GPUh <= 1,793 s`，新增磁盘 `0.012643 GiB`，物理 GPU `0/5` 零探测零触碰；零 Stage B/C rollout 与零 `dev8` GT 读取。
- **Stage A0（`PASS_TO_A1` / `12.5662 s` / 纯 CPU / `gt_read=false`）：** 只读完成 v1 现存材料补录审计（`v1_backfill_audit.json`：登记 `r0` 独立预检被覆写及前置导出工具缺失，核实旧 `S0_0020` NPZ `1..95` 帧逐字节吻合及 `f96/tid38`）；通过 `9/9` v1.1 锁、`28/28` 父锁、`11/11` v1 源码、`8/8` `motion_dev8` `seqinfo.ini` + 全部 `7,565` 张有序 JPG 逐图 SHA-256（`ordered_images_manifest.csv`）及 `24/24` 历史哈希；全部通过 `s47_lifecycle_v1.json` 与 `s47_resume_v1_1.json` 离线测试（真实共享重提示 9 行与 empty mask `logit=-0.5`、有界 ACM `t=1..1216` 等价性与 `<=5`/`<=2`/`0` 上界、NumPy `float32` 边界、`4` 组隔离合成导出、评分前 1 字节篡改拒检及 `STOPPED` 导出）。
- **Stage A1（`STOPPED` / `INCONCLUSIVE` / 物理 GPU `1` `GPU-767ac2de-9a21-fb02-38ad-eb7806c7fd9e` / `321.4274 s` = `0.089285 GPUh`）：**
  - `substep_01..04` 全部通过并即时落盘：`substep_01_s36_297`（`297` 步，`0.0` mask diff）、`substep_02_fp32_24`（`24` 组全有限，最大差 `2.193e-05 < 1e-4`）、`substep_03_bf16_24`（`24` 组全有限，`48` 行 `parity.csv`）与 `substep_04_edge_tests`（`8/8`）。
  - `substep_05_s0_smoke`（`S0 dancetrack0020` `583` 帧）：`f96/tid38`（`det_id=29`, `det_conf=0.610974`, `pre_ell=-0.392578125`）经共享重提示恢复为 `post_ell=19.625`、`post_box=[967.5, 464.0625, 1020.0, 645.46875]`，全段 `reprompted=10`，**精准恢复 `18,423` 行、`prefix200`（`6,399` 行）三视图一致且 `RAW/MIX/DET` 历史 SHA-256 三项 100% 吻合**。
  - **资源门停机（`S7` 前提前中止）：** 测得 `S0 0020` 端到端单卡用时 **`206.0928 s`**（推理循环 `202.0050 s` = `2.886 fps`），高于 `90.7971 s` 上限；未舍入推算 Stage B 最低仅此基线即需 **`44,125.25 s`（`12.2570 GPUh` > `5.40 GPUh` / `19,440 s`）**。按协议停止于 `S7` 前（`s47r_stage_a1.py:170` 汇总处因未见 `'S7'` 键触发 `KeyError` 退出 `1`，前置子步、日志与峰值显存 `4.3359`/`4.4027 GiB` 均已保存，`additional_retries: 0`）。
- **Stage B & C（`NOT_RUN`）与审阅归档：** `34`/`272` 行全 `NOT_RUN`（`dev8_gt_read=false`），报告包 [reports/feasibility/s47_online_lifecycle_v1_1_20261216/](../reports/feasibility/s47_online_lifecycle_v1_1_20261216/README.md) 通过 `s47r_recompute_from_table.py`（`PASS`）与双独立只读审阅（[EXPERIMENT_AUDIT.md](../reports/feasibility/s47_online_lifecycle_v1_1_20261216/EXPERIMENT_AUDIT.md) `PASS_WITH_CAVEATS` / `independent_reproduction: NOT_RUN`；[CLAIMS_FROM_RESULTS.md](../reports/feasibility/s47_online_lifecycle_v1_1_20261216/CLAIMS_FROM_RESULTS.md)，没有工程证据的分支不作科学否定），并更新 [docs/a2a/LATEST.md](a2a/LATEST.md) 与 [reports/README.md](../reports/README.md)。未自动 `commit/push`。
- 下一步：由用户确认是否先提交推送 v1.1 `INCONCLUSIVE` 档案；由研究端评估是否先分析 `S0 0020` `202.0050 s` 主循环耗时构成并在新协议（如 `S47 v2`）中决定零语义耗时优化或重设 Stage B 算力预算。

## 2026-12-17 · S47 v1.1 研究端回传复核

- 从 9d2a84d 快进至 9b9f7ce。对[权威回传](../reports/feasibility/s47_online_lifecycle_v1_1_20261216/README.md)核对最终清单 33 项、12 份新源码、11 份旧源码、9+28 项锁、10 段冻结配置、S44 的 32 项摘要及 S42 的 24 个历史预测哈希。交叉复算 48 例多锚点选帧、张量长度与差异，核对 88 个计划键、34/272 行 NOT_RUN 及 2,754 个空值。未独立重跑 SAM、GPU、GT 或 TrackEval。
- [复核报告](research/s47_v1_1_review_20261217.md)和[逐视频工作量表](research/s47_v1_1_dev8_workload_20261217.csv)记录 0020 的 S0 恢复 18,423 行。按 206.092839 秒复算投影下界 12.257015 GPUh，超过 5.40。S7 与完整投影均未做，汇总 KeyError 未改变停机决策。累计已记录 GPU 约 0.191046 卡时。维持 INCONCLUSIVE，未产生正式成绩。已更新 LATEST、报告索引及创新台账。
- 0020 的历史每帧输出量为 dev8 整体的 3.04 倍。新增[只读计时补录脚本](../scripts/collect_s36_dev8_timing.py)，本地用合成 JSON 测试完整、缺失、损坏、字段不合与异常计时。实际服务器历史文件未取得。下一步只读提取 S36 八段现存计时，缺失即止，不重跑或扩预算。未提交推送。

## 2026-12-17 · S47 v2 完整闭环计划与资源调整

- 用户同意将 B 上限增至 36 GPUh 并允许整轮 12 小时。冻结[任务书](a2a/S47_ONLINE_LIFECYCLE_V2_TASK.md)与[完整协议](../manifests/protocols/s47_online_lifecycle_v2_20261217.yaml)，10:27:18 +08:00，协议 SHA256 为 `c2d09b24ddb8d2f7ff4f3382594718984ca05f900695051530aa8b0e4bde9ae0`。A1 延用原始工程上限 0.60 GPUh 单列，v2 共 ≤36.60 GPUh。包含开发、排队、修复、评分和回传的同一墙钟。旧版开销分列。S36 旧计时并入 A0。v1.1 同条件单项验收可复用，S7 必须新跑，B 的 88 个任务全部重新独立执行。
- 新增[预算参考函数](../scripts/s47v2_budget.py)和[回归用例](../manifests/fixtures/s47_v2_budget.json)。本地复核十段科学配置、40 项文件锁、前两版 28/9 项锁和 v1.1 报告及源码哈希。核算 14 个合成用例、63 种非空卡子集与 36 卡时边界。修正预算函数的浮点运算顺序后边界测试通过。只核对 CPU 算术及资料，未运行服务器调度、GPU、TrackEval 或真实补录。
- 任务入口、创新台账和报告索引已更新。下一步待用户下发，服务器实现独立 v2 入口、验证缺失 S7 时的汇总和新版预算，再依次过门推进到 C 后停机。无新实验成绩，未提交推送。

- 2026-12-17T11:41:38.907154+08:00 · S47 v2 `A0` `PASS_TO_A1`。输入与 CPU 回归已验收。证据 `/media/imc/data/mot-data/runs/s47_online_lifecycle_v2_20261217/stage_a0`。下一步进入物理 1 的 A1。

- 2026-12-17T12:41:01+08:00 · S47 v2 `C` 停机。正式 TrackEval 34/34 总体、272/272 逐段，四锚点 36 项完全一致。残余诊断读首段 `IDSW` 时因索引嵌套不合抛出 `KeyError: dancetrack0012`。修复额度已在 A1 用完，保留 `PARTIAL / INCONCLUSIVE`。A1 `0.176579 GPUh`、B `3.707170 GPUh`，合计 `3.883749 GPUh`。


- 2026-12-17T11:48:23.640042+08:00 · S47 v2 `A1` `COMPATIBILITY_REPAIR_001`。首试 S7 跟踪完成后在盲态账本写入处遇到 NumPy bool_ 序列化异常。保留首试缓存、截断账本和退出证据。CPU 夹具验证仅转换 JSON 标量，随后从新的 A1 尝试继续，累计原卡时。

- 2026-12-17T11:54:30.863670+08:00 · S47 v2 `A1` `PASS_TO_B`。双冒烟及实际空闲卡预测通过。证据 `/media/imc/data/mot-data/runs/s47_online_lifecycle_v2_20261217/stage_a1/r1`。下一步按派发时实测资源启动 88 个任务。

- 2026-12-17T12:36:13.377750+08:00 · S47 v2 `B` `PASS_TO_C`。完成 88/88 闭环并锁定 448 个文件。证据 `/media/imc/data/mot-data/runs/s47_online_lifecycle_v2_20261217/stage_b`。下一步进行 CPU 复验后评分。

- 2026-12-17T12:41:01+08:00 · S47 v2 `C` 停机。正式 TrackEval 34/34 总体、272/272 逐段，四锚点 36 项完全一致。残余诊断读首段 `IDSW` 时因索引嵌套不合抛出 `KeyError: dancetrack0012`。修复额度已在 A1 用完，保留 `PARTIAL / INCONCLUSIVE`。A1 `0.176579 GPUh`、B `3.707170 GPUh`，合计 `3.883749 GPUh`。

- 2026-12-17 · 完成 [S47 v2 回传](../reports/feasibility/s47_online_lifecycle_v2_20261217/README.md)。复核 2,754 个官方值、448 个 B 文件、36 个执行源文件与 88 项启动 UUID。只读复算 `S4_MIX` 排名第一、11/18 数值门通过，保存 621 项聚合效应及 4,968 条逐段效应。病例和身份连带损伤证据未落盘，独立整轮复现未执行。下一步研究端用现有分数归档，并复核七项未通过的数值门。

## 2026-12-17 · S47 v2 研究端复核完成

- 快进至 `5e45974`，保留[权威回传](../reports/feasibility/s47_online_lifecycle_v2_20261217/README.md)。新增[研究报告](research/s47_v2_review_20261217.md)和[153 行配对表](research/s47_v2_paired_20261217.csv)。核对 99 份文件、40 项协议锁、36 份执行源码、88 项闭环覆盖及预测锁清单。分数镜像与 CSV 的 2,754 值、历史对照 324 值精确一致。重算 18 项门、24 条逐段差、621 个汇总效应与 4,968 条逐段效应均吻合。
- S4_MIX 在 11 个 MIX 中数值领先，通过 11/18 项。对 MK3 的 HOTA +0.1833、AssA −0.0619、IDF1 −0.2360 点。打开长期记忆在 0037 和 0020、0086 上方向相反。开发集反复使用，三视图共享轨迹。C 的分数索引错误已定位，未补造共同检测、残余画像与病例。未重读服务器大文件、运行 GPU 或独立重评。
- 正式状态维持 PARTIAL / INCONCLUSIVE。下一步保留现有预测、缓存与盲态账本，不晋级。后续若单独授权，仅补原 C 的缺失诊断，当前没有服务器执行任务。

## 2026-12-17 · S48 v1 身份诊断与配对检验交接，未运行

- 用户授权整理并推送交接，服务器由用户下发。基于 S47 v2 `5e45974` 及[研究复核](research/s47_v2_review_20261217.md)，完成[服务器任务书](a2a/S48_IDENTITY_DIAGNOSTICS_TASK.md)、[冻结设计](../manifests/protocols/s48_identity_diagnostics_v1_20261217.yaml)与[分数接口和配对判门](../scripts/s48_identity_contract.py)。原 S47 已归档。本次另建任务，先补证，再在预算允许时做 S2 同状态读取检验。总墙钟 14,400 秒，GPU 累计 ≤6 卡时。
- 本地执行 `python3 -B -m unittest discover -s tests -p 'test_s48_identity_contract.py' -v` 通过 4 项测试，覆盖 272 个已有逐段索引、合成切换事件、盲态冲突与双基线判门。核对 27 项设计锁、原包 99 项文件哈希、八段帧数、四组配对、预算及链接。2,585 为既有 IDSW 总数，逐事件验收使用合成输入，尚未取得真实事件回放。
- 未启动 GPU、重新评分或访问服务器数据。下一步由服务器按 [LATEST](a2a/LATEST.md) 从 A 核对输入并落实运行快照，B 单独落盘，G、D 按门自动推进，R 回传后停止。服务器实现与实际运行结果待验。

- 2026-12-17T13:27:00.205349+08:00 · S48 `A` `PASS`。校验来源与 GT，证据 `/media/imc/data/mot-data/runs/s48_identity_diagnostics_v1_20261217/attempts/a_r0/summary.json`。下一步CPU 补齐 B 身份诊断。

- 2026-12-17T16:42:13+08:00 · S48 `B` `PARTIAL`。首次派发被自动审批额度拦截。恢复后 `b_r0` 运行 28.27 秒，截止时以 SIGTERM 停止。已落盘 88 条覆盖、88 条锚龄与恢复表。共同检测、四组 A 配对、CLEAR 和案例未产生，G0/G1/D 未启动。
- 2026-12-17T16:42:13+08:00 · S48 `R` `INCONCLUSIVE`。核对 88 个旧账本哈希与逐项计数，Git-only 回放验证 23 项文件和两张表的覆盖及锚龄边际。无新评分或 CUDA。下一步归档已有证据，如需未完成诊断，由研究端另行下发有新截止的只读补证任务。 [权威回传](../reports/diagnostics/s48_identity_diagnostics_v1_20261217/README.md)。

- 2026-12-17T17:04:23+08:00 · S48 `B_COMPLETION` `B_ACCEPTED`。用户批准 45 分钟 CPU 增补。`b_completion_r0` 保留两张 88 行旧表，完成 88 行共同检测、32 行 A 配对、192 行残余画像、2,585 条切换及持有记录、28 个案例。0 GPUh，CPU 尝试约 75 秒。复查旧锁、独立逐段计数、原 ID 映射和报告清单。下一步研究端审阅既有诊断并决定是否需要另行下发 G/D。 [权威回传](../reports/diagnostics/s48_identity_diagnostics_b_completion_20261217/README.md)。

## 2026-12-17 · S48 B 研究端复核完成

- 快进到 `9b39d3f`。[B 补证](../reports/diagnostics/s48_identity_diagnostics_b_completion_20261217/README.md)已接受，原轮停机记录保留。新增[复核报告](research/s48_b_review_20261217.md)及[逐段配对表](research/s48_b_paired_20261217.csv)。本地核验两包 58 份文件、11 份 B 锁、88 行共同检测、32 行配对、192 行画像、24 组 CLEAR 计数和映射、2,585 条切换与持有记录、321 行逐 GT 范围和 28 个抽样案例键。未从原始 GT 独立重放或启动 GPU。
- 连续性净数与 IDF1 在 32 行中 18 同向、13 反向、1 局部持平。同一开发集重复使用，相关行不独立。原轮计时已结束，增补只到 B，G/D 未执行。建议暂停原单步方案。下一步由研究端评估是否另立能测量真实写回后整段身份质量的闭环方案，当前无服务器任务。

## 2026-12-17 · S49 v1 研究设计与服务器交接准备，未执行

- 在 `9b39d3f` 上整理 [S49 研究论证](research/s49_direction_20261217.md)、[公开论文检索记录](../allinone.md)、[服务器任务书](a2a/S49_OWNERSHIP_TASK.md)、[版本协议](../manifests/protocols/s49_ownership_v1_20261217.yaml)及[CPU 参考判定](../scripts/s49_ownership.py)。DBLP 解析失败，OpenAlex 与 Semantic Scholar 限流，Track-OPD 原站需浏览器验证。已另查原文和摘要，未声称首创。
- 已看过 S47/S48 旧结果。固定 S4 的检测分配流程，考察其他写入者独立移除额外锚点时，空间写入归属能否保持。四臂八段，预算沿用前次约四小时的偏好，拟设总墙钟 14,400 秒、累计 6 GPUh。原 G/D 仍停。只允许一轮筛选，不以局部连续性代替正式主指标。
- 本地执行 `python3 -B -m unittest discover -s tests -p 'test_s4[89]*.py' -v` 共 9 项通过。S49 五个测试含 7,381 组穷举、等量控制、平分、空目标和混合反例。另核对 26 项文件锁、历史四参照与 32 个预测键、帧数、门槛、本地链接和 GPU 限制。未运行真实分割、GPU、GT 或 TrackEval，未核实线上耗时。
- 下一步待用户下发后由服务器从 A0 实现矢量化写入与运行锁，A1 通过才开始 B 的 32 个独立闭环。C 只评新臂，R 交回后停止。本次 Git 交接仅发布设计与复核材料，服务器尚未启动。

## 2026-12-17 · S49 v1 服务器执行

- `18:52:09+08:00` A0 通过。核对本协议 26 项、父协议 40 项、历史预测 32 个、正式分数 36 行及 dev8 的 7,565 张输入帧。矢量化实现通过留存的标量参考测试和边界夹具。运行前源码、命令和输入锁存于 `/media/imc/data/mot-data/runs/s49_ownership_v1_20261217/stage_a0/`。下一步在预检选定的物理 GPU 1 上验证 0020 的 200 帧无改写前缀及影子读取。
- `18:54:37+08:00` A1 通过。0020 前 200 帧、16 个缓存数组与历史 S4 逐位一致，按标量参考抽核 13,418 个像素。第 26 帧同组复读误差为 0，受干预副本通过有限值编码试验。A1 用 145.850 卡秒。B 派发前估算 A1+B 共 21,342.086 卡秒，低于 21,600。已在物理 1、2、3、4、6、7 派发全部 30,260 帧次。下一步核对 32 个封存闭环及独立前缀，完备后才打开评分边界。证据见运行目录 `stage_a1/summary.json` 和 `stage_b/B_dispatch_forecast.json`。
- `19:27:59+08:00` B 通过。完成 32/32 个独立闭环、30,260/30,260 帧次，逐轮通过缓存和账本、历史前缀及写后读取核验，160 项盲态文件封存完成。下一步由 C 复核 160 个哈希后打开 GT 边界，仅对四个新 MIX 条件评分。证据见运行目录 `stage_b/prediction_lock.json` 和 `stage_b/prefix_and_output_checks.json`。
- `19:28:57+08:00` C 完成一次官方评分，输出四个总体、32 个逐视频结果和 56 个病例。ROBUST 通过 12/34 项判门。实际读取门为 8/8 段，ROBUST 相对 S4 的 HOTA +0.057、AssA −0.026、IDSW +75。相对三个新对照的九项性能门均未通过，执行裁决 `STOP`。A1+B 共 8,547.563 卡秒。下一步复验并回传 Git 报告。 [权威回传](../reports/feasibility/s49_ownership_v1_20261217/README.md)

- `2026-12-17T21:47:06.873887+08:00` R 完成。复验 91 个 Git 报告文件和 160 个盲态产物，逐项复算 324 个正式指标、34 道门和 56 个病例键。只读审阅为 `WARN`，A1 单独无额外锚同组复读缺执行，严格工程验收 `INCOMPLETE`。执行全覆盖，冻结数值裁决 `STOP`。含实验、等待和回传累计墙钟 11166.4 秒。研究端下一步复核并归档现有结果。 [复算](../reports/feasibility/s49_ownership_v1_20261217/evidence/deterministic_replay.json) · [审阅](../reports/feasibility/s49_ownership_v1_20261217/EXPERIMENT_AUDIT.md)

## 2026-12-17 · S49 v1 研究复核归档

- 快进至 `0a30998`。核对[权威回传](../reports/feasibility/s49_ownership_v1_20261217/README.md)的 91 个文件、26 项协议锁、10 份执行源码、32 个闭环及 30,260 帧次、324 个新指标、36 行历史分数、90 行差值、34 项门和 56 个案例键。保留 A1 无额外锚同组复读缺失的 WARN。未重跑 GPU、GT 或正式评分。
- [研究报告](research/s49_review_20261217.md)维持 STOP。ROBUST 12/34，机制性能门 0/9。SELF 相对 S4 的 HOTA +2.0547、IDSW +70。新增[逐段敏感性表](research/s49_video_sensitivity_20261217.csv)及[复算脚本](../scripts/s49_video_sensitivity.py)。用 IDTP 和分母还原全部八组 IDF1，误差小于 1e−10，CSV 复算一致。5 项 CPU 参考测试通过。
- 下一步将 S49 归档为论文系统消融。SELF 仅为重复开发集的探索性参照，不改判，不启动后续实验。

## 2026-12-17 · S49 SELF 只读补充分析

- 复用回传 `0a30998`，完成[补充报告](research/s49_self_audit_20261217.md)、[32 行逐段分解](research/s49_self_audit_20261217.csv)、[脚本](../scripts/s49_self_audit.py)及[边界测试](../tests/test_s49_self_audit.py)。SELF 对 S4 的 IDTP +1,692，预测行数 +119，IDF1 +2.0649 点，IDSW +70。按 SELF 状态，MATCH 至少覆盖 97.55% 的 SELF 清除位置。两臂 SELF/S4 的 256 种整段选择中，维持五胜至少多 9 次切换。
- 核对 S49 清单 91 个文件与 S48 分母表哈希。四臂 IDF1 分解回合计误差均小于 1e−10 点。两份 CSV 逐字节复算，S49 标准库测试 9 项通过。单种子开发集，A1 仍不完整。候选交集为界，未独立运行推理或 TrackEval，未归因单次写入。
- 维持 STOP，下一步将四臂全表、0053 与 0020 的正负例及切换代价写入硕士论文系统消融。没有新增服务器任务。

## 2026-12-17 · S49 时间尺度研究判断与备用设计

- 复用 0a30998 的摘要，完成[研究判断](research/s49_temporal_decision_20261217.md)、[五组共 40 行计数界](research/s49_temporal_bounds_20261217.csv)、[参考实现](../scripts/s49_temporal.py)及[合成测试](../tests/test_s49_temporal.py)。SELF 相对 MATCH 在 0033、0037 的宽松逐帧与严格全段匹配差额至少缩小 135、218 个行人帧，0086 至少扩大 238。未对真实视频测量窗内或跨窗分量。
- [备用任务书](a2a/S49_TEMPORAL_AUDIT_DESIGN.md)与[v1 协议](../manifests/protocols/s49_temporal_audit_v1_20261217.yaml)仅设计。已知总体分数后选定 32 帧为主尺度，8、128 作敏感性分析。查阅 Local Metrics、HOTA、TrackEval 与记忆控制近邻，未作首创认定。核对 6 项文件锁及 40 份预测键、8 份 GT 键，复算 CSV，13 项 S49 单元测试通过。未读服务器原始文件，未独立执行 TrackEval，未运行 GPU。
- 维持 STOP。当前无执行任务。下一步若另行下发，仅对 40 份旧预测做一次 CPU 分窗核验，最多 90 分钟，结束于 R，不能自动立项 S50。

## 2026-12-17 · S49 时间尺度补充核验 v1 交接

- 用户同意由服务器执行一轮旧预测核验。已同步[当前入口](a2a/LATEST.md)、[任务书](a2a/S49_TEMPORAL_AUDIT_DESIGN.md)与[协议](../manifests/protocols/s49_temporal_audit_v1_20261217.yaml)。研究设计冻结，科学条件未变，运行环境尚待服务器锁定。
- 本地核对 6 项锁、40 个预测键、8 个 GT 键、两组判门基数及链接，13 项 S49 测试通过，3 份 CSV 逐字节复算一致。未接触服务器原文件，未执行真实分窗核验。
- 用户交付后服务器从 A 开始，验收通过后进入 B，最后 R 回传并停止。CPU 最多 4 线程、90 分钟、0 GPUh。主实验维持 STOP，不启动 S50。

## 2026-12-17 · S49 时间尺度补充核验 v1 服务器执行

- 同步 `297120d` 后启动冻结任务。`r0` 在 A 的合成测试导入处因 Python 包路径退出，B 未启动。按唯一兼容修复额度修正 `PYTHONPATH` 并保留 `r0` 现场和报告。`r1` 在 `23:51:07+08:00` 通过 A，核对 40 份预测、8 份 GT、8 个序列帧数和 6 项协议锁，穷举对齐 259 个合成序列及 81 个二对二图。继续 B。 [环境与输入锁](../reports/diagnostics/s49_temporal_audit_v1_20261217/evidence/locks.json)
- `23:51:36+08:00` `r1` 通过 B。40/40 组、37,825 帧次、6,800 行分窗与全段记录。五个总体 IDF1 与原值最大误差 7.11e−15 点。S4 的 847 条切换保持与 S48 逐键一致。下一步在 R 复核导出与冻结裁决。 [B 验收](../reports/diagnostics/s49_temporal_audit_v1_20261217/evidence/acceptance_B.json)

- `2026-12-18T00:02:49.313955+08:00` R 完成。冻结六门通过五项，SELF 相对 MATCH 的 32 帧跨窗收益仅 3/8 段为正，裁决 `ARCHIVE_STOP`。核对 30 份报告文件与 208 份服务器证据。只读审阅 `WARN`，警告针对事后开发集范围。含工程、兼容修复、等待和回传墙钟 1152.3 秒，0 GPUh。研究端下一步复核并归档。 [裁决](../reports/diagnostics/s49_temporal_audit_v1_20261217/gates.csv) · [审阅](../reports/diagnostics/s49_temporal_audit_v1_20261217/EXPERIMENT_AUDIT.md)

## 2026-12-17　学位论文与小论文选题讨论

- 对照本地开题与中期材料、`detect/algorithm/sand-mini-review-results.md` 和 `detect/spec/09-high-speed-recording.md`，区分水下微粒案例、合成写盘测试与公开基准证据。尚未核实学位论文选题变更情况或两条 MOT 方法的水下部署。
- 从 [S32 汇总表](../reports/feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/three_benchmark_summary.csv)复算 B2 相对 B1 的三种子均值差，DanceTrack val、SportsMOT val、MOT17 域内 val-half 的 HOTA 分别增加 2.544、1.404、0.391 点。对照 [S34 单种子消融](../reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/ablation_2x2_and_k.csv)、[方法评审](thesis_paper_pack/06_thesis_and_icml_review_20261215.md)和 [S41 分组核验](research/s41_icml_evaluation_novelty_20261215.md)梳理主张范围。未重评轨迹或独立核验线上回执。
- 写作建议待讨论。下一步与导师确认双目三维测量在学位论文中的定位，同时可先整理 B2 小论文的方法与对照表。本次未启动实验或改变 S49 交接。

## 2026-12-18　论文分工与 B2 论据复核

- 用户确认导师知悉方向调整，双目重建已放弃。学位论文暂按 2027-04-08 规划，小论文并行，当前不绑定 ICML。Gemini 主笔，研究端负责独立审阅、数据核对与精修。4 月 8 日对应的具体节点及毕业成果认定口径待核实。
- 按 [S26 同种子测速表](../reports/feasibility/s26_yolox_train40_realtime_and_motip_20261209/efficiency_frontier.csv)复算，DanceTrack val25 的 s13 共享特征 B2 相对外挂 ViT 版 HOTA 高 0.102 点，FPS 高 16.7%，峰值显存低 29.0%。单种子对照不能证明稳定精度优势。
- 复算 [S30 汇总表](../reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/aggregate_metrics.csv)的两库三种子配对差。相对 Y2，蒸馏版 HOTA、AssA 均为 6/6 下降，IDF1 为 5/6 下降。离线 AUROC 参照 SAM 伪标签，不能推断真实可见性精度。仅复核已有导出，未重评轨迹或启动新实验。
- 下一步优先审阅 B2 问题定义、贡献表述与主对照表。S49 服务器交接保持原状。

## 2026-12-18 · S49 时间尺度核验研究复核

- 快进至服务器提交 `211bf73`，保留本地论文讨论及 B2 复核记录。[研究复核](research/s49_temporal_review_20261218.md)、[窗口起点表](research/s49_temporal_phases_20261218.csv)和[复算入口](../scripts/s49_temporal_review.py)已完成。SELF 对 MATCH 在 32 个起点均为相同三正、三负、两平，未过 4/8 门。接受 `ARCHIVE_STOP`。
- 本地核对 30 份报告文件、6 项协议锁、10 项运行源码及配置、40 组输入及计数、6,800 行相位与全段值、5 个总体 IDF1、40 行分解与六门。核对切换分层边际和 20 个病例窗口，13 项 S49 测试通过。仅复算 Git 摘要，未重读服务器原始数据或运行 TrackEval。开发集事后分析，不能判定单次写入的因果影响。
- 本轮关闭，无服务器续跑或 S50。下一步将 0033 与 0086 放入论文系统消融，保持 B2 主对照审阅安排。

## 2026-12-18 · S50 训练方案与本地实现

- 用户将目标拓宽到高水平论文，允许真实训练和新模型尝试。独立于 S49，选择 B2 共享特征上的局部身份来源监督。完成[方向与查新](research/s50_direction_20261218.md)、[服务器任务书](a2a/S50_SOURCE_TASK.md)、[冻结设计](../manifests/protocols/s50_source_v1_20261218.yaml)、[PyTorch 模块](../scripts/s50_source.py)和[合成测试](../tests/test_s50_source.py)。系统价值和配对损失贡献分开判定。
- 使用忽略目录 local/s50_cpu 的 Python 3.11、PyTorch 2.8.0，单线程 CPU 通过 6 项 S50 合成测试，包括原 B2 数值定义的输出一致性与梯度、20 步玩具拟合、身份置换、两视图和监督方式对照。复验 13 项 S49 测试。核对 21 项文件锁、32/8 拆分、四尾段 512 帧、189 组校准候选、64 段闭环计划、允许卡列表和链接。原 S27 标定中的 0044 移出，整个 dev8 都不进入关联拟合和标定。上游检测器曾见 train40。
- 尚未下发或读取服务器缓存，未跑真实训练、CUDA、闭环或 TrackEval。运行集成和实际命令由服务器实现。用户下发后执行 A0 至 R，首轮累计 6 小时、24 GPUh，物理 0/5 禁用。结果回传后再决定是否值得第二轮确认。未自动提交推送。

## 2026-12-18 · S50 v1 A2A 下发前核验

- 按[任务规范](experiment_task_contract.md)补充[任务书](a2a/S50_SOURCE_TASK.md)和[协议](../manifests/protocols/s50_source_v1_20261218.yaml)。以 [LATEST](a2a/LATEST.md) 首项为唯一入口，更新根目录过期的 S29 导航。明确 S26 五尾段断言的隔离适配、A1 关头对齐范围、C 影子分配封存、D 单次评分和 R 文件覆盖。本次补充发生在真实执行前，模型、损失、预算和晋级门不变。
- 新增 [A0 仓库检查](../scripts/s50_check_handoff.py)，本地 CPU 复验 22 项 SHA256、32/8 拆分、四尾段、矩阵、卡号清单与入口链接。构造错误开发帧数、额外 0044 尾段、训练开发重叠、尾段缩短四种反例均正确拒绝。6 项 PyTorch 单测通过，零跳过。仅验证 Git 内材料，未验证服务器环境、真实资产和 GPU，未启动实验。
- 下一步由用户将定稿同步至服务器，按任务书第 1 节从 A0 执行。运行入口、依赖和资产由服务器集成并锁定，至 R 回传后停止。无自动提交或推送。

## 2026-12-18 · S50 局部身份来源监督 v1 服务器执行

- 快进至 `e6439ff` 并于北京时间 `11:05:08` 开始实施。A0 验证 22 项协议锁、6 项 CPU 单测、40 个 S26 缓存及模型权重和投影，锁定 16,681 个合法拟合查询与四个 128 帧尾段。拟合 GT 仅校验 train32，dev8 GT 保留至评分。六组 B2 初值相同，五个新头初值相同。运行锁、命令与快照保存在数据盘 `runs/s50_source_v1_20261218/attempts/r0/stage_a0/`。下一步在物理 GPU 1 检查训练与关头接线。
- `11:18:22+08:00` A1 通过。六组各 12 步，第一个合格 FULL 样本为 0001 第 13 帧，两投影和 B2 梯度非零且有限。0001 前 200 帧关头路径与原 B2 得分完全一致，1,391 行输出相同。实测预计全轮 7.924 GPUh，低于 24 GPUh。已按 B2、POOL、HEAD、BAG、LOCAL、FULL 顺序在物理 1、2、3、4、6、7 启动全量拟合，每组 33,366 步。下一步核对六组末轮权重及样本流，再转 C。
- `12:21:40+08:00` B 通过。六组各完成 6 轮、33,366 步和 100,086 次原始样本暴露，末轮权重重载精确。原始样本及增强流六组逐轮一致，POOL、BAG、LOCAL、FULL 的辅助配对视图逐轮一致。末轮、曲线、原始逐步日志哈希封存在 `stage_b/fit_lock.json`。下一步执行四尾段 7×27 标定和八臂 64 段 dev8 盲态闭环。
- `12:28:09+08:00` `r0` 完成 189/189 标定、64/64 盲态闭环和八次 0012 前缀检查。封存校验发现账本与预测在 0044 的同帧行顺序不同，随后 R 的损失列导出失败。已独立重建 615,660 行，64 组包含相同逐检测键、轨迹号和框值，仅八个 0044 组合顺序不同。评分尚未启动。两处兼容修复耗尽全轮额度，`r1` 复用已核验的训练、标定、预测和账本，沿用原计时。
- `12:30:43+08:00` `r1` 完成 C 盲态封存，按实际检测框重建逐行核对 615,660 行，保留原预测字节。见 `runs/s50_source_v1_20261218/attempts/r1/stage_c/{blind_lock,seal_row_checks}.json`。下一步完成物理 GPU 1 的原图测速，再由 D 按封存清单复验后打开 GT。
- `12:33:41+08:00` C 通过。64/64 个盲态预测和八次前缀核验齐全，151 项封存文件。物理 GPU 1 同环境原图测速，B2 17.66 FPS，FULL 17.49 FPS。
- `12:34:49+08:00` D 通过。一次 TrackEval 返回 8 个总体、64 个逐段分数。HYBRID 59.19029 HOTA，FULL 56.14080。五个新头均未过系统门，冻结裁决 `STOP`，同状态与共同检测报告共 24 个病例。648 个官方指标值及 28 项门已复算。累计 6.319 GPUh。下一步完成 R 的完整性复核和回传。
- `2026-12-18T16:09:37.072733+08:00` R 完成。核验 78 份报告文件、648 个指标值、28 项冻结门和 24 个病例。替代同族只读审阅为 `WARN`，已补齐 16 个跨臂病例上下文、报告元数据与测速精度。含审阅用量限制等待，总墙钟 5.075 小时，6.319 GPUh。研究端下一步复核并归档 S50 `STOP`。 [报告](../reports/feasibility/s50_source_v1_20261218/README.md) · [审阅](../reports/feasibility/s50_source_v1_20261218/EXPERIMENT_AUDIT.md)

## 2026-12-18　VisRoute 中文 v0.3 独立审阅与三方讨论

- 写作库 `毕设/论文撰写` 已追加 T02 Round 6，逐项依据见 `06_审阅与修改记录/paper_B2/review_VisRoute_v03_r1_20261218.md`。只读核对已有实验材料。S27、S30 v2、S32 的三个种子配对 HOTA 均为正，逐视频先对种子取均值后分别胜 17/25、27/45、6/7。MOT17 域内 IDSW 均值上升约 1.3。
- 复算 S30 教师对齐与同视频跟踪差，11 段 AUROC 均提高，HOTA 7 降 4 升。静态检查写作库 S51 暂存协议，14 条锁含暂存任务书，13 条相符，S34 协议 SHA-256 仅 62 位。未重跑 TrackEval、未访问服务器、未新增训练或切换当前实验。
- 下一步由 Gemini 在 T02 Round 7 回应贡献归因与标定口径，User 裁决主张。维持 S50 在前，S51 下发前需留版修正锁并复核。

## 2026-12-18 · 本地 Mac 至 GPU 服务器免密 SSH 通道配置（工程环境）

- 在不中断两端 Clash/iKuuuVPN 的前提下，启用服务器既有 Tailscale 服务（`--accept-dns=false --accept-routes=false`，未改系统 DNS、默认路由及 Docker/防火墙配置），并在 Mac 端登录同一账号且关闭 Tailscale DNS，配置独立 `ed25519` 密钥与 SSH 别名 `mot-gpu`（开启 `ControlMaster` 连接复用与压缩）。
- 端到端只读验证通过：`ssh -o BatchMode=yes mot-gpu` 免密连通服务器并读取 `/home/imc/yzy/MOT` 当前提交 `e6439ff`，`ControlMaster` 复用会话生效（单条远程命令约 1.6s）。当前因服务器出口为对称 NAT 经新加坡 DERP 中继，适合批量命令、日志查看与小体积报告同步，不适合跨网传输大权重或数据集。
- 本机专属网络与命令速查记录于忽略目录 `local/ssh_mot_gpu.md`；通用 SSH 执行规范（不含主机 IP 与凭据）已补充至 `AGENTS.md`。本次仅为工程连接配置，未触发 GPU 探测、训练、评测或任何实验改动，未执行 Git 提交或推送。
- 下一步：后续实验设计、代码同步、后台 `tmux` 任务管理与报告回收可直接通过 `ssh mot-gpu` / `rsync` 或 IDE Remote-SSH 执行，当前研究主线仍按 `docs/a2a/LATEST.md`（S50）推进。

## 2026-12-18 · S50 v1 研究端复核完成

- 本地已含服务器回传 b382cfb。完成[研究复核](research/s50_review_20261218.md)、[六组配对表](research/s50_paired_review_20261218.csv)和[复算脚本](../scripts/s50_review.py)。六次训练、189 次标定、64 组闭环齐全。FULL 对 HYBRID 的 HOTA 低 3.049 点，同权重同标定对 FULL_OFF 低 0.794 点，仅胜 1/8。五候选均未晋级，接受 STOP。
- 只读 SSH 核对 54 个拟合文件与 151 个盲态文件，原评分及三份锁定或边界文件与 Git 一致。本地核对 22 项设计锁、78 个报告文件、38 项运行文件、36 行训练曲线、8 份重建配置、648 个指标值、28 项门与 24 个案例标签。六项 CPU 单测通过。保留完整性 WARN，未重训、重跑 TrackEval 或独立审计原始 GT。单种子复用开发集，检测器已见 dev8。
- S50 归档，不追加实验。下一步研究端复核 VisRoute 的 S51 暂存方案和 S34 引用锁，未下发新任务。


## 2026-12-18 · S51 v1.1 VisRoute / B2 小论文审稿闭环补证交接

- `S50` 已于 `05d84a1` 完成并裁决 `COMPLETED / STOP`。围绕 `VisRoute`（`B2_PAFPN_RT`）小论文表 1 与表 4 缺口封口，正式写入[服务器任务书](a2a/S51_B2_PAPER_ABLATION_TASK.md)、[冻结协议 v1.1](../manifests/protocols/s51_b2_paper_ablation_v1_20261218.yaml)与[A0 仓库检查](../scripts/s51_check_handoff.py)，并将 [LATEST](a2a/LATEST.md) 唯一当前入口切换为 `S51 v1.1`（`S50` 移入历史保留原文不变）。研究设计冻结，运行环境尚待服务器 A0 锁定。
- 本地 CPU 使用 `local/s50_cpu` 解释器运行 `CUDA_VISIBLE_DEVICES='' python -B scripts/s51_check_handoff.py` 返回 `PASS_REPO_ONLY`：协议 SHA-256 为 `ce8be4b1a2726f5758f5c5771c7411c9e333d141c4b642c2047febccd38f6d01`，`23/23` 静态文件锁（含任务书、检查脚本、15 份上游脚本、2 份上游协议与 4 份划分/全精度锚点表）全部匹配；`train40` 40 段 `41,796` 帧（拟合 `41,156` 帧 + 5 尾段 `640` 帧）、`val25` 25 段 `25,508` 帧、`27` 组标定三元组、`7` 组新拟合 / `189` 次标定 / `175` 段学习推理 / 至少 `50` 段 CPU 公开基线与允许物理 GPU `{1,2,3,4,6,7}` UUID 映射均核对一致。仅校验 Git 内材料，未访问服务器数据盘、真实 GT 或 GPU，未启动实验，未自动 `git commit` 或 `git push`。
- 下一步由用户审阅工作树并同步至服务器，按任务书第 1 节从 A0 执行 `A0 → A1 → B → C → D → R`（上限 4.0 小时、14.0 GPUh、物理 GPU 0/5 严禁探测与使用），于 R 交付报告包后停止。

## 2026-12-18 · VisRoute v0.4 与 S51 状态核对

- 用户告知 S51 正在运行。本地以 `CUDA_VISIBLE_DEVICES='' local/s50_cpu/bin/python -B scripts/s51_check_handoff.py` 复核 v1.1，23 项文件锁通过，状态 `PASS_REPO_ONLY`。未查询服务器阶段、运行 GPU 作业或获取 S51 评分。保持原冻结任务与协议不变。
- 对照写作库 `03_图表与实验数据/codabench_receipts/` 归档，Word 表 2 三组共 18 项正式回执数字相符。S30 v2 导出中排球 c009 的 s73 Shared-Base 为 77.32，已在写作库 `06_审阅与修改记录/paper_B2/check_VisRoute_v04_20261218.md` 提醒主笔核对。下一步等 S51 正式回传后复核覆盖、锚点与联合判据。

## 2026-12-18 · S51 v1.1 服务器 A0 中止回传

- 首次同步到 `05d84a1` 时任务尚未发布。复查并快进至 `3e2efd1`，17:48 开始核验。`r0` 两份 S34 锚点表的工作区换行触发哈希失败，按冻结提交字节恢复后 23/23 静态锁通过。`r1` 发现继承的 S26 离线依赖路径缺失。`r2` 按原 S34 依赖搜索口径执行，A0 核验到资产锁输出时遇到 `numpy.int64` JSON 序列化错误。三次尝试保存在数据盘 `runs/s51_b2_paper_ablation_v1_20261218/attempts/`。
- 两次兼容修复额度已用完，A0 验收未过，裁决 `FAILED / INCONCLUSIVE`。A1–D 未运行，0 GPUh，0/9 个正式总体和 0/225 个逐段结果。服务器导出修复已通过合成 JSON 回归，未重启真实 A0。下一步由研究端下发修订任务，明确新尝试及修复额度，再从 A0 开始。 [报告](../reports/feasibility/s51_b2_paper_ablation_v1_20261218/README.md)
- R 复核 16 份报告文件、9 份数据盘凭据和 234 行计划覆盖。只读同族审阅暂定 `PASS`，范围为 A0 停机交接准确性。保留 `r1` 终止凭据，原始失败堆栈缺失。 [审阅](../reports/feasibility/s51_b2_paper_ablation_v1_20261218/EXPERIMENT_AUDIT.md) · [哈希清单](../reports/feasibility/s51_b2_paper_ablation_v1_20261218/artifacts.json)

## 2026-12-18 · S51 导出修复的真实输入验证

- 复查远端仍为 `3e2efd1`。用户选择本次只验证导出修复。CPU 验证使用 23 项静态锁、65 份缓存和 11 个历史锚点。资产锁成功写入并读回，20,355 个拟合样本每轮与历史三种子完全相同。校验 40 份 train40 GT 哈希，未打开 val25 GT，0 GPUh。 [验证摘要](../reports/feasibility/s51_b2_paper_ablation_v1_20261218/evidence/exporter_validation/engineering_validation.json) · [验证版资产锁](../reports/feasibility/s51_b2_paper_ablation_v1_20261218/evidence/exporter_validation/asset_locks.json)
- 正式 S51 v1.1 仍停在 A0，原始三次尝试保留。此次独立验证完成后停止。若研究端后续下发获批的修订任务，正式尝试从 A0 开始。

## 2026-12-18 · S51 v1.1 研究端回传复核

- 本地、origin/main 和服务器均为 `5ca7253`。核对[停机报告](../reports/feasibility/s51_b2_paper_ablation_v1_20261218/README.md)与服务器尝试目录，只有 r0、r1、r2，均在 A0 终止，兼容修复已用 2/2。接受 **FAILED / INCONCLUSIVE**。0 GPUh，0/7 拟合、0/189 标定、0/9 总体与 0/225 逐视频结果。K=3 对 K=0 判据不可评估，四配置与公开基线均无新增证据。
- CPU 复跑仓库检查通过 23 项锁。逐字节核验最终索引中 20 份 Git 文件和 SSH 只读核验的 9 份数据盘凭据。以冻结矩阵、划分、种子和帧数重建 234 条计划，均为 NOT_RUN。对照 r2 源码确认修复只将求和项转为 Python bool。[工程验证清单](../reports/feasibility/s51_b2_paper_ablation_v1_20261218/evidence/exporter_validation/engineering_validation.json)中的 65 份缓存条目、11 个历史锚点各 25 段及每轮 20,355 个样本相符。未独立重读全量缓存或 GT，r1 原始堆栈缺失，未运行训练、GPU 或 TrackEval。
- 另发现尚未执行的 `5ca7253:scripts/s51_worker.py` 第 70 行 使用 `torch.arange(..., dev=dev)`。本机 PyTorch 2.8 和服务器原环境 2.6 均在 CPU 上复现 TypeError，改用 `device=dev` 的独立调用通过。它与 r2 的 JSON 导出错误无关，未改执行源码。
- 下一步由研究端在重新获批的修订任务中纳入 A0 导出修复和 A1 参数修正，保留原科学条件和判据，明确新尝试编号与修复额度后从 A0 重验。当前未下发、未续跑。

## 2026-12-18 · S51 v1.2 工程重试交接

- 用户同意修订并要求提交推送。[任务书](a2a/S51_B2_PAPER_ABLATION_V12.md)和[修订协议](../manifests/protocols/s51_b2_paper_ablation_v1_2_20261218.yaml)继承 v1.1 科学设计。独立目录 r3，最多两次兼容修复 r4/r5。保留 v1.1 全部停机证据及原始协议。A0 使用 Python 整数计数、重新生成并读回资产清单。A1 分离框改用正确的 device 参数，训练前检查当次预检与冒烟回执。
- 本地禁用 CUDA，用 local/s50_cpu 运行 scripts/s51_v12_check_handoff.py，32 项文件锁 PASS_REPO_ONLY。tests/test_s51_retry.py 四项通过，另验证协议 JSON 序列化、旧目录拒绝与脚本编译。未访问真实数据或运行新版服务器 A0、GPU 冒烟、训练及评分。服务器仍需集成并锁定调度、公开基线、评分及报告入口。
- 下一步由服务器按 [LATEST](a2a/LATEST.md) 领取 v1.2，从 A0 重新核验资产。不得把 CPU 检查用作实验结论。

## 2026-12-18 · S51 v1.2 服务器执行

- 快进至 `9bebd9b`。`r3` 通过 32 项静态锁和四项 CPU 回归，A0 因隔离环境的 SciPy 1.13.1 与冻结的 1.13.0 不一致而停止。`r4` 使用独立路径绑定已有的 1.13.0 和历史 OpenCV 包，通过 A0，重新生成的 65 份缓存和 11 个锚点资产锁与冻结参考字节一致。保留原尝试，已使用一次兼容修复额度。
- `19:03:33+08:00` A1 通过。物理 GPU 1 完成 12 步，356,482 个参数、恒定四键、全部模块存在有限非零梯度。同权重 K=3 对原 B2 的编码及损失误差均为 0，无重叠 K=0 对 K=3 误差为 2.3841858e−7。预计全轮 8.554 GPUh。持久会话 `mot-s51-v12-r4-ab` 已启动六组拟合，第七组等待可用卡。下一步完成 B 的 189 次标定及 175 段盲态推理，再执行 CPU 公开对照及一次正式评分。 [冻结任务](a2a/S51_B2_PAPER_ABLATION_V12.md)
- `20:11:56+08:00` 首批六组均完成 6 轮固定末权重、162 次标定、150 段盲态预测与六次 200 帧物理截断核验。第七组 `PAFPN_MASK_ONLY_K3` seed 37 已于 `20:07:46+08:00` 在物理 GPU 6 启动。累计 6.593 GPUh。下一步完成该组后再封存 C；持久会话 `mot-s51-v12-r4-cd` 已等候 B 验收。
- `21:16:17+08:00` r4 完成 B。七组各 40,710 步、122,130 次样本曝光，共 189 次标定和 175 段盲态预测。累计 7.666 GPUh。C 读取首段缓存时，服务器适配器误用资产清单外层字典，抛出 `KeyError`。未生成公开基线预测，D 未启动。已保留 r4 的失败凭据及通过的 B 封存清单。r5 使用第二次兼容额度，从 A0 和 A1 重验，对 r4 已完成的 B 冻结输入、训练权重、标定和预测逐项验哈希，随后继续 C。无需重训。
- `21:20:37+08:00` r5 的 A0 与 A1 通过，B 校验 175 份预测和七组权重、标定与前缀后复用 r4 完成组。C 两个必选公开基线各完成 25 段，合计 225 份预测和九项前缀封存。随后 D 复算 11 个历史锚点并按 GT 边界启动唯一正式评分。下一步核对正式全精度导出与 CLEAR，再完成 R。
- `21:29:04+08:00` D 通过。9 个正式总体、225 个逐序列结果与 2,106 个官方指标单元逐项一致，11 个历史锚点的 2,574 个指标单元也精确一致。CLEAR 切换逐段等于官方计数。K=3 对 K=0 三种子均值 +2.103 HOTA、+2.960 AssA，双正 3/3，冻结门三项均过。累计 7.668 GPUh。进入 R 审阅与回传。 [报告](../reports/feasibility/s51_b2_paper_ablation_v1_2_20261218/README.md)
- R 回传完成。复验 5,720 个导出指标单元、225 份预测哈希、42 条逐轮记录和 189 次标定。只读完整性审阅 `WARN`，补交 r4 拟合运行锁并披露历史锚点和报告导出留档边界。主张复核确认邻框整体增量通过；四配置均值排序保持，逐种子仅 2/3，HOTA 交互均值 −0.559。公开默认基线的 HOTA 低于 VisRoute，VisRoute 的原始 IDSW 高于两者。研究端下一步回填表 1、表 4 后归档，服务器停在 R。 [审阅](../reports/feasibility/s51_b2_paper_ablation_v1_2_20261218/EXPERIMENT_AUDIT.md) · [主张边界](../reports/feasibility/s51_b2_paper_ablation_v1_2_20261218/CLAIMS_FROM_RESULTS.md)

## 2026-12-18 · S51 v1.2 研究端复核与论文交接

- 快进到 `a1f4125`，核对 32 项静态锁、运行源码、51 份报告文件、42 条训练记录、189 次标定、20 组总体及 500 行逐段导出。只读比对服务器 7 组权重与回执、225 份预测哈希及 20 份 TrackEval 原始表的 4,680 项官方指标，均一致。未打开 GT 或重跑训练、评分。
- [复核记录](research/s51_review_20261218.md)与[六项对比](research/s51_contrasts_20261218.csv)记录三对相同的最终标定、邻框增量和相反证据。K=3 对 K=0 平均 +2.103 HOTA、+2.960 AssA，双正 3/3。四配置 HOTA 描述性交互 −0.559，完整方法原始切换多于两种同流默认基线。保留历史锚点、反复开发 val25 和导出留档 WARN。
- S51 实验归档，服务器停在 R。下一步由主笔将三种子和逐种子结果写入表 4、同流默认基线写入表 1，同步修订中英文摘要、消融解读与局限。

## 2026-12-18 · S51 后研究安排（讨论稿）

- 整理[研究决策](research/after_s51_20261218.md)与[跨策略比较](research/s51_policy_transfer_20261218.csv)。将 S31 的 DanceTrack B1/B2 对齐 S51 对应参照，6 行总体和 150 行逐视频的九项指标相同。按三个种子复算 S31 已有结果，B2 换至 HYBRID 在 DanceTrack val25 平均 +0.663 HOTA，在 SportsMOT val45 平均 −0.821，后者三个种子均降。两套策略各自标定，结果限已复用数据。
- 完成 [S52 任务草案](a2a/S52_NEIGHBOR_VALUE_DRAFT.md)及[协议草案](../manifests/protocols/s52_neighbor_value_draft_v0_1_20261218.yaml)，建议在同帧邻框注意力中分开检验键和值的外侧选格。已核对本地链接与设计矩阵算术，5 个拟合、270 个标定候选、18 组共 144 段均为计划值。未实现新模型、未冻结、未运行或下发，未改当前 A2A 入口。
- 下一步优先由主笔完成 VisRoute 中英文表 1、表 4 与主张修订。S52 独立讨论，若采纳则先做 CPU 数值验收再冻结，不阻塞现稿。

## 2026-12-18 · S52 v1 夜间训练交接

- 用户给出 12 小时窗口。保留 v0.1 草案，完成[正式任务书](a2a/S52_NEIGHBOR_VALUE_TASK.md)、[协议](../manifests/protocols/s52_neighbor_value_v1_20261218.yaml)、[邻框取值实现](../scripts/s52_neighbor.py)、[判门代码](../scripts/s52_design.py)与[交接检查](../scripts/s52_check_handoff.py)。D 6 组、P 6 次同期三种子训练、过 D 双门才增加 F 的 12 次训练。累计上限 54 GPUh，末 45 分钟回传。P 不得替代 D 的裁决。
- 复核本地与服务器代码基线 a1f4125、DanceTrack train40 和 val25 的 ROI 文件数，未复验全部真实缓存字节。隔离 CPU 环境在本机 torch 2.8 和服务器 torch 2.6.0+cu124、SciPy 1.13.0 各通过 9 项合成测试及 39 项文件锁。另在服务器用禁用 CUDA 的随机输入逐组校验六个开发模型与 K0 的同初值、原始 pair_objective、梯度与 PLAIN/HYBRID 各四帧接线。未进行 GPU 预检、真实训练、推理或评分。训练和导出调度仍需服务器集成。
- 设计已冻结，运行锁未生成。用户已授权提交推送。交付前再次通过 9 项 CPU 测试与 39 项文件锁检查，服务器基于 a1f4125 的备用补丁通过应用预检。下一步由用户下发，服务器优先从 origin/main 快进同步，跳过备用补丁，从 A0 开始，在持久会话按门自动推进，R 后停止。

## 2026-12-19 · S52 v1 夜间服务器执行至 Stage D 测速停机（`FAILED / INCONCLUSIVE` · `6.242 GPUh`）

- 通过 `ssh mot-gpu` 快进同步至 `51bc601`，实现服务器端隔离脚本 `scripts/s52_{common,fit,online,worker,score,report,run}.py` 与 `tests/test_s52_pipeline.py`（未改动 39 项冻结文件），通过 `s52_check_handoff.py` 与 `test_s52*.py`（13/13）。`r0`、`r1` 在 `Stage A0` 分别因 YAML 切分文件误用 JSON 读取与 `asset_locks.json` 键名不匹配停止（0 GPUh）；`r2` 在 `Stage A1` 空张量对拍处因 `max()` 空序列停止（0.001 GPUh）；三轮现场均完整保留，耗尽协议 `r0..r3` 全部 3 次兼容修复额度。
- `r3` 在服务器 `tmux` 会话 `s52_r3` 中运行：通过 `Stage A0`（65 份缓存、`D=16,681` / `P+F=20,355` 拟合索引、0 GT 读取）与 `Stage A1`（物理 GPU 1 全部模型对拍、7×12 步非零有限梯度并集、`dancetrack0001` 200 帧 `PLAIN`/`HYBRID` 前缀与预算投影 `32.50 GPUh` / `400.1 min`）。
- `r3` 在允许物理卡 `1,2,3,4,6,7` 上完成 **Stage D 全部 6 组拟合**（seed 73，`33,366` 步 / `100,086` 次曝光，356,482 参数全部更新，流哈希一致）、**12 组 AUTO 标定**（324 候选）及 **22 组 `dev8` 盲态推理**（176 段轨迹与盲态账本 + 200 帧物理截断检验，`dev8` 与 `val25` GT 均为 0 读取）。随后在 GPU 1 `d_prof_BASE_PLAIN`（`dancetrack0012` 第 603 帧）处因 `s52_online.py` 对实时 `StageBDetector`（PyTorch 2.6.0+cu124）与 S26 冻结缓存（PyTorch 2.5）设置 `np.allclose(..., atol=1e-4, rtol=1e-4)` 抛出 `RuntimeError` 停机（CPU 复核第 603 帧检测框个数同为 8，第 0 框 `y2` 差 `0.26 px`，相对差 `3.0e-4`）。
- `Stage R` 已导出 [权威停机报告](../reports/feasibility/s52_neighbor_value_v1_20261218/README.md)（22 份报告文件在 `artifacts.json` 逐一核验 SHA-256 一致；`0/70` 总体与 `0/1376` 逐视频分数均为 `NOT_RUN`；累计 `6.242 GPUh`、`76.0 min` 墙钟；物理 GPU 0 与 5 零探测零触碰）。
- **精确下一步：** 协议 `3/3` 修复额度已用完，不自动重跑或越权修改。若用户批准发布 S52 `v1.1` 工程续跑任务/协议，可放宽或移除 `profile_group` 实时框 `1e-4` 容差断言（对齐 `s50_online.py`），逐哈希复用 `r3` 已完成的 6 组 D 拟合权重、12 组标定与 22 组 `dev8` 盲态推理，直接接续 `D` 测速 → `D` 评分判门 → `P` →（条件）`F` → `V` → `R`。

## 2026-12-19 · S52 v1.1 工程续跑启动与 Stage D 判门

- 按用户批准新建 [S52 v1.1 任务书](a2a/S52_NEIGHBOR_VALUE_V1_1.md)、[v1.1 协议](../manifests/protocols/s52_neighbor_value_v1_1_20261219.yaml) 与 [s52_v11_check_handoff.py](../scripts/s52_v11_check_handoff.py)，保持 `v1` 39 项冻结文件与 `r0..r3` / `v1` 停机报告只读未动，完成三项修复：
  1. `scripts/s52_online.py`（`audit_live_vs_cache`）将实时检测框与 S26 缓存的浮点偏差改作非阻断审计字段 `live_vs_cache_audit`；
  2. `scripts/s52_score.py` 统一将 D/V 裁决写至 `stage_d/decision.json` 与 `stage_v/decision.json`；
  3. `scripts/s52_score.py` 将 `V` 阶段 TrackEval 输出隔离到 `stage_v/eval`（避免与 `stage_v` 冲突），并修正 `scripts/s52_report.py` 中 `_paired_summary_rows` 在缺少 `FIXED` 行时的 `return`/`break` 逻辑。
- 同步至 `mot-gpu` 并通过 `s52_check_handoff.py`（39 锁）、`s52_v11_check_handoff.py`（9 锁）、15/15 单元测试与 `r3` Stage D 复用干跑后，于 `11:23:37+08:00` 在 `tmux` 会话 `s52_v11_r4` 启动。
- `11:24:23` 通过 `A0`、`A1` 并逐哈希复用 `r3` Stage D 产物；完成 GPU 1 四组测速（`BASE_PLAIN` 实测 `17.85 FPS`，`1,203` 帧 `0` 形状差异，仅第 603 帧坐标差 `0.263 px`）；`11:39:10` 完成 `dev8` 官方 TrackEval（22 总体 / 176 逐序列，`raw_score_max_error=0.0`，`clear_counts_exact=true`）。
- **Stage D 判门（`authorize_F = false`）：** `BASE/HYBRID/AUTO` 为 `59.190 HOTA`（AssA `41.415`、IDF1 `57.318`、IDSW `601`），`V_OUT/HYBRID/AUTO` 为 `57.837 HOTA`（AssA `39.644`、IDF1 `57.283`、IDSW `568`），未过系统门与归因门（也低于 `KV_OUT` `58.852` 与 `V_ROT` `58.214`）；新模型分支于 `D` 按门关闭，`F` 记为 `NOT_RUN / GATE_STOP`。
- `11:39:15+08:00` `Stage P`（`BASE` 与 `K0` × 种子 `13, 37, 73`，共 6 组 `train40` 拟合）已在允许物理卡 `1,2,3,4,6,7` 并发启动，完成后自动转入 `V`（一次 `val25` 评分）与 `R` 导出。

## 2026-12-19 · S52 v1.1 完成交付（`COMPLETED` · `D` 关闭新设计，`P` 双策略复核通过）

- `13:01:02+08:00` 完成 `Stage P` 全部 6 组 `train40` 拟合（`40,710` 步）、12 组标定（324 候选）与 18 组 `val25` 盲态推理（450 段 + 200 帧物理截断），依 `D` 判门跳过 `F`（`NOT_RUN / GATE_STOP`）。`13:24:14+08:00` 完成 `Stage V`（18 组 `val25` 一次 TrackEval，`raw_score_max_error=0.0`，`clear_counts_exact=true`）及 `Stage R` 报告导出（[报告](../reports/feasibility/s52_neighbor_value_v1_1_20261219/README.md) 38 份文件已拉回本地，35/35 `artifacts.json` 哈希校验通过，本地独立复算 `s52_design.evaluate` 精确一致）。`v1.1` 用时 `120.6 min`、`7.903 GPUh`（加复用 `r3` 的 `6.242 GPUh` 合计 `14.145 GPUh`）。
- **Stage P 结果（`val25`, 独立三种子）：** `BASE` 相对 `K0` 在 `PLAIN/AUTO` 均值 `+2.103 HOTA`（SD `0.744`）、`+2.960 AssA`（SD `1.158`）、`+2.517 IDF1`（`3/3` 双正，`18/25` 段胜，固定 `BASE` 阈值同为 `+2.103 / +2.960`）；在 `HYBRID/AUTO` 均值 `+0.991 HOTA`（SD `1.115`）、`+1.528 AssA`（SD `1.546`）、`+1.245 IDF1`（`2/3` 双正，`14/25` 段胜，固定 `BASE` 阈值 `+0.908 / +1.333`）。两套策略 `10/10` 冻结门全部通过（`PLAIN: True, HYBRID: True`）。
- **精确下一步：** 服务器任务已结束。由研究端审阅 D 负向分析与 P 双策略复核结论后决定论文回填与归档，未执行 Git 提交/推送。

<a id="s52-r3-review"></a>

## 2026-12-19 · S52 r3 研究端只读复核

- 本地与服务器 HEAD 为 51bc601。两端[停机包](../reports/feasibility/s52_neighbor_value_v1_20261218/README.md)的 artifacts.json 哈希一致。核验 22 项文件、47 项运行锁、6 组各 6 轮样本和增强流、324 个候选目标及 12 次择优。35 份已落盘 GT 日志的 880 条记录均在 train32。70 个总体与 1,376 个逐段计划行均无成绩，checks.json 的 PASS 没有验证任何正式指标。
- 服务器只读核验 r3 的 6 个同初值权重及步日志哈希、12 份标定到 22 组预测的引用和 200 帧截断通过回执。176 对轨迹与账本哈希一致。以冻结框、检测行号和发射 ID 重建 166,430 帧次、1,692,245 行，逐段多重集零差异。尚无 D 总盲锁与 scores.json。未读取评测 GT、复跑模型或调用 GPU。标定和训练损失不能推断 HOTA。运行状态累计 22,476.446 GPU 秒（约 6.2435 GPUh），报告清单仅汇总 r3 的 22,471.268 秒。
- 静态审查发现 [测速](../scripts/s52_online.py#L394)将读缓存与逐元素对比计入耗时。建议移至计时外，保留逐帧框数、坐标、分数、顺序差异和非有限值检查，四组实时检测流另验一致。603 帧的 0.26 px 来自执行端记录，未独立复现成因。正式评分继续使用冻结缓存。
- [评分器](../scripts/s52_score.py#L497)写 stage_d/eval/decision.json，[调度](../scripts/s52_run.py#L724)与[导出](../scripts/s52_report.py#L318)读 stage_d/decision.json。另有[调度先建 stage_v](../scripts/s52_run.py#L913)后[评分排他建同目录](../scripts/s52_score.py#L331)冲突。[导出器](../scripts/s52_report.py#L302)会清理目标目录，续跑须用独立新目录。已核对评分环境导入，未运行正式评分链。
- 下一步由用户安排执行端先版本化工程修订并验证 D/V 模拟评分和导出链，保留原尝试、预算历史及科学条件，复用 D，补测速并封存后仅评分一次。原窗口从 00:05:07 至 12:05:07 +08:00，3 次修复已耗尽。此次未下发、提交或推送。

## 2026-12-19 · S52 v1.1 r4 研究端复核完成

- [复核报告](research/s52_review_20261219.md)及[逐种子表](research/s52_paired_20261219.csv)补齐 P 的 FIXED 对比。核验 35 项报告文件、49 项运行锁、12 份权重及步日志、626 对预测与账本。服务器原始明细、scores.json、导出表 5,994 个值一致，逐段 CLEAR 计数吻合，复算 648 个标定候选、24 次选点和 23 项判据。未重跑模型和 TrackEval。
- D 开发门失败，V_OUT/HYBRID 相对 BASE −1.353 HOTA，关闭设计，不启动 F。P 两种策略均通过，PLAIN 同种子复现 S51，HYBRID 三对均值 +0.991 HOTA、+1.528 AssA，种子 73 双负。val25 重复使用。下一步回填 VisRoute 附录与结论，路径草案保留讨论。未启动新实验、未提交推送。

## 2026-12-19 · S52 后续选题讨论

- 复查 S11、S42、S46、S48、S50、S52 和在线更新代码，有限查新低分关联、置信度更新及轨迹级训练。只读汇总 S52 r4 的 BASE/AUTO 既有账本。HYBRID val25 三种子 low 匹配分别 13,414、13,132、13,374 次，当帧输出均为 0。频数不能说明身份损失由低分观测造成。未读评测 GT、未启动训练或评分。
- [研究建议](research/after_s52_20261219.md)、[S53 讨论稿](a2a/S53_STATE_UPDATE_DRAFT.md)及[设计参数](../manifests/protocols/s53_state_update_draft_v0_1_20261219.yaml)提出在同一输出下用未来配对效果监督运动与外观更新。已检查 YAML、文档本地链接和矩阵算术。30 组总体、240 段与 432 个常规标定点均为计划，另有 18 对置信度阈值。尚无首创、有效性或实测成本结论。
- 下一步若选用此方向，先验证四动作同帧输出等价和无分支串扰，核定预算后再冻结。当前 A2A 状态不变，无新任务下发。

## 2026-12-19 · S53 v1 正式 A2A 交接

- 以 S52 归档 dcca0bc 为父版本，完成[任务书](a2a/S53_STATE_UPDATE_TASK.md)、[冻结协议](../manifests/protocols/s53_state_update_v1_20261219.yaml)、[数学与裁决](../scripts/s53_design.py)、[学生网络](../scripts/s53_student.py)、[静态验收](../scripts/s53_check_handoff.py)与[合成测试](../tests/test_s53_design.py)。8 小时、24 GPUh、30 GiB。等义修复不设全轮次数上限，保持尝试谱系和资源总限，辅助测速失败单列。
- 本地和服务器隔离 CPU 环境各 7 项测试通过，含 200 组配对计数与直接枚举对照、投影及更新、边界与判门。两端协议摘要 66361e3d6c46916018f6c713184e44a7d1d1597ae0e95d94dddb6ba7f818b3b7 相同，22 项直接锁和父版 39、9 项锁通过。另经 SSH 校验服务器 r3 D BASE_s73 末权重字节。核对本地链接、30 组、240 段、226,950 帧次、432 个常规候选和 18 个动作阈值对，均为设计值。
- 设计冻结，运行锁待生成。未启动 GPU 或打开实验 GT，无真实分叉或科学成绩。用户授权提交推送，下一步由用户下发，服务器从 A 实现事件采集、分叉、训练与导出，按门推进至 R 回传即停。
