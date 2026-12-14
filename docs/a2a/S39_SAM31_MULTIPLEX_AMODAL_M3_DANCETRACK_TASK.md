# 服务器实验任务书 · S39：`SAM 3.1 Object Multiplex` + 即插即用 `12K M3` 非模态精修与 `ST-IDC` 跨代基础模型扩展（DanceTrack `val25` 3 种子 + 盲测 `test35` 冲刺 `80–84+`）

- **协议 ID**：`s39_sam31_multiplex_amodal_m3_dancetrack_20261214`（`version: 1`，`Round 1 of 2`）
- **冻结协议**：[`manifests/protocols/s39_sam31_multiplex_amodal_m3_dancetrack_20261214.yaml`](../../manifests/protocols/s39_sam31_multiplex_amodal_m3_dancetrack_20261214.yaml)
- **状态**：`DESIGN_READY_NOT_RUN`（待用户推送并确认 `sam3.1_multiplex.pt` 权重就位后由服务器端执行）
- **报告出口**：`reports/feasibility/s39_sam31_multiplex_amodal_m3_dancetrack_20261214/`
- **数据盘运行目录**：`/media/imc/data/mot-data/runs/s39_sam31_multiplex_amodal_m3_dancetrack_20261214`
- **盲测提交目录（条件触发，绝不自动上传）**：`/media/imc/data/mot-data/submissions/s39/`

---

## 1. 研究目标与核心科学主张

在 Phase 1（`B2_PAFPN_RT` `61.80 test35`）与 Phase 2A（100% Apache 2.0 `SAM 2.1-L + 12K M3 + ST-IDC`，`DanceTrack test35 = 73.5` / `SportsMOT val45 = 78.63`）全部封板的基础上，用户已正式获得 **Meta `SAM 3.1`（`facebook/sam3.1`, `sam3.1_multiplex.pt`）** 权重。本轮 **S39** 验证两项高影响力主张：

1. **跨代基础模型零样本泛化（`SAM 2.1 → SAM 3.1`）**：将仅在 `SAM 2.1 + YOLOX-X` 上训出的 `12,292` 参数 `M3 AmodalRefinerMLP`（`m3_train40.pt`）**零重训直接插到 `SAM 3.1 Object Multiplex`**（`M31_A2_M3_ZERO_SHOT_SAM2`），检验模态-非模态几何精修是否跨基础模型代际依然直接涨点；
2. **冲击 DanceTrack 盲测 `80–84+` 真 SOTA**：用 `SAM 3.1 Object Multiplex`（原生 `text_prompt="person"`，零额外检测器训练）配合 `DanceTrack train40` 拟合的 `12K M3`（3 种子 `{13, 37, 73}`）与有界滑窗 `ST-IDC`（`W <= 60f`），系统对比 7 臂（`M31_A0..M31_A5`），过门后自动打包 4 份盲测 `test35` ZIP（含纯官方 `SAM 3.1` 基线 `M31_A0`、`M3` 零样本、`M3` 域内与最优连轨臂，**绝不自动上传**）。

> **许可边界透明声明**：Phase 1 与 Phase 2A（100% Apache 2.0 `SAM 2.1`）保持 100% 独立不可变；S39 明确标注为基于用户获批 Meta 许可权重的“基础模型代际扩展（Foundation-Model Scaling）”实验，**绝不将任何 HF Token 或凭据写入 Git 或报告日志**！

---

## 2. 硬件安全、环境隔离与权重接入规则

1. **物理 GPU 绝对禁区**：永久禁用物理 **GPU 0** 与 **GPU 5**；严格仅用固定 UUID `{1, 2, 3, 4, 6, 7}`（`CUDA_DEVICE_ORDER=PCI_BUS_ID`）。
2. **三历史环境零改动 + 新建 `sam31` 隔离环境**：
   - `mot-det (310)`、`sam2 (38)`、`dfine (59)` **100% 禁止修改**；
   - 新建独立环境 `/media/imc/data/mot-data/envs/sam31`，克隆官方 `https://github.com/facebookresearch/sam3.git` 至 `/media/imc/data/mot-data/third_party/sam3`（记录精确 commit hash）。
3. **权重接入优先级（Stage A0 自动扫描与确认，零泄密）**：
   - ① 优先检查 `/media/imc/data/mot-data/weights/sam31/sam3.1_multiplex.pt`；
   - ② 其次自动扫描用户直接上传至数据盘根目录 `/media/imc/data/mot-data/` 的 SAM 3.1 权重（检查 `/media/imc/data/mot-data/sam3.1_multiplex.pt` 及 `/media/imc/data/mot-data/*sam3*` 下的 `.pt/.pth/.safetensors` 文件或目录），确认实测文件名、字节数与 SHA-256 后软链接至 `/media/imc/data/mot-data/weights/sam31/`（不删用户原始上传文件）；
   - ③ 若本地均未找到，再尝试用服务器已有 HuggingFace 凭据（`~/.cache/huggingface/token` 或环境变量 `HF_TOKEN`）从 `facebook/sam3.1` 下载并锁定 SHA-256；
   - ④ 若皆无，干净退出并报告 `BLOCKED_MISSING_SAM31_WEIGHTS`（严禁伪造或降级为 SAM 2.1）。
4. **资源硬顶**：总墙钟 **`<= 9.5h`**、总卡时 **`<= 45.0 GPUh`**、新增磁盘 **`<= 25.0 GiB`**、单卡峰值显存 **`<= 22.0 GiB`**、单阶段修复上限 `2` 次。

---

## 3. 代码实现归属（服务器端新建隔离 `scripts/s39_*.py`，零改 `s36–s38`）

1. **`scripts/s39_preflight.py`**：硬件/环境锁、`facebookresearch/sam3` 安装与 `sam3.1_multiplex.pt` SHA-256 锁，并实测记录 `SAM 3.1` 真实 Python API（如 `build_sam3_multiplex_video_predictor` / `handle_stream_request`）及输出字典字段于 `runtime_lock.json`。
2. **`scripts/s39_sam31_engine.py`**：
   - 封装官方 `SAM 3.1 Object Multiplex` 视频流推理（`bfloat16`，`text_prompt="person"`），每帧提取与 `s36_amodal.py` **完全同构的 22 维特征遥测**（`modal_boxes`, `nu_i` 由同帧活跃掩码逐像素 argmax 排他占比计算, `ell_i` 掩码置信度/logit, `miou_i` 最大邻域掩码重叠, `roll_wh` 干净帧滑动尺度, `nearest_nbr_box`, 以及若 `SAM 3.1` 暴露目标指针则缓存 `obj_ptr`，否则显式零填充 256d 槽并在报告中透明披露），并可选对齐只读冻结 `train40 YOLOX-X` 检测框（用于 `M31_A1_RULE_CTRL` 与 `det_rel` 特征，且验证 `gt_read=false`）。
3. **`scripts/s39_stage_*.py` & `scripts/s39_report.py`**：复用只读 `s36_amodal.py`（`12,292` 参数 `AmodalRefinerMLP`）与 `s37_st_idc.py`（已含 2-cycle 防死锁的 `478K STIDCNet`），完成 Stage A1 冒烟 → Stage B (`train40` 缓存 & `dev8` 标定) → Stage C (`val25` 7 臂 × 3 种子) → Stage D (盲测 `test35` 4 包) → Stage E 报告与双审计。

---

## 4. 分阶段执行顺序与自动推进闸门

| 阶段 | 执行内容 | 门限与 `on_fail` 规则 |
| :--- | :--- | :--- |
| **Stage A0** | 6 卡 UUID 锁；三环境不变性校验；建 `/media/imc/data/mot-data/envs/sam31` 与 `third_party/sam3`；锁定 `sam3.1_multiplex.pt` SHA-256 与 API 字段。 | 缺权重则 `BLOCKED_MISSING_SAM31_WEIGHTS` 停机；通过自动进 A1。 |
| **Stage A1**<br>*(GPU 1 冒烟)* | 在 GPU 1 对 `dancetrack0004`（1,203 帧）跑 `SAM 3.1 Multiplex (bf16, text_prompt="person")`，实测峰值显存、FPS、6 卡投影耗时与 `M31_A0` HOTA。 | **门限**：显存 `<= 22.0 GiB`、6 卡 `train40+val25` 投影 `<= 4.0h`、`dt0004 M31_A0 >= 62.0`、零 NaN。未过即止并导出诊断。 |
| **Stage B** | 6 卡并行缓存 `DanceTrack train40`（40 段 / `41,796` 帧）`SAM 3.1` 遥测；对 3 种子 `{13, 37, 73}` 严格在 `motion_train32 → motion_dev8` 标定 `A3/A4/A5` 阈值并在全 `train40` 终训 `12K M3` 与 `478K ST-IDC`。 | `40/40` 完备且 `gt_read=false` 自动进 C。 |
| **Stage C**<br>*(未见 `val25`)* | 6 卡并行缓存未见 `DanceTrack val25`（25 段 / `25,508` 帧，`gt_read=false`），统一 CPU TrackEval 评全部 **7 臂 × 3 种子**：`M31_A0`、`M31_A1`、**`M31_A2_ZERO_SHOT_SAM2`**、`M31_A2_INDOMAIN`、`M31_A3_KIN`、`M31_A4_ST_IDC`、`M31_A5_SPLIT`；测 GPU 1 `dt0004` FPS/VRAM 与下游模块 `200f / 260f→200f` 因果截断 `0` 误差。 | **晋级门**：`M31_A2_INDOMAIN (3-seed) >= M31_A0 + 1.00` 且 `max(M31_A0..A5) >= 72.00`。通过自动进 D；未过跳过 D 进 E。 |
| **Stage D**<br>*(盲测 `test35`)* | 6 卡并行跑盲测 `DanceTrack test35`（35 段 / `38,551` 帧，`gt_read=false`），按锁定 `seed=73` 打包 **4 份 ZIP** 至 `/media/imc/data/mot-data/submissions/s39/`：`M31_A0_NATIVE_SAM31`、`M31_A2_M3_ZERO_SHOT_SAM2`、`M31_A2_M3_INDOMAIN` 及最优连轨臂（`M31_A3/A4/A5`）。**严禁自动上传！** | 4/4 ZIP 校验全过自动进 E。 |
| **Stage E** | 导出完整报告包至 `reports/feasibility/s39_sam31_multiplex_amodal_m3_dancetrack_20261214/`，完成双独立只读审阅（`EXPERIMENT_AUDIT.md` & `CLAIMS_FROM_RESULTS.md`），更新 `reports/README.md`、`docs/progress_log.md`、`docs/a2a/LATEST.md` 后**停机待审**（绝不自动 `commit/push` 或上传）。 | 全账本 SHA-256 零误差、`max_abs_diff = 0.0`。 |
