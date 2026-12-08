# MOT 课题核心成果二次备份整理方案（2026-12-08）

> **用途：** 供服务器侧按清单整理、核验哈希并打包压缩到 `/media/imc/data/mot-data/backups/mot_thesis_archive_20261208/`，方便用户下载到本地或云盘做**只读二次备份**。
> **安全红线：** 只读复制与归档，**严禁移动、删除或修改**原始 `runs/`、`weights/`、`submissions/` 或 Git 仓库目录；**严禁使用 GPU**（纯 CPU 打包）；不自动 `git commit/push`。

---

## 一、推荐分层打包结构（两档按需下载）

建议在服务器数据盘创建临时整理目录 `/media/imc/data/mot-data/backups/mot_thesis_archive_20261208/`，产出两个独立压缩包（另附全局 `SHA256SUMS.txt`）：

### 包 1：`mot_core_thesis_bundle_20261208.tar.gz`（必存核心包，预计压缩后约 **500–750 MB**）

包含“**全部论文可复现核心代码 + 报告证据 + 自训核心权重 + CodaBench 提交包**”，即使服务器清空也能 100% 保留论文全部结论、权重与提交物：

```text
mot_core_thesis_bundle_20261208/
├── 00_MANIFEST_AND_SHA256.txt              # 归档时间、Git HEAD commit、逐文件 SHA-256 与大小
├── 01_repo_snapshot/                       # Git 仓库干净快照（git archive HEAD，不含 .git 与 local/ 密钥）
│   └── MOT_repo_head.tar
├── 02_detector_weights/                    # S21 自训洁净检测底座（最耗算力、不可丢失）
│   └── s21_yolox_mot17ch_train32_clean_final.pth
│       # 源路径: /media/imc/data/mot-data/runs/s21_clean_yolox_foundation_v2_20261207/attempts/s21_b_mot17ch_v1/final.pth
│       # 大小: 396,655,666 bytes | SHA256 前缀: fdc735fba619
├── 03_association_weights/                 # 全部 16 份轻量关联/消融权重（合计仅 ~36 MB！）
│   ├── dancetrack_core_3seeds/             # 主方法 B2 与等参对照 B1（seeds 13, 37, 73）
│   │   ├── B1_WHOLEBOX_VIT_s13.pt          # s22b/train/s22b_b_train1_v1/final.pt (02fb1f22579e)
│   │   ├── B2_VDA_MASK_ONLY_s13.pt         # s22b/train/s22b_b_train2_v1/final.pt (71481188d15e)
│   │   ├── B1_WHOLEBOX_VIT_s37.pt          # s23/train/s23_b_train00_v1/final.pt (fa2f5cd86ef3)
│   │   ├── B2_VDA_MASK_ONLY_s37.pt         # s23/train/s23_b_train01_v1/final.pt (aa3212a722f7)
│   │   ├── B1_WHOLEBOX_VIT_s73.pt          # s23/train/s23_b_train02_v1/final.pt (954c22b61815)
│   │   └── B2_VDA_MASK_ONLY_s73.pt         # s23/train/s23_b_train03_v1/final.pt (a88b541b57c1)
│   ├── dancetrack_s23_ablations_and_long/  # 2x2 组件消融 + LONG 扩展对照组（seed 13）
│   │   ├── B2_MASK_POOL_UNIFORM_MEM_s13.pt # s23/train/s23_b_train04_v1/final.pt (7d52960c1a1f)
│   │   ├── B2_QMEM_ONLY_WHOLEBOX_s13.pt    # s23/train/s23_b_train05_v1/final.pt (15894d9a1749)
│   │   ├── B1_LONG_s13.pt                  # s23/train/s23_b_train06_v1/final.pt (5c9e6315d1ae)
│   │   └── B2_LONG_s13.pt                  # s23/train/s23_b_train07_v1/final.pt (4efaf67c70bf)
│   └── sportsmot_indomain_3seeds/          # S24 SportsMOT 域内复训 3 种子权重
│       ├── B1_WHOLEBOX_VIT_s13.pt          # s24/sports_training/B1_WHOLEBOX_VIT_s13/final.pt (b7b16ad4192c)
│       ├── B1_WHOLEBOX_VIT_s37.pt          # s24/sports_training/B1_WHOLEBOX_VIT_s37/final.pt (74888e7bcb11)
│       ├── B1_WHOLEBOX_VIT_s73.pt          # s24/sports_training/B1_WHOLEBOX_VIT_s73/final.pt (ab13073ffcfc)
│       ├── B2_VDA_MASK_ONLY_s13.pt         # s24/sports_training/B2_VDA_MASK_ONLY_s13/final.pt (47295471f561)
│       ├── B2_VDA_MASK_ONLY_s37.pt         # s24/sports_training/B2_VDA_MASK_ONLY_s37/final.pt (78a954a971d7)
│       └── B2_VDA_MASK_ONLY_s73.pt         # s24/sports_training/B2_VDA_MASK_ONLY_s73/final.pt (3ae593a0bf2a)
├── 04_test35_codabench_submissions/        # 全部 9 份已验 DanceTrack test35 官方提交 ZIP（合计 ~60 MB）
│   ├── B0_OCSORT_USEBYTE_s0_STRICT_HIGH_EMIT.zip     # 2eecd0386ec9
│   ├── B0_KALMAN_MATCHED_s0_STRICT_HIGH_EMIT.zip     # 9899cc65bc94
│   ├── B1a_VIT_STATIC_BYTE_s0_STRICT_HIGH_EMIT.zip   # 48fe0f5456f1
│   ├── B1_WHOLEBOX_VIT_s13_STRICT_HIGH_EMIT.zip      # 25d7d0a06978
│   ├── B2_VDA_MASK_ONLY_s13_STRICT_HIGH_EMIT.zip     # 8bd21bd5d40c
│   ├── B1_WHOLEBOX_VIT_s37_STRICT_HIGH_EMIT.zip      # 8f58cba3e633
│   ├── B2_VDA_MASK_ONLY_s37_STRICT_HIGH_EMIT.zip     # 8065733a25ef
│   ├── B1_WHOLEBOX_VIT_s73_STRICT_HIGH_EMIT.zip      # bbac34776970
│   └── B2_VDA_MASK_ONLY_s73_STRICT_HIGH_EMIT.zip     # b4ec06fcea93
└── 05_final_trajectories_and_locks/        # 方便后续画论文对比图/复算 TrackEval（不含海量 ViT token）
    ├── s23_runtime_and_calibration_jsons/  # s23 runtime_lock.json + calibration/*/summary.json + official_*/score_bundle.json
    ├── s24_runtime_and_calibration_jsons/  # s24 phase_b_gate.json + phase2_runtime_lock.json + calibration + official/*/bundle.json
    └── s24_val25_and_sportsmot_trackers/   # S24 最终产出轨迹 txt（val25 STRICT_HIGH_EMIT + sports_zero + sports_in，供论文画图）
```

### 包 2：`mot_optional_aux_weights_and_dets_20261208.tar.gz`（可选扩展包，约 **1.5–2.0 GB**）

如果本地硬盘充裕、希望未来不用重新联网下预训练权重或重跑检测推理，可加打这个辅包：
- `s21_yolox_coco_ext24_clean_final.pth`（`396.7 MB`，`9453d19f9622`）—— S21 纯 COCO 初始化备用洁净检测器；
- `yolox_x_coco.pth`（`793.4 MB`，`6ad4cc404c04`）与 `bytetrack_x_mot17.pth.tar`（`792.8 MB`，`e3945f3523fd`）—— 原始检测初始化权重；
- `ViT_B_16_Weights.IMAGENET1K_V1` 本地 torchvision 缓存文件（约 `346 MB`，`c867db91d3e1`）；
- `S21 / S23 / S24` 各拆分检测框缓存文件（纯框坐标，不含图像和 ViT token 矩阵，体积较小，可直接加速后续画图或推理复算）。

---

## 二、明确排除（不要打进二次备份包，避免动辄几十上百 GB）

1. **原始视频帧数据集与下载压缩包：** `/media/imc/data/mot-data/datasets/` 与 `/media/imc/data/mot-data/downloads/`（公开数据集可随时按 `manifests/` 哈希重新下载）；
2. **海量中间特征矩阵 `tokens.npy`：** S22b / S23 的 `7×7×768` float16 ViT token 缓存（单个拆分可达 `15–25 GiB`，且由检测框+权重 100% 确定性再生）；
3. **Conda 环境与第三方源码缓存：** `/media/imc/data/mot-data/envs/`、`third_party/`、历史废弃尝试 `failed_attempts/`（核心失败记录的 JSON 摘要已在 Git `reports/` 内永久留档）；
4. **宿主机私密与忽略文件：** 仓库内的 `local/` 目录、SSH 密钥、Token 或任何环境凭证。

---

## 三、给服务器的整理验收要求

1. **先校验后复制：** 复制每份 `.pt / .pth / .zip` 前必须比对上方列出的 SHA-256 前缀；有任何不一致立刻报错中止，不静默跳过；
2. **不触碰原始运行目录：** 全部以 `cp -p`（只读拷贝）汇入 `/media/imc/data/mot-data/backups/mot_thesis_archive_20261208/`；
3. **生成校验清单与体积汇报：** 打包完成后运行 `tar -tzf` 抽检完整性并生成 `SHA256SUMS.txt`，向用户汇报两个 `.tar.gz` 的精确路径、字节大小（MB/GB）与 SHA-256，供用户 `scp` / 下载做二次保存。
