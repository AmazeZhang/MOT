# 05 · 服务器核心资产二次备份整理与压缩规范（S26–S33 收敛归档）

- **备份目标目录（服务器端）**：`/media/imc/data/mot-data/backups/thesis_convergence_20261212/`
- **适用范围**：覆盖 S25 备份之后（S26–S33 + S34 论文补齐产物）的全部核心权重、官方盲测提交包、论文收敛图表、权威报告 CSV 与环境锁文件，便于用户通过 `scp` / `rsync` 下载至本地硬盘或网盘完成**二次冷备份**。
- **核心原则**：**只打包“不可替代或训练产出”的高价值核心文件，严格排除几十 GB 的可再生原图帧与临时磁盘特征缓存**，保证主备份包轻巧（`~1.2–2.0 GB`）、校验完备、可离线还原全部论文结果。

---

## 一、分包结构与必含内容清单

### 分包 1 · 必存核心包：`mot_thesis_s26_s33_core_must_keep_20261212.tar.gz`（预计 ~1.2–2.0 GB）

| 类别 | 服务器源路径 / 精确内容 | 说明与校验要求 |
|---|---|---|
| **1. 核心检测器权重（2 个）** | ① S26 冻结 `train40 YOLOX-X 800×1440` 最终权重（DanceTrack / SportsMOT 底座）<br>② `/media/imc/data/mot-data/runs/s31_hybrid_motion_occ_mechanism_and_mot17_20261210/acquisition/ablation_candidate/bytetrack_ablation.pth.tar` | 核验 `bytetrack_ablation` SHA-256 = `26cb8d2808664e5068a4c812d53becbc948b47fd6eacf2b45db049ab40c48b1a`；**严禁混入 `bytetrack_x_mot17.pth.tar`** |
| **2. 核心 `356K` 关联器全部最终权重（20+ 个，总计 < 80 MB）** | ① **DanceTrack (S26/S27)**：`B1_PAFPN_RT` 与 `B2_PAFPN_RT` 全部 `seeds 13, 37, 73` 最终权重与标定 JSON<br>② **SportsMOT (S30 v2)**：`B1_PAFPN_RT`、`B2_PAFPN_RT_Y2`、`B2_SAM2_DISTILL` 全部 `seeds 13, 37, 73` 最终权重<br>③ **MOT17 (S32 Part 1)**：`B1_PAFPN_RT_INDOMAIN` 与 `B2_PAFPN_RT_INDOMAIN` 全部 `seeds 13, 37, 73` 最终权重<br>④ **S34 新增消融权重**：`PAFPN_MASK_ONLY_K3`、`PAFPN_QMEM_ONLY_K0`、`PAFPN_B2_K1`、`PAFPN_B2_K5`（`seed 73`） | 仅打包最终 `epoch 6` 权威权重与标定回执，跳过中间临时检查点 |
| **3. DanceTrack 官方盲测 `test35` 提交包（7 份，约 47 MB）** | `/media/imc/data/mot-data/submissions/s27/` 下全部 7 份已校验 ZIP（`B0_OCSORT_USEBYTE.zip` + `B1/B2_PAFPN_RT_{s13,s37,s73}.zip`） | 逐一核对与 `docs/milestones/dancetrack_test35_codabench_20261209.md` 一致的字节数与 SHA-256 |
| **4. 论文收敛文档、图表与全量权威报告** | ① `docs/thesis_paper_pack/`（含 S34 新生成全部 300 DPI 高清定性/定量图）<br>② `reports/feasibility/` 与 `reports/baselines/` 下 S21–S34 全部权威报告、CSV、`EXPERIMENT_AUDIT.md`、`CLAIMS_FROM_RESULTS.md`<br>③ `manifests/protocols/` 与 `docs/a2a/` 全量协议与任务书 | 确保脱机环境也能直接核对论文每一个数字 |
| **5. 核心代码与环境依赖锁** | ① `src/`、`scripts/`、`configs/`（不含 `local/` 密钥与 `.git` 大对象）<br>② `mot-det`、`sam2`、`fdta` 三个环境的 `pip freeze` 文本锁文件 | 不打包 conda/venv 二进制目录 |

---

### 分包 2 · 可选上游大权重冷备包：`mot_thesis_s26_s33_aux_sota_weights_20261212.tar.gz`（预计 ~2.6 GB）

> 均为公开上游可重新下载权重，若本地磁盘空间充裕建议一并下载，便于日后完全离线复现 S30 / S32 / S33 与下一阶段 SOTA 研究：

| 文件名 | 服务器路径 | 预期字节数 / SHA-256 |
|---|---|---|
| `sam2.1_hiera_large.pt` | `/media/imc/data/mot-data/weights/sam2/sam2.1_hiera_large.pt` | `898,083,611 B` · `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318` |
| `sam2.1_hiera_small.pt` | `/media/imc/data/mot-data/weights/sam2/sam2.1_hiera_small.pt` | 实测字节与 SHA-256 写入清单 |
| `FDTA/DanceTrack.pth` | `/media/imc/data/mot-data/weights/fdta/DanceTrack.pth` | `789,476,548 B` · `8fed9a07ab281e1cc733aa3d89a5f22c06ad3985ae5be35ba184ca1ca8bc56c9` |
| `FDTA/SportsMOT.pth` | `/media/imc/data/mot-data/weights/fdta/SportsMOT.pth` | `789,508,422 B` · `fd3769f4485ff77120d8fff84c09609437a925e1ce204b2982035be39641104a` |

---

## 二、明确排除目录（严禁打进备份包）

1. **原始数据集解压图像与视频帧**（DanceTrack / SportsMOT / MOT17 原图目录）；
2. **大体量可再生特征缓存**（`roi.bin`、`tokens.npy`、临时匿名内存转储、全视频 SAM2 中间掩码）；
3. **Python / Conda 虚拟环境二进制目录**（`/home/imc/anaconda3/envs/*`、`/media/imc/data/mot-data/envs/*`）；
4. **敏感凭据与忽略目录**（`local/` 中主机密钥、`.env`、`~/.ssh` 等）；
5. **未授权覆写**：保留历史 S25 备份包（`mot_core_thesis_bundle_20261208.tar.gz` 等），绝不删除或覆写任何 S21–S33 原始运行目录。

---

## 三、服务器端打包验收标准与用户下载指引

1. **服务器必须完成的校验**：
   - 使用原子临时文件写入后重命名（禁止残留 `.partial`）；
   - 生成 `/media/imc/data/mot-data/backups/thesis_convergence_20261212/SHA256SUMS.txt` 与 `backup_manifest.json`（逐项列出包内相对路径、文件数、原始字节数、压缩包字节数与 SHA-256）；
   - 对两个 `.tar.gz` 执行 `tar -tzf` 全列表完整性检查与 `sha256sum -c SHA256SUMS.txt` 自检，并将精简版核验回执写入 Git 报告 `reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/backup_verification.json`。
2. **用户本地二次保存命令示例**（待 S34 回传核验后在本地 Mac 终端执行）：
   ```bash
   mkdir -p ~/MOT_Backup_20261212
   rsync -avP <server_user>@<server_host>:/media/imc/data/mot-data/backups/thesis_convergence_20261212/ ~/MOT_Backup_20261212/
   cd ~/MOT_Backup_20261212 && shasum -a 256 -c SHA256SUMS.txt
   ```


---

## 四、Phase 2 核心资产二次冷备归档（S35–S38 · 已由 S38 Stage P 校验 `PASS`）

- **备份目录（服务器端）**：`/media/imc/data/mot-data/backups/phase2_closure_20261214/`
- **压缩包**：`mot_thesis_s35_s38_phase2_core_20261214.tar.gz`（**`970,656,120` 字节 / `925.69 MiB`**，内含 **`570`** 个文件，原始总字节 `1,046,590,314 B`）
- **SHA-256**：`48c58f959f6c6e022f0b1e6fe431cb7f1ca212e569fccd43cfe61757d4c8ee89`（`tar -tzf` 与 `sha256sum -c SHA256SUMS.txt` 均验收 `OK`，零原图/特征缓存/环境/密钥）
- **包含内容**：S35–S38 全部训练权重（`12K M3`、`478K ST-IDC`、SportsMOT `D-FINE-X`）、S36-rev2 盲测 `test35` 三份已评 ZIP、S35–S38 全量脚本、协议与权威报告包。

### 本地一键拉取 Phase 1 + Phase 2 全套冷备命令

```bash
# 1. 拉取 Phase 1 冷备（S26–S34，核心包 1.12 GiB + 辅助大权重包 2.29 GiB）
mkdir -p ~/MOT_Backup_Full/phase1_s26_s34 ~/MOT_Backup_Full/phase2_s35_s38
rsync -avP <server_user>@<server_host>:/media/imc/data/mot-data/backups/thesis_convergence_20261212/ ~/MOT_Backup_Full/phase1_s26_s34/
(cd ~/MOT_Backup_Full/phase1_s26_s34 && shasum -a 256 -c SHA256SUMS.txt)

# 2. 拉取 Phase 2 冷备（S35–S38，核心包 925.7 MiB）
rsync -avP <server_user>@<server_host>:/media/imc/data/mot-data/backups/phase2_closure_20261214/ ~/MOT_Backup_Full/phase2_s35_s38/
(cd ~/MOT_Backup_Full/phase2_s35_s38 && shasum -a 256 -c SHA256SUMS.txt)
```
