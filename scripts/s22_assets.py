#!/usr/bin/env python3
"""Verify the frozen S21 inputs and write annotation-free S22 spatial feature caches."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import yaml

from export_s20 import cache_arrays
from run_s16_stage_a import GPU_UUIDS, PHYSICAL_GPUS, ROOT, SPLIT_PATH, json_dump, now, sha256_file
import run_s20 as upstream

PROTOCOL = ROOT/"manifests/protocols/s22_scheme_x_vit_vda_20261207.yaml"
SPEC = yaml.safe_load(PROTOCOL.read_text())
RUN = upstream.RUN.parent/SPEC["protocol_id"]
ENV = upstream.ENV/"bin/python"
SCORER = RUN.parents[1]/"envs/s01-motip/bin/python"
S21 = RUN.parent/"s21_clean_yolox_foundation_v2_20261207"
CONDITIONS = ("B1a_VIT_STATIC_BYTE","B1_WHOLEBOX_VIT","B2_VDA_MASK_ONLY","X_OUR_FULL")
DIM = 384
GRID = 7
BATCH_IMAGES = 4


def read(path):
    return json.loads(Path(path).read_text())


def audit():
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("input audit requires CUDA disabled")
    data = SPEC["data"]
    policy = SPEC["gpu_safety"]
    if (sha256_file(SPLIT_PATH)!=data["split_sha256"] or policy["physical_gpu_allowed"]!=PHYSICAL_GPUS
            or policy["six_gpu_uuids"]!=GPU_UUIDS or policy["physical_gpu_forbidden"]!=[0,5]):
        raise RuntimeError("frozen split or hardware whitelist mismatch")
    s21_report = ROOT/SPEC["predecessors"]["s21_report"]
    manifest = read(s21_report.parent/"run_manifest.json")
    records = {v["path"]:v["sha256"] for v in read(s21_report.parent/"artifacts.json")["files"] if v["location"]=="server"}
    terminal = S21/"pipeline_result.json"
    if (manifest["status"]!="COMPLETED" or manifest["gate"]["decision"]!="FOUNDATION_GATE_MET"
            or sha256_file(terminal)!=records[str(terminal)] or manifest["terminal"]!=read(terminal)):
        raise RuntimeError("S21 terminal or decision mismatch")
    frozen = data["frozen_detection_source"]
    cond = frozen["detector_condition"]
    training = manifest["training"][cond]
    checkpoint = Path(training["checkpoint"])
    digest = sha256_file(checkpoint)
    if digest!=training["checkpoint_sha256"] or digest!=records[str(checkpoint)]:
        raise RuntimeError("selected FPN weights mismatch")
    expected = yaml.safe_load(SPLIT_PATH.read_text())
    audited = {}
    counts = {}
    for scope,split in (("train","motion_train"),("dev","motion_dev")):
        run_id = frozen["run_id_train32" if scope=="train" else "run_id_dev8"]
        path = S21/"attempts"/run_id/"summary.json"
        if sha256_file(path)!=records[str(path)]:
            raise RuntimeError(f"S21 cache summary changed {scope}")
        summary = read(path)
        src = summary["sequences"]
        if (summary["run_id"]!=run_id or summary["status"]!="COMPLETED"
                or summary["checkpoint_sha256"]!=digest or summary["condition"]!=cond
                or summary["gt_read_by_inference"] or summary["cache_conf"]!=frozen["cache_conf_min"]
                or summary["nms_iou"]!=frozen["cache_nms_iou"] or set(src)!=set(expected[split]["sequences"])):
            raise RuntimeError(f"S21 cache recipe or sequence scope changed {scope}")
        inventory = upstream.sequence_inventory(src)
        audited[scope] = {}
        for seq,item in src.items():
            cache_path = Path(item["path"])
            if (sha256_file(cache_path)!=item["sha256"] or records[str(cache_path)]!=item["sha256"]
                    or inventory[seq]["frames"]!=item["frames"]):
                raise RuntimeError(f"S21 detection artifact mismatch: {seq}")
            cache_arrays(cache_path,item)
            audited[scope][seq] = dict(image=inventory[seq],detection=item)
        counts[scope] = {"sequences":len(src),"frames":sum(r["frames"] for r in src.values()),
                         "boxes":sum(r["boxes"] for r in src.values()),"summary_sha256":sha256_file(path)}
    if (set(audited["train"]) & set(audited["dev"]) or counts["train"]["frames"]!=34231
            or counts["train"]["boxes"]!=269354 or counts["dev"]["frames"]!=7565):
        raise RuntimeError("unexpected train/dev overlap or frozen counts")
    dino_file = RUN/"dinov2_vits14.quarantined.pth"
    dino = {
        "status":"REJECTED_PRETRAINING_OVERLAP_UNVERIFIABLE",
        "asset_url":"https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
        "evidence":"https://arxiv.org/html/2304.07193#S3",
        "reason":"Public source describes web-image retrieval and curated source datasets, with no image-level exclusion proof for DanceTrack. Weight bytes cannot establish the protocol's zero-exposure requirement.",
    }
    if dino_file.exists():
        dino.update(downloaded_bytes=dino_file.stat().st_size,downloaded_sha256=sha256_file(dino_file))
    result = dict(status="PASS",checked_at=now(),project_commit=upstream.git_output(ROOT,"rev-parse","HEAD"),
                  protocol_sha256=sha256_file(PROTOCOL),s21_terminal_sha256=sha256_file(terminal),
                  s21_artifact_index_sha256=sha256_file(s21_report.parent/"artifacts.json"),
                  s21_guarded_dev8_completed=True,counts=counts,sequences=audited,
                  overlap=0,primary_backbone_audit=dino,environment=upstream.environment(),
                  backbone=dict(name="s21_yolox_mot17ch_frozen_fpn_roi_tokens",path=str(checkpoint),
                  sha256=digest,source_commit=upstream.git_output(upstream.UPSTREAM,"rev-parse","HEAD"),
                  input_size=[800,1440],strides=[8,16,32],grid=[GRID,GRID],token_dim=DIM,
                  channel_projection="adaptive average over channel index to 128 per level, then concatenate",
                  fpn_autocast="fp16",roi_math="float32",storage_dtype="float16",gt_read_during_extraction=False))
    if result["backbone"]["source_commit"]!="bb2f6867a41082558d95ab47a854a3918de7831b" or upstream.git_output(upstream.UPSTREAM,"status","--porcelain","-uno"):
        raise RuntimeError("frozen PAFPN source checkout changed")
    json_dump(RUN/"source_audit.json",result)
    print("S22 input audit PASS",counts,flush=True)


def require_gpu(index):
    import torch
    if (index not in PHYSICAL_GPUS or os.environ.get("CUDA_VISIBLE_DEVICES")!=GPU_UUIDS[index]
            or os.environ.get("CUDA_DEVICE_ORDER")!="PCI_BUS_ID" or torch.cuda.device_count()!=1):
        raise RuntimeError("expected one explicitly allowlisted GPU UUID")
    torch.cuda.set_device(0)
    torch.set_num_threads(2)


def sequence_data(sequence):
    folder = RUN/"tokens"/sequence
    index = np.load(folder/"index.npz",allow_pickle=False)
    return index["boxes"],index["offsets"],np.load(folder/"tokens.npy",mmap_mode="r",allow_pickle=False)


def extract(worker_id,physical,seqs):
    import torch
    import torch.nn.functional as F
    import cv2
    from torchvision.ops import roi_align

    require_gpu(physical)
    cv2.setNumThreads(0)
    exp = upstream.experiment()
    from yolox.data import ValTransform

    audited = read(RUN/"source_audit.json")
    cfg = audited["backbone"]
    path = Path(cfg["path"])
    if sha256_file(path)!=cfg["sha256"]:
        raise RuntimeError("frozen PAFPN weight changed")
    model = exp.get_model().eval()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"],strict=True)
    backbone = model.backbone.cuda().eval()
    transform = ValTransform(rgb_means=(.485,.456,.406),std=(.229,.224,.225))
    inputs = audited["sequences"]["train"]|audited["sequences"]["dev"]
    for seq in seqs:
        began = time.monotonic()
        meta = inputs[seq]
        info,det = meta["image"],meta["detection"]
        folder = RUN/"tokens"/seq
        folder.mkdir(parents=True)
        cache = Path(det["path"])
        if sha256_file(cache)!=det["sha256"]:
            raise RuntimeError(f"cache changed {seq}")
        arrays = cache_arrays(cache,det)
        number = det["frames"]
        sizes = [len(arrays[frame]) if frame in arrays else 0 for frame in range(1,number+1)]
        offsets = np.append(0,np.cumsum(sizes)).astype("int64")
        all_boxes = np.concatenate([arrays[frame] for frame in range(1,number+1) if frame in arrays])
        np.savez(folder/"index.npz",offsets=offsets,boxes=all_boxes)
        features = np.lib.format.open_memmap(folder/"tokens.partial.npy",mode="w+",dtype=np.float16,
                                              shape=(det["boxes"],GRID*GRID,DIM))
        image_root = Path(info["path"])/"img1"
        width,height = info["width"],info["height"]
        scale = min(exp.test_size[0]/height,exp.test_size[1]/width)
        with torch.inference_mode():
            for left in range(0,number,BATCH_IMAGES):
                right = min(number,left+BATCH_IMAGES)
                if offsets[right]==offsets[left]:
                    continue
                images,boxes = [],[]
                for i in range(left,right):
                    frame = cv2.imread(str(image_root/f"{i+1:08d}.jpg"))
                    if frame is None or frame.shape[:2]!=(height,width):
                        raise RuntimeError(f"invalid ordered image {seq}/{i+1}")
                    processed,_ = transform(frame,None,exp.test_size)
                    images.append(processed)
                    boxes.append(torch.as_tensor(all_boxes[offsets[i]:offsets[i+1],:4]*scale,device="cuda"))
                batch = torch.from_numpy(np.stack(images)).cuda()
                with torch.autocast("cuda",dtype=torch.float16):
                    levels = backbone(batch)
                spatial = []
                for level,stride in zip(levels,cfg["strides"]):
                    roi = roi_align(level.float(),boxes,GRID,spatial_scale=1/stride,sampling_ratio=2,aligned=True)
                    roi = roi.flatten(2).transpose(1,2).contiguous()
                    spatial.append(F.adaptive_avg_pool1d(roi,DIM//3))
                tensor = torch.cat(spatial,dim=-1)
                if not torch.isfinite(tensor).all().item() or len(tensor)!=offsets[right]-offsets[left]:
                    raise RuntimeError(f"invalid feature cache {seq}/{left}")
                features[offsets[left]:offsets[right]] = tensor.cpu().numpy().astype("float16")
        features.flush()
        del features
        (folder/"tokens.partial.npy").rename(folder/"tokens.npy")
        record = dict(sequence=seq,worker_id=worker_id,physical_gpu=physical,frames=number,boxes=det["boxes"],
                      cache_sha256=det["sha256"],extractor_sha256=cfg["sha256"],gt_read=False,
                      index_sha256=sha256_file(folder/"index.npz"),tokens_sha256=sha256_file(folder/"tokens.npy"),
                      elapsed_seconds=time.monotonic()-began)
        json_dump(folder/"summary.json",record)
        print(f"{seq}: {number} frames, {det['boxes']} boxes, {record['elapsed_seconds']:.1f}s",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    cmd=parser.add_subparsers(dest="action",required=True)
    cmd.add_parser("audit")
    token=cmd.add_parser("extract")
    token.add_argument("worker_id")
    token.add_argument("physical",type=int)
    token.add_argument("sequences",nargs="+")
    args=parser.parse_args()
    if args.action=="audit":
        audit()
    else:
        extract(args.worker_id,args.physical,args.sequences)
