#!/usr/bin/env python3
"""Write S21 detector caches from the final EMA weights without reading annotations."""

import argparse
import csv
import time
from pathlib import Path

import torch

from run_s16_stage_a import json_dump, now, sha256_file
from run_s20 import require_visibility
from run_s21 import RUN, SPEC, experiment
from s21_pipeline import read


@torch.inference_mode()
def cache(condition,scope):
    require_visibility([1])
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    exp = experiment()
    import cv2
    from yolox.data import ValTransform
    from yolox.utils import postprocess

    cv2.setNumThreads(1)
    runtime = read(RUN/"runtime_lock.json")
    arm = runtime["arms"][condition]
    verification = read(RUN/f"{arm['train_run_id']}_verification.json")
    checkpoint = Path(verification["checkpoint"])
    if sha256_file(checkpoint)!=verification["checkpoint_sha256"]:
        raise RuntimeError("final EMA checkpoint changed")
    model = exp.get_model()
    saved = torch.load(checkpoint,map_location="cpu",weights_only=True)
    model.load_state_dict(saved["model"],strict=True)
    del saved
    model.to("cuda:0").eval()
    transform = ValTransform(rgb_means=(.485,.456,.406),std=(.229,.224,.225))
    source = read(RUN/"source_audit.json")
    if scope=="train":
        gate = read(RUN/"foundation_gates.json")
        if gate["decision"]!="FOUNDATION_GATE_MET" or gate["best_condition"]!=condition:
            raise RuntimeError("optional train32 cache requires the passing best arm")
        run_id = arm["eval_run_id"].replace("_dev8_","_train32_")
    else:
        run_id = arm["eval_run_id"]
    folder = RUN/"attempts"/run_id/"cache"
    folder.mkdir(parents=True)
    info = source[scope]
    per_sequence = {}
    start = now()
    for seq,row in info.items():
        began = time.monotonic()
        height,width = row["height"],row["width"]
        scale = min(exp.test_size[0]/height,exp.test_size[1]/width)
        path = folder/f"{seq}.csv"
        image_root = Path(row["path"])/"img1"
        elapsed = boxes_total = empty = 0
        with path.open("x",newline="") as handle:
            writer = csv.writer(handle,lineterminator="\n")
            writer.writerow(("frame","det_id","x1","y1","x2","y2","score","class_id"))
            for frame in range(1,row["frames"]+1):
                image = cv2.imread(str(image_root/f"{frame:08d}.jpg"))
                if image is None or image.shape[:2]!=(height,width):
                    raise RuntimeError(f"invalid image {seq}/{frame}")
                transformed,_ = transform(image,None,exp.test_size)
                tensor = torch.from_numpy(transformed)[None].to("cuda:0")
                torch.cuda.synchronize()
                t0 = time.monotonic()
                result = postprocess(model(tensor),1,.10,.70)[0]
                torch.cuda.synchronize()
                elapsed += time.monotonic()-t0
                if result is None:
                    empty += 1
                    continue
                boxes = result[:,:4].cpu().numpy()/scale
                scores = (result[:,4]*result[:,5]).cpu().numpy()
                for det_id,(bbox,score) in enumerate(zip(boxes,scores)):
                    writer.writerow((frame,det_id,*(float(v) for v in bbox),float(score),0))
                boxes_total += len(boxes)
        per_sequence[seq] = dict(path=str(path),sha256=sha256_file(path),frames=row["frames"],
                                 boxes=boxes_total,empty_frames=empty,detector_seconds=elapsed,
                                 wall_seconds=time.monotonic()-began)
        print(f"{run_id} {seq}: {row['frames']} frames, {boxes_total} boxes",flush=True)
    counts = (len(per_sequence),sum(row["frames"] for row in per_sequence.values()))
    key = "eval" if scope=="dev" else "train"
    if counts!=(SPEC["data"][f"{key}_sequences"],SPEC["data"][f"{key}_frames"]):
        raise RuntimeError("cache differs from frozen scope")
    json_dump(folder.parent/"summary.json",dict(
        status="COMPLETED",run_id=run_id,condition=condition,scope=scope,
        checkpoint_sha256=verification["checkpoint_sha256"],gt_read_by_inference=False,
        precision="fp32",input_size=list(exp.test_size),cache_conf=.10,nms_iou=.70,
        trainable_parameters=verification["trainable_params"],started_at=start,ended_at=now(),sequences=per_sequence,
    ))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("condition")
    parser.add_argument("scope",choices=("dev","train"))
    args=parser.parse_args()
    cache(args.condition,args.scope)
