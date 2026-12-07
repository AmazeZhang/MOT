#!/usr/bin/env python3
"""Cache the fixed S20 detector outputs on GPU1 without opening GT."""

import csv
import time
from pathlib import Path
import sys

import torch

from run_s20 import CONDITIONS, EVAL_IDS, INPUT_SIZE, RUN, WEIGHTS, experiment, read, require_visibility, sha256_file
from run_s16_stage_a import json_dump, now


@torch.inference_mode()
def cache(index):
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
    source = read(RUN/"source_audit.json")
    if index == 0:
        path, checksum = WEIGHTS, source["coco"]["sha256"]
        exp.num_classes = 80
    else:
        trained = read(RUN/"training_verification.json")
        path, checksum = Path(trained["checkpoint"]), trained["checkpoint_sha256"]
    if sha256_file(path) != checksum:
        raise RuntimeError("checkpoint differs from S20 lock")
    model = exp.get_model()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"], strict=True)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.to("cuda:0").eval()
    transform = ValTransform(rgb_means=(.485,.456,.406),std=(.229,.224,.225))
    condition = CONDITIONS[index]
    run_id = EVAL_IDS[index]
    attempt = RUN/"attempts"/run_id
    (attempt/"cache").mkdir(parents=True)
    summaries = {}
    started_at = now()
    for sequence,info in source["dev"].items():
        started = time.monotonic()
        output = attempt/"cache"/f"{sequence}.csv"
        frames = info["frames"]
        count = 0
        empty = 0
        seconds = 0.0
        with output.open("x", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(("frame","det_id","x1","y1","x2","y2","score","class_id"))
            for frame in range(1,frames+1):
                image = cv2.imread(str(Path(info["path"])/"img1"/f"{frame:08d}.jpg"))
                if image is None or tuple(image.shape[:2]) != (info["height"],info["width"]):
                    raise RuntimeError(f"invalid evaluation image {sequence}/{frame}")
                transformed,_ = transform(image,None,INPUT_SIZE)
                tensor = torch.from_numpy(transformed)[None].to("cuda:0")
                torch.cuda.synchronize()
                t0 = time.monotonic()
                result = model(tensor)
                # COCO person class is index zero. Keep its posterior before single-class NMS.
                raw_person = result[..., :6].contiguous()
                output_person = postprocess(raw_person,1,.10,.70)[0]
                torch.cuda.synchronize()
                seconds += time.monotonic()-t0
                if output_person is None:
                    empty += 1
                    continue
                scaled = output_person[:, :4].cpu().numpy()
                boxes = scaled / min(INPUT_SIZE[0]/info["height"],INPUT_SIZE[1]/info["width"])
                scores = (output_person[:,4]*output_person[:,5]).cpu().numpy()
                for det_id,(box,score) in enumerate(zip(boxes,scores)):
                    writer.writerow((frame,det_id,*(float(x) for x in box),float(score),0))
                count += len(boxes)
        summaries[sequence] = dict(path=str(output),sha256=sha256_file(output),frames=frames,
                                   boxes=count,empty_frames=empty,detector_seconds=seconds,
                                   wall_seconds=time.monotonic()-started)
        print(f"{run_id} {sequence}: {frames} frames, {count} cached boxes",flush=True)
    if sum(v["frames"] for v in summaries.values()) != 7565 or len(summaries) != 8:
        raise RuntimeError("dev8 coverage drift")
    json_dump(attempt/"summary.json",dict(status="COMPLETED",run_id=run_id,condition=condition,
              checkpoint_sha256=checksum,gt_read_by_inference=False,precision="fp32",
              input_size=INPUT_SIZE,cache_conf=.10,nms_iou=.70,trainable_parameters=params,
              started_at=started_at,ended_at=now(),sequences=summaries))


if __name__=="__main__":
    cache(int(sys.argv[1]))
