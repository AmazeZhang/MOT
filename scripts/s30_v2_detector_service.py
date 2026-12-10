"""Read-only MOT-env YOLOX service for genuine two-environment teacher timing (S30 v2)."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import torch

from s30_v2_common import RUN, read, worker_device


def serve(seq, physical):
    dev = worker_device(physical)
    cv2.setNumThreads(1)
    from s26_detector import StageBDetector, final_checkpoint

    model = StageBDetector(dev, final_checkpoint(), extract_roi=False)
    meta = read(RUN / "preflight.json")["sequences"]["dance_val"][seq]
    print(json.dumps(dict(status="READY")), flush=True)
    for line in sys.stdin:
        if line.strip() == "STOP":
            break
        frame = int(line)
        path = Path(meta["path"]) / "img1" / f"{frame:08d}.jpg"
        img = cv2.imread(str(path))
        boxes, _, _ = model(img, conf_min=0.10, profile=True)
        print(json.dumps(dict(boxes=boxes.tolist(), peak_vram_gib=torch.cuda.max_memory_allocated() / 2 ** 30)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sequence", required=True)
    p.add_argument("--physical", required=True, type=int)
    a = p.parse_args()
    serve(a.sequence, a.physical)
