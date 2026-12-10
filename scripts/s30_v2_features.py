"""Exact S21 frozen detector + S26 projection; ROI arrays can use anonymous RAM (S30 v2)."""
import argparse
from pathlib import Path
import time

import cv2
import numpy as np

from s30_v2_common import RUN, read, sha, worker_device, write


def extract(scope, names, physical):
    dev = worker_device(physical)
    cv2.setNumThreads(1)
    from s26_detector import StageBDetector

    pre = read(RUN / "preflight.json")
    source = pre["detector_s21"]
    if sha(source["path"]) != source["sha256"]:
        raise RuntimeError("S21 frozen detector changed")
    model = StageBDetector(dev, Path(source["path"]), extract_roi=True)
    bindings = read(RUN / "sports_feature_memory_lock.json")["bindings"]
    for seq in names:
        meta = pre["sequences"][scope][seq]
        folder = RUN / "sports_features" / scope / seq
        folder.mkdir(parents=True, exist_ok=False)
        dest = Path(bindings[scope][seq])
        (folder / "roi.bin").symlink_to(dest)
        counts = []
        t = time.monotonic()
        with (folder / "boxes.bin").open("xb") as fb, dest.open("wb") as fr:
            for frame in range(1, meta["frames"] + 1):
                path = Path(meta["path"]) / "img1" / f"{frame:0{meta['digits']}d}.jpg"
                img = cv2.imread(str(path))
                if img is None or img.shape[:2] != (meta["height"], meta["width"]):
                    raise RuntimeError("invalid input image")
                boxes, roi = model(img, conf_min=0.10)
                if not np.isfinite(roi).all() or not np.isfinite(boxes).all():
                    raise RuntimeError("nonfinite detector cache")
                boxes.tofile(fb)
                roi.tofile(fr)
                counts.append(len(boxes))
        np.savez(folder / "index.npz", offsets=np.r_[0, np.cumsum(counts, dtype=np.int64)])
        write(
            folder / "summary.json",
            dict(
                scope=scope,
                sequence=seq,
                frames=meta["frames"],
                boxes=sum(counts),
                empty_frames=counts.count(0),
                conf_min=0.10,
                nms_iou=0.70,
                roi_shape=[256, 7, 7],
                roi_dtype="float16",
                gt_read=False,
                physical_gpu=physical,
                detector=source,
                projection=pre["projection"],
                elapsed_seconds=time.monotonic() - t,
                storage="ROI exact anonymous RAM; detections/index persistent data disk",
                sha256={n: sha(folder / n) for n in ("boxes.bin", "roi.bin", "index.npz")},
            ),
        )
        print("FEATURE_DONE", scope, seq, sum(counts), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scope", required=True)
    p.add_argument("--sequences", required=True)
    p.add_argument("--physical", required=True, type=int)
    a = p.parse_args()
    extract(a.scope, a.sequences.split(","), a.physical)
