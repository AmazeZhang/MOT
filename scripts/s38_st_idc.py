#!/usr/bin/env python3
"""S38 ST-IDC trainer & cycle-safe bounded-lookahead linker (reuses S37 cycle-guarded logic)."""

import argparse
import json
from pathlib import Path

from s37_st_idc import (
    ENDPOINT_LEN,
    STIDCNet,
    Tracklet,
    W_LOOKAHEAD,
    build_a2_tracklets_from_cache,
    link_tracklets_bounded,
    split_tracklets_on_severe_collision,
    train_st_idc_model_s37,
)
from s38_common import DANCE_ROOT, split_sequences, worker_device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--physical-gpu", type=int, required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--gt-root", default=str(DANCE_ROOT / "train"))
    p.add_argument("--amodal-ckpt", required=True)
    p.add_argument("--train-split", required=True)
    p.add_argument("--out-ckpt", required=True)
    p.add_argument("--curve-csv", required=True)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--seed", type=int, default=73)
    args = p.parse_args()

    dev = worker_device(args.physical_gpu)
    splits = split_sequences()
    seqs = splits[args.train_split] if args.train_split in splits else [s.strip() for s in args.train_split.split(",") if s.strip()]
    summary = train_st_idc_model_s37(
        cache_dir=Path(args.cache_dir),
        gt_train_root=Path(args.gt_root),
        amodal_ckpt=Path(args.amodal_ckpt),
        train_seqs=seqs,
        out_ckpt=Path(args.out_ckpt),
        curve_csv=Path(args.curve_csv),
        seed=args.seed,
        epochs=args.epochs,
        device=str(dev),
    )
    print("S38 ST-IDC TRAIN COMPLETE:", json.dumps(summary, indent=2))


__all__ = [
    "ENDPOINT_LEN",
    "STIDCNet",
    "Tracklet",
    "W_LOOKAHEAD",
    "build_a2_tracklets_from_cache",
    "link_tracklets_bounded",
    "split_tracklets_on_severe_collision",
    "train_st_idc_model_s37",
]


if __name__ == "__main__":
    main()
