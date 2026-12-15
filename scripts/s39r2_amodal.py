#!/usr/bin/env python3
"""S39-rev2 M3: Direct reuse of verified 12K AmodalRefinerMLP on calibrated SAM 3.1 rollouts."""

import argparse
import json
from pathlib import Path

from s37_amodal import (
    AmodalRefinerMLP,
    FEAT_DIM,
    MAX_PARAMS,
    apply_amodal_delta,
    build_amodal_feature,
    build_features_from_cache_npz,
    build_training_arrays,
    decode_delta_batch_np,
    decode_delta_torch,
    giou_loss,
    load_gt_by_frame,
    train_amodal_model,
)
from s39r2_common import DANCE_ROOT, split_sequences, worker_device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--physical-gpu", type=int, required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--gt-root", default=str(DANCE_ROOT / "train"))
    p.add_argument("--train-split", required=True)
    p.add_argument("--out-ckpt", required=True)
    p.add_argument("--curve-csv", required=True)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--seed", type=int, default=73)
    args = p.parse_args()

    dev = worker_device(args.physical_gpu)
    splits = split_sequences()
    seqs = splits[args.train_split] if args.train_split in splits else [s.strip() for s in args.train_split.split(",") if s.strip()]
    summary = train_amodal_model(
        cache_dir=Path(args.cache_dir),
        gt_train_root=Path(args.gt_root),
        train_seqs=seqs,
        out_ckpt=Path(args.out_ckpt),
        curve_csv=Path(args.curve_csv),
        seed=args.seed,
        epochs=args.epochs,
        device=str(dev),
    )
    print("S39R2 M3 TRAIN COMPLETE:", json.dumps(summary, indent=2))


__all__ = [
    "AmodalRefinerMLP",
    "FEAT_DIM",
    "MAX_PARAMS",
    "apply_amodal_delta",
    "build_amodal_feature",
    "build_features_from_cache_npz",
    "build_training_arrays",
    "decode_delta_batch_np",
    "decode_delta_torch",
    "giou_loss",
    "load_gt_by_frame",
    "train_amodal_model",
]


if __name__ == "__main__":
    main()
