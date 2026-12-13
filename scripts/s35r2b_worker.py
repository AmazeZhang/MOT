#!/usr/bin/env python3
"""GPU worker running S35-rev2b persistent CA-BiSAM arms on assigned sequences (envs/sam2)."""

import argparse
import json
from pathlib import Path

import numpy as np

from s35r2b_common import now, worker_device, write
from s35r2b_engine import ArmConfig, EngineModels, run_sequence, write_mot_txt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--physical-gpu", type=int, required=True)
    p.add_argument("--split", required=True, choices=["train", "val", "test"])
    p.add_argument("--arm", required=True)
    p.add_argument("--seqs", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--amodal-ckpt", default="")
    p.add_argument("--cfg-json", default="")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--collect-amodal", action="store_true")
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args()

    device = worker_device(args.physical_gpu)
    overrides = json.loads(args.cfg_json) if args.cfg_json else {}
    if args.amodal_ckpt:
        overrides["amodal_ckpt"] = args.amodal_ckpt
    cfg = ArmConfig.for_arm(args.arm, overrides)

    out_dir = Path(args.out_dir)
    seqs = [s.strip() for s in args.seqs.split(",") if s.strip()]
    max_fr = args.max_frames if args.max_frames > 0 else None

    load_dino = cfg.use_m1 or cfg.use_m2
    models = EngineModels(device=device, load_dino=load_dino, amodal_ckpt=cfg.amodal_ckpt)

    for seq in seqs:
        txt_path = out_dir / "tracks" / cfg.arm_name / f"{seq}.txt"
        meta_path = out_dir / "meta" / cfg.arm_name / f"{seq}.json"
        if args.skip_existing and txt_path.exists() and meta_path.exists():
            continue

        res = run_sequence(
            models=models,
            split=args.split,
            seq=seq,
            cfg=cfg,
            max_frames=max_fr,
            collect_amodal_samples=args.collect_amodal,
        )
        write_mot_txt(res["rows"], txt_path)
        meta = dict(
            at=now(),
            physical_gpu=args.physical_gpu,
            arm=cfg.arm_name,
            split=args.split,
            sequence=seq,
            frames=res["frames"],
            max_frames_limit=max_fr,
            row_count=len(res["rows"]),
            elapsed_seconds=res["elapsed_seconds"],
            fps=res["fps"],
            peak_vram_gib=res["peak_vram_gib"],
            telemetry=res["telemetry"],
            island_logs=res["island_logs"],
            gt_read=False,
        )
        write(meta_path, meta)

        if args.collect_amodal and res["amodal_samples"] is not None:
            samp_dir = out_dir / "amodal_samples"
            samp_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                samp_dir / f"{seq}.npz",
                frames=np.asarray(res["amodal_samples"]["frames"], dtype=np.int32),
                features=np.asarray(res["amodal_samples"]["features"], dtype=np.float32),
                modal_boxes=np.asarray(res["amodal_samples"]["modal_boxes"], dtype=np.float32),
                img_wh=np.asarray(res["amodal_samples"]["img_wh"], dtype=np.float32),
            )


if __name__ == "__main__":
    main()
