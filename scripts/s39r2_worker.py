#!/usr/bin/env python3
"""GPU worker for S39-rev2: calibrated SAM 3.1 Object Multiplex rollout & optional M3/ST-IDC."""

import argparse
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from pathlib import Path
import time

import torch

from s39r2_common import SAM31_CKPT, now, worker_device, write
from s39r2_sam31_engine import Sam31MultiplexEngine, write_mot_txt
from s39r2_st_idc import STIDCNet, build_a2_tracklets_from_cache, link_tracklets_bounded, split_tracklets_on_severe_collision


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--physical-gpu", type=int, required=True)
    p.add_argument("--img-root", required=True)
    p.add_argument("--det-root", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--seqs", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--cache-dir", default="")
    p.add_argument("--amodal-ckpt", default="")
    p.add_argument("--st-idc-ckpt", default="")
    p.add_argument("--st-thresh", type=float, default=0.50)
    p.add_argument("--prob-thresh", type=float, default=0.50)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--max-num-objects", type=int, default=128)
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args()

    device = worker_device(args.physical_gpu)
    img_root = Path(args.img_root)
    det_root = Path(args.det_root)
    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    seqs = [s.strip() for s in args.seqs.split(",") if s.strip()]
    max_fr = args.max_frames if args.max_frames > 0 else None

    use_rule = args.arm.endswith("_RULE_CTRL")
    use_m3 = any(tag in args.arm for tag in ("_M3_", "_KIN", "_ST_IDC", "_SPLIT"))
    use_st = any(tag in args.arm for tag in ("_ST_IDC", "_SPLIT"))
    use_kin = "_KIN" in args.arm
    use_split = "_SPLIT" in args.arm
    is_linked = use_st or use_kin

    engine = Sam31MultiplexEngine(
        device=device,
        ckpt_path=SAM31_CKPT,
        amodal_ckpt=args.amodal_ckpt if use_m3 else "",
        max_num_objects=args.max_num_objects,
        multiplex_count=16,
        prob_thresh=args.prob_thresh,
        batch_size=args.batch_size,
    )
    st_model = None
    if use_st:
        ckpt = torch.load(args.st_idc_ckpt, map_location="cpu", weights_only=True)
        st_model = STIDCNet()
        st_model.load_state_dict(ckpt["state_dict"])
        st_model.eval()

    for seq in seqs:
        txt_path = out_dir / "tracks" / args.arm / f"{seq}.txt"
        meta_path = out_dir / "meta" / args.arm / f"{seq}.json"
        cpath = (cache_dir / f"{seq}.npz") if cache_dir else None
        if args.skip_existing and txt_path.exists() and meta_path.exists() and (cpath is None or cpath.exists()):
            continue

        tmp_cache = cpath
        need_temp_cache = tmp_cache is None and is_linked
        if need_temp_cache:
            tmp_cache = out_dir / "_tmp_cache" / args.arm / f"{seq}.npz"

        res = engine.run_sequence(
            img_root=img_root,
            det_root=det_root,
            seq=seq,
            text_prompt="person",
            max_frames=max_fr,
            use_rule_ctrl=use_rule,
            use_amodal_mlp=use_m3,
            save_cache_path=tmp_cache,
            offload_video_to_cpu=True,
        )

        rows = res["rows"]
        extra_diag = {}
        if is_linked:
            t_link0 = time.perf_counter()
            tracklets, _ = build_a2_tracklets_from_cache(
                tmp_cache,
                amodal_mlp=engine.amodal_mlp.cpu() if engine.amodal_mlp else None,
                max_frame=max_fr,
            )
            if engine.amodal_mlp is not None:
                engine.amodal_mlp.to(device)
            splits_cnt = 0
            if use_split:
                tracklets, splits_cnt = split_tracklets_on_severe_collision(tracklets)
            link_mode = "kinematic" if use_kin else "st_idc"
            rows, l_diag = link_tracklets_bounded(
                tracklets=tracklets,
                mode=link_mode,
                threshold=args.st_thresh,
                st_idc_model=st_model,
                device=torch.device("cpu"),
            )
            link_sec = time.perf_counter() - t_link0
            res["elapsed_seconds"] += link_sec
            res["fps"] = float(res["frames"] / max(res["elapsed_seconds"], 1e-6))
            extra_diag = {"splits_committed": splits_cnt, "link_seconds": link_sec, **l_diag}
            if need_temp_cache and tmp_cache.exists():
                tmp_cache.unlink()

        write_mot_txt(rows, txt_path)
        meta = dict(
            at=now(),
            physical_gpu=args.physical_gpu,
            arm=args.arm,
            prob_thresh=float(args.prob_thresh),
            batch_size=int(args.batch_size),
            img_root=str(img_root),
            det_root=str(det_root),
            sequence=seq,
            frames=res["frames"],
            max_frames_limit=max_fr,
            row_count=len(rows),
            elapsed_seconds=res["elapsed_seconds"],
            fps=res["fps"],
            peak_vram_gib=res["peak_vram_gib"],
            telemetry={**res["telemetry"], **extra_diag},
            gt_read=False,
        )
        write(meta_path, meta)


if __name__ == "__main__":
    main()
