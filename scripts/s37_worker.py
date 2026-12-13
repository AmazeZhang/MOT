#!/usr/bin/env python3
"""GPU worker for S37: runs persistent S0 SAM 2.1 Large on DanceTrack or SportsMOT with custom det caches & tau_det."""

import argparse
from pathlib import Path
import time

import torch

from s37_common import now, worker_device, write
from s37_engine import CleanSamModels, S0Config, run_s0_sequence_paths, write_mot_txt
from s37_st_idc import STIDCNet, build_a2_tracklets_from_cache, link_tracklets_bounded, split_tracklets_on_severe_collision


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
    p.add_argument("--tau-det", type=float, default=0.50)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args()

    device = worker_device(args.physical_gpu)
    cfg = S0Config(tau_det=float(args.tau_det), tau_new=0.30, t_lost=25)
    img_root = Path(args.img_root)
    det_root = Path(args.det_root)
    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    seqs = [s.strip() for s in args.seqs.split(",") if s.strip()]
    max_fr = args.max_frames if args.max_frames > 0 else None

    use_rule = args.arm.endswith("_RULE_CTRL")
    use_m3 = any(tag in args.arm for tag in ("_M3_", "_KIN_LINK_CTRL", "_ST_IDC_"))
    use_st = any(tag in args.arm for tag in ("_ST_IDC_LINK", "_ST_IDC_SPLIT_LINK"))
    use_kin = "_KIN_LINK_CTRL" in args.arm
    use_split = "_ST_IDC_SPLIT_LINK" in args.arm
    is_linked = use_st or use_kin

    models = CleanSamModels(device=device, amodal_ckpt=args.amodal_ckpt if use_m3 else "")
    st_model = None
    if use_st:
        ckpt = torch.load(args.st_idc_ckpt, map_location="cpu", weights_only=True)
        st_model = STIDCNet()
        st_model.load_state_dict(ckpt["state_dict"])
        st_model.eval()

    for seq in seqs:
        txt_path = out_dir / "tracks" / args.arm / f"{seq}.txt"
        meta_path = out_dir / "meta" / args.arm / f"{seq}.json"
        if args.skip_existing and txt_path.exists() and meta_path.exists():
            continue

        tmp_cache = (cache_dir / f"{seq}.npz") if cache_dir else None
        need_temp_cache = tmp_cache is None and is_linked
        if need_temp_cache:
            tmp_cache = out_dir / "_tmp_cache" / args.arm / f"{seq}.npz"

        res = run_s0_sequence_paths(
            models=models,
            img_root=img_root,
            det_root=det_root,
            seq=seq,
            cfg=cfg,
            max_frames=max_fr,
            use_rule_ctrl=use_rule,
            use_amodal_mlp=use_m3,
            save_cache_path=tmp_cache,
        )

        rows = res["rows"]
        extra_diag = {}
        if is_linked:
            t_link0 = time.perf_counter()
            tracklets, _ = build_a2_tracklets_from_cache(
                tmp_cache,
                amodal_mlp=models.amodal_mlp.cpu() if models.amodal_mlp else None,
                max_frame=max_fr,
            )
            if models.amodal_mlp is not None:
                models.amodal_mlp.to(device)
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
            img_root=str(img_root),
            det_root=str(det_root),
            sequence=seq,
            frames=res["frames"],
            max_frames_limit=max_fr,
            row_count=len(rows),
            elapsed_seconds=res["elapsed_seconds"],
            fps=res["fps"],
            peak_vram_gib=res["peak_vram_gib"],
            tau_det=float(args.tau_det),
            telemetry={**res["telemetry"], **extra_diag},
            gt_read=False,
        )
        write(meta_path, meta)


if __name__ == "__main__":
    main()
