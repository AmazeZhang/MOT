#!/usr/bin/env python3
"""S34 Stage C Part 1C: Exact FLOPs/MACs profiling and GPU 1 batch=1 MOT17/SportsMOT FPS/VRAM."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from s34_common import (
    BYTETRACK_ABLATION,
    FDTA_DANCE_CKPT,
    FDTA_REPO,
    RUN,
    S26,
    S28,
    S30,
    S31,
    S32,
    now,
    read,
    sha,
    worker_device,
    write,
)


def _count_flops(fn):
    """Run fn inside PyTorch FlopCounterMode and return FLOPs (2 * MACs for conv/matmul)."""
    with FlopCounterMode(display=False) as fc:
        out = fn()
    total_flops = int(fc.get_total_flops())
    by_op = {str(k): int(v) for k, v in fc.get_flop_counts().get("Global", {}).items()}
    return total_flops, by_op, out


def flops_mot():
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, ""):
        raise RuntimeError("flops_mot should run on CPU-only")
    torch.set_num_threads(4)
    import s26_detector as det_code
    import s26_trackers as native
    from s26_assets import visual_model
    from s27_motip import MOTIPv2
    from torchvision.ops import MultiScaleRoIAlign

    results = {}

    # 1) YOLOX-X (800x1440) + RoIAlign + 320->256 projection
    exp = det_code.experiment()
    yolox = exp.get_model().eval()
    x_img = torch.randn(1, 3, 800, 1440)
    with torch.inference_mode():
        yolox_flops, yolox_ops, _ = _count_flops(lambda: yolox(x_img))

    # Measure RoIAlign + proj (N=10 boxes) analytically & via FlopCounterMode
    # MultiScaleRoIAlign sampling_ratio=2, 7x7 output, 320 channels -> 49*320*4 bilinear interp (~4 mul/sample)
    proj = torch.load(S26 / "pafpn_proj.pt", map_location="cpu", weights_only=True)
    n_obj = 10
    pooled_320 = torch.randn(n_obj, 320, 7, 7)
    with torch.inference_mode():
        proj_flops, _, _ = _count_flops(lambda: torch.einsum("nchw,cd->ndhw", pooled_320, proj))
    roi_interp_macs = n_obj * 320 * 7 * 7 * 4 * 4  # 4 sampling pts/bin, 4 bilinear corners
    yolox_total_params = sum(p.numel() for p in yolox.parameters())
    results["YOLOX_X_800x1440"] = dict(
        total_params=yolox_total_params,
        trainable_params=yolox_total_params,
        flops=yolox_flops,
        macs=yolox_flops / 2.0,
        gflops=yolox_flops / 1e9,
        gmacs=yolox_flops / 2e9,
        roi_proj_flops_n10=proj_flops + 2 * roi_interp_macs,
        roi_proj_gflops_n10=(proj_flops + 2 * roi_interp_macs) / 1e9,
        note="PyTorch FlopCounterMode counts 2*MACs for conv/matmul on (1,3,800,1440).",
    )

    # Shared synthetic inputs for association heads (N=10 objects, H=4 history, M=10 active tracks)
    boxes_n10 = torch.tensor(
        [[100.0 + i * 25.0, 200.0, 220.0 + i * 25.0, 500.0] for i in range(n_obj)], dtype=torch.float32
    )
    pred_n10 = boxes_n10 + 2.0
    group_n10 = torch.zeros(n_obj, dtype=torch.long)
    conf_n10 = torch.full((n_obj,), 0.85)
    age_n10 = torch.ones(n_obj)
    valid_h4 = torch.ones(n_obj, 4, dtype=torch.bool)
    ages_h4 = torch.tensor([[1.0, 2.0, 3.0, 4.0]] * n_obj)
    qual_h4 = torch.full((n_obj, 4), 0.85)

    for arm_name in ("B1_PAFPN_RT", "B2_PAFPN_RT"):
        m = native.build_pair_model(arm_name).eval()
        tok = torch.randn(n_obj, 49, 256)
        hist = torch.randn(n_obj, 4, 128)
        with torch.inference_mode():
            enc_f, _, enc_out = _count_flops(lambda: m.encode(tok, boxes_n10, group_n10))
            comb_f, _, mem_out = _count_flops(lambda: m.combine(hist, valid_h4, ages_h4, qual_h4))
            qual_vec = m.quality(enc_out[1])
            pair_f, _, _ = _count_flops(lambda: m.logits(enc_out[0], mem_out, boxes_n10, pred_n10, conf_n10, qual_vec, age_n10))
        tot_f = enc_f + comb_f + pair_f
        p_cnt = sum(p.numel() for p in m.parameters() if p.requires_grad)
        results[arm_name] = dict(
            total_params=p_cnt,
            trainable_params=p_cnt,
            encode_flops=enc_f,
            combine_flops=comb_f,
            pair_flops=pair_f,
            head_total_flops=tot_f,
            head_total_macs=tot_f / 2.0,
            head_mflops=tot_f / 1e6,
            head_mmacs=tot_f / 2e6,
            end_to_end_gflops=(yolox_flops + proj_flops + 2 * roi_interp_macs + tot_f) / 1e9,
            end_to_end_gmacs=(yolox_flops + proj_flops + 2 * roi_interp_macs + tot_f) / 2e9,
        )

    # 3) B2_VIT_T40 (86M ViT-B/16 crop path @ N=10, 224x224 + 423K head)
    vit, _ = visual_model()
    vit.eval()
    crops = torch.randn(n_obj, 3, 224, 224)
    with torch.inference_mode():
        vit_f, _, _ = _count_flops(lambda: vit(crops))
    m_vit = native.build_pair_model("B2_VIT_T40").eval()
    tok_vit = torch.randn(n_obj, 49, 768)
    hist_vit = torch.randn(n_obj, 4, 128)
    with torch.inference_mode():
        ve_f, _, ve_out = _count_flops(lambda: m_vit.encode(tok_vit, boxes_n10, group_n10))
        vc_f, _, vm_out = _count_flops(lambda: m_vit.combine(hist_vit, valid_h4, ages_h4, qual_h4))
        vq = m_vit.quality(ve_out[1])
        vp_f, _, _ = _count_flops(lambda: m_vit.logits(ve_out[0], vm_out, boxes_n10, pred_n10, conf_n10, vq, age_n10))
    vit_params = sum(p.numel() for p in vit.parameters())
    head_vit_params = sum(p.numel() for p in m_vit.parameters() if p.requires_grad)
    results["B2_VIT_T40"] = dict(
        backbone_params=vit_params,
        head_trainable_params=head_vit_params,
        total_extra_params=vit_params + head_vit_params,
        vit_crop_flops_n10=vit_f,
        vit_crop_gflops_n10=vit_f / 1e9,
        head_flops_n10=ve_f + vc_f + vp_f,
        head_mflops_n10=(ve_f + vc_f + vp_f) / 1e6,
        assoc_total_gflops_n10=(vit_f + ve_f + vc_f + vp_f) / 1e9,
        end_to_end_gflops=(yolox_flops + vit_f + ve_f + vc_f + vp_f) / 1e9,
    )

    # 4) YOLOX_MOTIP_BASE_V2 (18.6M frozen-PAFPN MOTIP decoder @ N=10, T=29 window and T=4 comparison)
    motip_v2 = MOTIPv2("YOLOX_MOTIP_BASE_V2").eval()
    roi_motip = torch.randn(n_obj, 256, 7, 7)
    qry_motip = roi_motip.mean((2, 3))
    size_hw = (1440, 800)
    motip_params = sum(p.numel() for p in motip_v2.parameters() if p.requires_grad)
    with torch.inference_mode():
        me_f, _, _ = _count_flops(lambda: motip_v2.encode(roi_motip, qry_motip, boxes_n10, size_hw))
        # T=29 window (full S28 runtime window) & T=4 (matching H=4)
        motip_decode = {}
        for T in (4, 29):
            hist_m = torch.randn(T, n_obj, 256)
            curr_m = torch.randn(1, n_obj, 256)
            ids_m = torch.arange(n_obj).unsqueeze(0).expand(T, n_obj)
            times_m = torch.arange(T).unsqueeze(1).expand(T, n_obj)
            unk_t = torch.full((1, n_obj), T, dtype=torch.long)
            pad_m = torch.zeros(T, n_obj, dtype=torch.bool)
            unk_pad = torch.zeros(1, n_obj, dtype=torch.bool)
            hbox_m = torch.rand(T, n_obj, 4)
            ubox_m = torch.rand(1, n_obj, 4)
            q_m = torch.ones(T, n_obj)
            md_f, _, _ = _count_flops(
                lambda: motip_v2.decode_sequence(hist_m, curr_m, ids_m, times_m, unk_t, pad_m, unk_pad, hbox_m, ubox_m, q_m)
            )
            motip_decode[f"T{T}"] = dict(
                decode_flops=md_f,
                head_total_gflops=(me_f + md_f) / 1e9,
                end_to_end_gflops=(yolox_flops + proj_flops + 2 * roi_interp_macs + me_f + md_f) / 1e9,
            )
    results["YOLOX_MOTIP_BASE_V2"] = dict(
        trainable_params=motip_params,
        encode_flops_n10=me_f,
        decode_variants=motip_decode,
    )

    out = dict(at=now(), assumptions=dict(image_hw=[800, 1440], objects_n=10, history_h=4, neighbors_k=3), models=results)
    write(RUN / "part1c/flops_mot.json", out)
    print("flops_mot COMPLETED", flush=True)


def flops_fdta(physical: int):
    dev = worker_device(physical)
    from s33_fdta import build_fdta_model
    if str(FDTA_REPO) not in sys.path:
        sys.path.insert(0, str(FDTA_REPO))
    from utils.nested_tensor import NestedTensor

    model, config = build_fdta_model("DanceTrack", FDTA_DANCE_CKPT, dev)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # DanceTrack eval input max_longer=1440 -> 800x1440 (matching YOLOX-X comparison)
    h, w = 800, 1440
    samples = NestedTensor(torch.randn(1, 3, h, w, device=dev, requires_grad=True), torch.zeros(1, h, w, dtype=torch.bool, device=dev))
    with torch.enable_grad():
        detr_f, detr_ops, _ = _count_flops(lambda: model(frames=samples, part="detr"))

        # Check whether FlopCounterMode counted custom MSDeformAttn or skipped it
        ms_da_counted = any("Deform" in k or "ms_deform" in k.lower() for k in detr_ops)
        # Analytical MSDeformAttn FLOPs for DeformableDETR (R50, 4 levels, 6 enc + 6 dec layers, d=256, heads=8, K=4):
        # Strides [8, 16, 32, 64] on (800, 1440) -> (100x180 + 50x90 + 25x45 + 13x23) = 18000 + 4500 + 1125 + 299 = 23924 tokens
        # Kernel interpolation+aggregation: S_q * heads * levels * K * (d_head * 5) MACs (bilinear 4 pts + weighted sum)
        s_q = (100 * 180) + (50 * 90) + (25 * 45) + (13 * 23)
        n_q = 300
        heads, levels, k_pts, d_head = 8, 4, 4, 32
        enc_da_macs = 6 * s_q * heads * levels * k_pts * d_head * 5
        dec_da_macs = 6 * n_q * heads * levels * k_pts * d_head * 5
        ms_da_analytical_flops = 2 * (enc_da_macs + dec_da_macs)

        # Association (N=10 objects, T=29 history and T=4 comparison)
        n_obj = 10
        assoc_variants = {}
        for T in (4, 29):
            seq_info = {
                "trajectory_features": torch.randn(1, 1, T, n_obj, 256, device=dev, requires_grad=True),
                "trajectory_boxes": torch.rand(1, 1, T, n_obj, 4, device=dev),
                "trajectory_id_labels": torch.arange(n_obj, device=dev).view(1, 1, 1, n_obj).expand(1, 1, T, n_obj),
                "trajectory_times": torch.arange(T, device=dev, dtype=torch.int64).view(1, 1, T, 1).expand(1, 1, T, n_obj),
                "trajectory_masks": torch.zeros(1, 1, T, n_obj, dtype=torch.bool, device=dev),
                "unknown_features": torch.randn(1, 1, 1, n_obj, 256, device=dev, requires_grad=True),
                "unknown_boxes": torch.rand(1, 1, 1, n_obj, 4, device=dev),
                "unknown_masks": torch.zeros(1, 1, 1, n_obj, dtype=torch.bool, device=dev),
                "unknown_times": torch.full((1, 1, 1, n_obj), T, dtype=torch.int64, device=dev),
            }

            def _assoc():
                s = model(seq_info=seq_info, part="trajectory_embedding")
                s = model(seq_info=s, part="trajectory_modeling")
                return model(seq_info=s, part="id_decoder")

            assoc_f, _, _ = _count_flops(_assoc)
            tot_f = detr_f + (0 if ms_da_counted else ms_da_analytical_flops) + assoc_f
            assoc_variants[f"T{T}"] = dict(
                assoc_flops=assoc_f,
                assoc_gflops=assoc_f / 1e9,
                end_to_end_flops=tot_f,
                end_to_end_gflops=tot_f / 1e9,
                end_to_end_gmacs=tot_f / 2e9,
            )

    out = dict(
        at=now(),
        model="FDTA_DanceTrack",
        total_params=total_params,
        trainable_params=trainable_params,
        input_hw=[h, w],
        detr_flop_counter_mode_flops=detr_f,
        detr_flop_counter_mode_gflops=detr_f / 1e9,
        ms_deform_attn_counted_by_mode=ms_da_counted,
        ms_deform_attn_analytical_flops=ms_da_analytical_flops,
        ms_deform_attn_analytical_gflops=ms_da_analytical_flops / 1e9,
        assoc_variants=assoc_variants,
    )
    write(RUN / "part1c/flops_fdta.json", out)
    print("flops_fdta COMPLETED", flush=True)


@torch.inference_mode()
def _profile_sequence(dev, seq_name, img_dir, img_pattern, total_frames, det_ckpt, det_conf, assoc_ckpt, cal, ref_boxes_bin, ref_offsets, ref_height, ref_width):
    import cv2
    import s26_detector as det_code
    import s26_trackers as native
    from s24_track import PolicyTracker

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    detector = det_code.StageBDetector(dev, Path(det_ckpt), extract_roi=True)
    model = native.build_pair_model("B2_PAFPN_RT")
    model.load_state_dict(torch.load(assoc_ckpt, map_location="cpu", weights_only=True), strict=True)
    model = model.to(dev).eval()
    tracker = PolicyTracker(model, tuple(cal), True)

    ref_n = int(ref_offsets[-1])
    ref_boxes = np.memmap(ref_boxes_bin, np.float32, mode="r", shape=(ref_n, 5)) if ref_n else np.empty((0, 5), np.float32)

    torch.cuda.reset_peak_memory_stats(dev)
    t_det_all, t_feat_all, t_assoc_all, t_e2e_all = [], [], [], []
    rows_total = 0

    for f in range(1, total_frames + 1):
        t_frame_start = time.perf_counter()
        img = cv2.imread(str(Path(img_dir) / img_pattern.format(f)))
        if img is None or img.shape[:2] != (ref_height, ref_width):
            raise RuntimeError(f"Invalid image {seq_name} frame {f}")
        boxes, roi, (td, tr) = detector(img, conf_min=det_conf, profile=True)
        a, b = int(ref_offsets[f - 1]), int(ref_offsets[f])
        expected = np.array(ref_boxes[a:b], copy=True)
        if boxes.shape != expected.shape or not np.allclose(boxes, expected, atol=1e-4, rtol=1e-4):
            raise RuntimeError(f"Live detector mismatch vs frozen cache on {seq_name} frame {f}")

        torch.cuda.synchronize(dev)
        ta_start = time.perf_counter()
        tok_t = roi.flatten(2).transpose(1, 2) if len(boxes) else torch.empty((0, 49, 256), device=dev)
        b_t = torch.as_tensor(boxes[:, :4], device=dev, dtype=torch.float32)
        if len(boxes):
            feat, logits, _ = model.encode(tok_t, b_t, torch.zeros(len(boxes), device=dev, dtype=torch.long))
            enc_out = (b_t, feat, model.quality(logits))
        else:
            enc_out = (b_t, b_t.new_empty((0, 128)), b_t.new_ones(0))
        r, _, _ = tracker.step(f, boxes, enc_out, False)
        rows_total += len(r)
        torch.cuda.synchronize(dev)
        ta = time.perf_counter() - ta_start
        te2e = time.perf_counter() - t_frame_start

        if f > 20:
            t_det_all.append(td)
            t_feat_all.append(tr)
            t_assoc_all.append(ta)
            t_e2e_all.append(te2e)

    n = len(t_det_all)
    det_ms = 1000.0 * sum(t_det_all) / n
    feat_ms = 1000.0 * sum(t_feat_all) / n
    assoc_ms = 1000.0 * sum(t_assoc_all) / n
    compute_ms = det_ms + feat_ms + assoc_ms
    e2e_ms = 1000.0 * sum(t_e2e_all) / n
    peak_bytes = int(torch.cuda.max_memory_allocated(dev))
    return dict(
        sequence=seq_name,
        physical_gpu=1,
        total_frames=total_frames,
        warmup_frames=20,
        measured_frames=n,
        detector_ms=det_ms,
        feature_ms=feat_ms,
        association_ms=assoc_ms,
        compute_ms_per_frame=compute_ms,
        compute_fps=1000.0 / compute_ms,
        e2e_with_decode_ms_per_frame=e2e_ms,
        e2e_with_decode_fps=1000.0 / e2e_ms,
        peak_bytes=peak_bytes,
        peak_vram_gib=peak_bytes / (1024 ** 3),
        emitted_rows=rows_total,
        gt_read=False,
    )


def fps_mot17_sports(physical: int):
    dev = worker_device(physical)
    if physical != 1:
        raise RuntimeError("GPU 1 profiling must run on physical GPU 1")

    # 1) MOT17-11-FRCNN (S32 B2_PAFPN_RT_INDOMAIN s73 + bytetrack_ablation.pth.tar)
    mot17_lock = read(S31 / "mot17_runtime_lock.json")
    mot17_seq = "MOT17-11-FRCNN"
    mot17_meta = mot17_lock["sequences"]["val"][mot17_seq]
    mot17_fdir = S31 / "mot17_features/val" / mot17_seq
    with np.load(mot17_fdir / "index.npz", allow_pickle=False) as idx:
        mot17_offsets = idx["offsets"]
    s32_fit = read(S32 / "mot17_heads/indomain/Y2/seed73/fit/pair_fit/B2_PAFPN_RT/summary.json")
    s32_cal = read(S32 / "mot17_heads/indomain/Y2/seed73/plain/calibration/B2_PAFPN_RT/summary.json")["selected"]

    mot17_res = _profile_sequence(
        dev=dev,
        seq_name=mot17_seq,
        img_dir=Path(mot17_meta["path"]) / "img1",
        img_pattern="{:06d}.jpg",
        total_frames=mot17_meta["frames"],
        det_ckpt=BYTETRACK_ABLATION,
        det_conf=0.10,
        assoc_ckpt=s32_fit["checkpoint"],
        cal=s32_cal,
        ref_boxes_bin=mot17_fdir / "boxes.bin",
        ref_offsets=mot17_offsets,
        ref_height=mot17_meta["height"],
        ref_width=mot17_meta["width"],
    )

    # 2) SportsMOT Basketball val45 representative seq (v_00HRwkvvjtQ_c011, 734 frames, Y2 s73 + S21 detector)
    pre30 = read(S30 / "preflight.json")
    sp_seq = "v_00HRwkvvjtQ_c011"
    sp_meta = pre30["sequences"]["sports_val"][sp_seq]
    sp_fdir = S30 / "sports_features/sports_val" / sp_seq
    with np.load(sp_fdir / "index.npz", allow_pickle=False) as idx:
        sp_offsets = idx["offsets"]
    s30_fit = read(S30 / "students/sports/Y2/seed73/pair_fit/B2_PAFPN_RT/summary.json")
    s30_cal = read(S30 / "students/sports/Y2/seed73/calibration/B2_PAFPN_RT/summary.json")["selected"]

    sports_res = _profile_sequence(
        dev=dev,
        seq_name=sp_seq,
        img_dir=Path(sp_meta["path"]) / "img1",
        img_pattern=f"{{:0{sp_meta['digits']}d}}.jpg",
        total_frames=sp_meta["frames"],
        det_ckpt=pre30["detector_s21"]["path"],
        det_conf=0.10,
        assoc_ckpt=s30_fit["checkpoint"],
        cal=s30_cal,
        ref_boxes_bin=sp_fdir / "boxes.bin",
        ref_offsets=sp_offsets,
        ref_height=sp_meta["height"],
        ref_width=sp_meta["width"],
    )

    out = dict(
        at=now(),
        physical_gpu=1,
        mot17=mot17_res,
        sportsmot=sports_res,
    )
    write(RUN / "part1c/fps_mot17_sports.json", out)
    print(
        f"fps_mot17_sports COMPLETED: MOT17-11={mot17_res['compute_fps']:.2f} FPS (e2e {mot17_res['e2e_with_decode_fps']:.2f}), "
        f"SportsMOT={sports_res['compute_fps']:.2f} FPS (e2e {sports_res['e2e_with_decode_fps']:.2f})",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("flops_mot")
    ff = sub.add_parser("flops_fdta")
    ff.add_argument("--physical", type=int, default=1)
    fp = sub.add_parser("fps_mot17_sports")
    fp.add_argument("--physical", type=int, default=1)
    args = p.parse_args()
    if args.action == "flops_mot":
        flops_mot()
    elif args.action == "flops_fdta":
        flops_fdta(args.physical)
    else:
        fps_mot17_sports(args.physical)
