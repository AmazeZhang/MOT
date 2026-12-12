#!/usr/bin/env python3
"""S34 Stage C Part 1D: Export 6 publication-grade 300-DPI figures to docs/thesis_paper_pack/figures/ (total <= 8 MB)."""

import csv
import json
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch

from s34_common import (
    FIGURES,
    REPORT,
    ROOT,
    RUN,
    S26,
    S27,
    S30,
    S31,
    S32,
    now,
    read,
    sha,
    worker_device,
    write,
)


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    }
)


def _save_fig(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    from PIL import Image

    im = Image.open(path)
    im.save(path, format="PNG", optimize=True, compress_level=9)


def _load_mot_txt(txt_path: Path):
    by_frame = {}
    for line in txt_path.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split(",")
        f = int(parts[0])
        tid = int(parts[1])
        x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
        by_frame.setdefault(f, []).append((tid, x, y, x + w, y + h))
    return by_frame


def _load_gt_txt(gt_path: Path):
    by_frame = {}
    for line in gt_path.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split(",")
        if len(parts) >= 8 and int(parts[7]) != 1:
            continue
        f = int(parts[0])
        tid = int(parts[1])
        x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
        by_frame.setdefault(f, []).append((tid, x, y, x + w, y + h))
    return by_frame


def _id_color(tid: int):
    palette = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#393b79",
        "#e6550d", "#31a354", "#756bb1", "#636363", "#843c39",
    ]
    return palette[tid % len(palette)]


def _draw_tracks_on_crop(ax, rgb, tracks, crop_box, highlight_ids=None, title=""):
    cx1, cy1, cx2, cy2 = crop_box
    h, w = rgb.shape[:2]
    cx1, cy1 = max(0, int(cx1)), max(0, int(cy1))
    cx2, cy2 = min(w, int(cx2)), min(h, int(cy2))
    patch = rgb[cy1:cy2, cx1:cx2]
    ax.imshow(patch)
    for tid, x1, y1, x2, y2 in tracks:
        if x2 < cx1 or x1 > cx2 or y2 < cy1 or y1 > cy2:
            continue
        rx1, ry1 = x1 - cx1, y1 - cy1
        rw, rh = x2 - x1, y2 - y1
        col = _id_color(tid)
        lw = 2.2 if (highlight_ids is None or tid in highlight_ids) else 1.2
        ls = "-" if (highlight_ids is None or tid in highlight_ids) else "--"
        rect = patches.Rectangle((rx1, ry1), rw, rh, linewidth=lw, edgecolor=col, facecolor="none", linestyle=ls)
        ax.add_patch(rect)
        ax.text(
            max(2, rx1 + 2),
            max(12, ry1 + 12),
            f"ID {tid}",
            color="white",
            fontsize=7.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor=col, edgecolor="none", alpha=0.88),
        )
    ax.set_xlim(0, cx2 - cx1)
    ax.set_ylim(cy2 - cy1, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=8.5, pad=3)


def fig1_vis_heatmap_comparison(dev):
    """Fig 1: 3 crowded DanceTrack val25 frames x 4 panels (Original+Neighbors | B1 uniform | B2_Y2 7x7 | S30 SAM2-Distill 7x7)."""
    import s26_trackers as native

    inv = read(S26 / "input_inventory.json")["sequences"]["val"]
    b2_fit = read(S27 / "conditions/seed73/pair_fit/B2_PAFPN_RT/summary.json")
    sam2_fit = read(S30 / "students/dance/SAM2/seed73/pair_fit/B2_PAFPN_RT/summary.json")

    m_b2 = native.build_pair_model("B2_PAFPN_RT").to(dev).eval()
    m_b2.load_state_dict(torch.load(b2_fit["checkpoint"], map_location="cpu", weights_only=True), strict=True)

    m_sam2 = native.build_pair_model("B2_PAFPN_RT").to(dev).eval()
    m_sam2.load_state_dict(torch.load(sam2_fit["checkpoint"], map_location="cpu", weights_only=True), strict=True)

    # Search candidate frames on crowded sequences for crisp occlusion contrast
    native.RUN = S26
    candidates = []
    for seq in ("dancetrack0058", "dancetrack0025", "dancetrack0041", "dancetrack0007"):
        meta = inv[seq]
        reader = native.FeatureReader("val", seq, kind="pafpn")
        step = max(5, meta["frames"] // 40)
        for f in range(10, meta["frames"], step):
            sel = reader.slice_indices(f, f)
            boxes = reader.get_boxes(sel)
            if len(boxes) < 3:
                continue
            hi = boxes[:, 4] >= 0.60
            if hi.sum() < 2:
                continue
            boxes = boxes[hi]
            tok = reader.get_tokens(sel)[hi]
            b_t = torch.as_tensor(boxes[:, :4], device=dev, dtype=torch.float32)
            t_t = torch.from_numpy(tok).to(dev)
            g_t = torch.zeros(len(boxes), device=dev, dtype=torch.long)
            with torch.inference_mode():
                _, log_y2, _ = m_b2.encode(t_t, b_t, g_t)
                _, log_s2, _ = m_sam2.encode(t_t, b_t, g_t)
                vis_y2 = log_y2.sigmoid().cpu().numpy()
                vis_s2 = log_s2.sigmoid().cpu().numpy()
            # Compute pairwise IoU
            from s22_model import numpy_iou

            iou = numpy_iou(boxes[:, :4], boxes[:, :4])
            np.fill_diagonal(iou, 0.0)
            for idx in range(len(boxes)):
                max_iou = float(iou[idx].max())
                w_box = boxes[idx, 2] - boxes[idx, 0]
                h_box = boxes[idx, 3] - boxes[idx, 1]
                if 0.25 <= max_iou <= 0.62 and w_box >= 80 and h_box >= 180:
                    vy = vis_y2[idx]
                    vs = vis_s2[idx]
                    contrast = float(vy.max() - vy.min())
                    mean_gap = float(vy.mean() - vs.mean())
                    if contrast >= 0.25 and mean_gap >= 0.15:
                        nbr = int(iou[idx].argmax())
                        candidates.append((contrast + 0.5 * mean_gap, seq, f, boxes, idx, nbr, vy.reshape(7, 7), vs.reshape(7, 7), max_iou))

    # Pick top 3 from distinct sequences
    candidates.sort(key=lambda x: -x[0])
    chosen, seen_seqs = [], set()
    for item in candidates:
        if item[1] not in seen_seqs:
            chosen.append(item)
            seen_seqs.add(item[1])
        if len(chosen) == 3:
            break
    if len(chosen) < 3:
        chosen = candidates[:3]

    fig, axes = plt.subplots(3, 4, figsize=(9.6, 7.0))
    col_titles = [
        "Input + Neighbor",
        "B1 (Uniform 1.00)",
        "B2 (Y2, +129 params)",
        "S30 SAM2-Distill",
    ]

    last_im = None
    for row_idx, (_, seq, f, boxes, idx, nbr, vis_y2, vis_s2, max_iou) in enumerate(chosen):
        meta = inv[seq]
        bgr = cv2.imread(str(Path(meta["image_dir"]) / f"{f:08d}.jpg"))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]

        tx1, ty1, tx2, ty2 = boxes[idx, :4]
        nx1, ny1, nx2, ny2 = boxes[nbr, :4]

        # Panel 0: Wider context around target + neighbor
        pad_x = max(40.0, 0.35 * (tx2 - tx1))
        pad_y = max(30.0, 0.20 * (ty2 - ty1))
        cx1 = max(0, int(min(tx1, nx1) - pad_x))
        cy1 = max(0, int(min(ty1, ny1) - pad_y))
        cx2 = min(W, int(max(tx2, nx2) + pad_x))
        cy2 = min(H, int(max(ty2, ny2) + pad_y))

        ax0 = axes[row_idx, 0]
        ax0.imshow(rgb[cy1:cy2, cx1:cx2])
        ax0.add_patch(patches.Rectangle((tx1 - cx1, ty1 - cy1), tx2 - tx1, ty2 - ty1, lw=2.0, ec="#00e676", fc="none"))
        ax0.add_patch(patches.Rectangle((nx1 - cx1, ny1 - cy1), nx2 - nx1, ny2 - ny1, lw=1.8, ec="#ff5252", fc="none", ls="--"))
        ax0.set_xticks([])
        ax0.set_yticks([])
        ax0.set_ylabel(f"{seq}\nf={f} (IoU={max_iou:.2f})", fontsize=8.5, fontweight="bold")

        # Target tight crop for heatmaps
        bx1, by1, bx2, by2 = max(0, int(tx1)), max(0, int(ty1)), min(W, int(tx2)), min(H, int(ty2))
        patch_rgb = rgb[by1:by2, bx1:bx2]

        panels = [
            (np.ones((7, 7), dtype=np.float32), "q = 1.000 (no mask)"),
            (vis_y2, f"q = {vis_y2.mean():.3f} (range {vis_y2.min():.2f}–{vis_y2.max():.2f})"),
            (vis_s2, f"q = {vis_s2.mean():.3f} (range {vis_s2.min():.2f}–{vis_s2.max():.2f})"),
        ]
        for col_idx, (grid_7x7, sublabel) in enumerate(panels, start=1):
            ax = axes[row_idx, col_idx]
            ax.imshow(patch_rgb)
            hm = cv2.resize(grid_7x7.astype(np.float32), (bx2 - bx1, by2 - by1), interpolation=cv2.INTER_NEAREST)
            last_im = ax.imshow(hm, cmap="viridis", vmin=0.0, vmax=1.0, alpha=0.58)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(sublabel, fontsize=8, labelpad=3)

    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=9.5, fontweight="bold", pad=6)

    cbar_ax = fig.add_axes([0.92, 0.14, 0.015, 0.72])
    cbar = fig.colorbar(last_im, cax=cbar_ax)
    cbar.set_label("Predicted Spatial Visibility m_g", fontsize=9)
    fig.suptitle("7x7 Spatial Visibility Mask Comparison on Crowded DanceTrack val25 Occlusions", fontsize=11, fontweight="bold", y=0.98)
    _save_fig(fig, FIGURES / "fig_vis_heatmap_comparison.png")
    return [dict(sequence=c[1], frame=int(c[2]), max_iou=float(c[8]), q_y2=float(c[6].mean()), q_sam2=float(c[7].mean())) for c in chosen]


def _pick_crossover_window(ev_list_b1, ev_list_b2, total_frames):
    b2_set = {(e["frame"], e["gt_internal_id"]) for e in ev_list_b2}
    cands = [e for e in ev_list_b1 if (e["frame"], e["gt_internal_id"]) not in b2_set and e["heavy_gt_overlap_iou030"] and e["frame"] >= 25 and e["frame"] + 8 <= total_frames]
    cands.sort(key=lambda e: (-e["max_neighbor_gt_iou"], e["gap_unmatched_frames"]))
    return cands[0]


def fig2_qualitative_dancetrack_crossover():
    """Fig 2: DanceTrack val25 4-frame crossover comparison (B0 vs B1 vs B2) on verified IDSW-reduced sequence."""
    inv = read(S26 / "input_inventory.json")["sequences"]["val"]
    ev = read(S27 / "official/stage_b/new_clear_events.json")

    seq = "dancetrack0058"
    meta = inv[seq]
    # Pick a clean heavy-overlap switch event where B1 switches and B2 does not
    best_ev = _pick_crossover_window(ev["B1_PAFPN_RT_s73"][seq]["idsw_events"], ev["B2_PAFPN_RT_s73"][seq]["idsw_events"], meta["frames"])
    f_sw = int(best_ev["frame"])
    frames = [max(1, f_sw - 8), max(1, f_sw - 3), f_sw, min(meta["frames"], f_sw + 5)]

    b0_tr = _load_mot_txt(S26 / "val_trackers/B0_OCSORT_USEBYTE" / f"{seq}.txt")
    b1_tr = _load_mot_txt(S27 / "conditions/seed73/val_trackers/B1_PAFPN_RT" / f"{seq}.txt")
    b2_tr = _load_mot_txt(S27 / "conditions/seed73/val_trackers/B2_PAFPN_RT" / f"{seq}.txt")

    # Determine bounding crop around switch target + neighbor across the 4 frames
    gx, gy, gw, gh = best_ev["gt_box_xywh"]
    pad_x, pad_y = max(140.0, gw * 1.4), max(80.0, gh * 0.45)
    crop = (gx - pad_x, gy - pad_y, gx + gw + pad_x, gy + gh + pad_y)

    fig, axes = plt.subplots(3, 4, figsize=(9.6, 6.4))
    rows = [
        ("B0_OCSORT", b0_tr),
        ("B1_PAFPN_RT", b1_tr),
        ("B2_PAFPN_RT (Ours)", b2_tr),
    ]
    stage_labels = [
        f"Pre-occlusion (f={frames[0]})",
        f"Peak overlap (f={frames[1]})",
        f"B1 switch event (f={frames[2]})",
        f"Post-crossover (f={frames[3]})",
    ]
    for c_idx, (f, slabel) in enumerate(zip(frames, stage_labels)):
        bgr = cv2.imread(str(Path(meta["image_dir"]) / f"{f:08d}.jpg"))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for r_idx, (r_name, tr_map) in enumerate(rows):
            ax = axes[r_idx, c_idx]
            _draw_tracks_on_crop(ax, rgb, tr_map.get(f, []), crop)
            if r_idx == 0:
                ax.set_title(slabel, fontsize=9, fontweight="bold", pad=4)
            if c_idx == 0:
                ax.set_ylabel(r_name, fontsize=9, fontweight="bold")

    fig.suptitle(
        f"Qualitative Crossover Identity Preservation on {seq} (GT ID {best_ev['gt_internal_id']}, Neighbor IoU={best_ev['max_neighbor_gt_iou']:.2f})",
        fontsize=10.5,
        fontweight="bold",
        y=0.98,
    )
    _save_fig(fig, FIGURES / "fig_qualitative_dancetrack_crossover.png")
    return dict(sequence=seq, switch_frame=f_sw, frames=frames, neighbor_iou=float(best_ev["max_neighbor_gt_iou"]))


def fig3_qualitative_mot17_11_crossover():
    """Fig 3: Moving-camera MOT17-11-FRCNN 4-frame comparison (B0 vs B1 vs B2)."""
    mot17_lock = read(S31 / "mot17_runtime_lock.json")
    seq = "MOT17-11-FRCNN"
    meta = mot17_lock["sequences"]["val"][seq]
    ev32 = read(S32 / "official/mot17/clear_events.json")
    gt_map = _load_gt_txt(Path(meta["path"]) / "gt/gt.txt")

    # Frame 97 is a verified B1 heavy-overlap switch (gt=4/15, ov=0.420) avoided by B2; frame 100 has B0 newborn switch on gt=15
    f_sw = 97
    frames = [92, 95, 97, 102]
    # Center crop around gt 4/15 at frame 97
    gt_boxes = [b for b in gt_map.get(f_sw, []) if b[0] in (4, 15)]
    if gt_boxes:
        x1 = min(b[1] for b in gt_boxes) - 160
        y1 = min(b[2] for b in gt_boxes) - 70
        x2 = max(b[3] for b in gt_boxes) + 160
        y2 = max(b[4] for b in gt_boxes) + 70
    else:
        x1, y1, x2, y2 = 200, 100, 1200, 900
    crop = (x1, y1, x2, y2)

    b0_tr = _load_mot_txt(S32 / "mot17_controls/B0_OCSORT_USEBYTE" / f"{seq}.txt")
    b1_tr = _load_mot_txt(S32 / "mot17_heads/indomain/B1/seed73/plain/val_trackers/B1_PAFPN_RT" / f"{seq}.txt")
    b2_tr = _load_mot_txt(S32 / "mot17_heads/indomain/Y2/seed73/plain/val_trackers/B2_PAFPN_RT" / f"{seq}.txt")

    fig, axes = plt.subplots(3, 4, figsize=(9.6, 6.4))
    rows = [
        ("B0_OCSORT", b0_tr),
        ("B1_INDOMAIN", b1_tr),
        ("B2_INDOMAIN (Ours)", b2_tr),
    ]
    stage_labels = [f"f={frames[0]}", f"f={frames[1]} (occlusion)", f"f={frames[2]} (B1 swap)", f"f={frames[3]} (recovery)"]
    for c_idx, (f, slabel) in enumerate(zip(frames, stage_labels)):
        bgr = cv2.imread(str(Path(meta["path"]) / "img1" / f"{f:06d}.jpg"))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for r_idx, (r_name, tr_map) in enumerate(rows):
            ax = axes[r_idx, c_idx]
            _draw_tracks_on_crop(ax, rgb, tr_map.get(f, []), crop)
            if r_idx == 0:
                ax.set_title(slabel, fontsize=9, fontweight="bold", pad=4)
            if c_idx == 0:
                ax.set_ylabel(r_name, fontsize=9, fontweight="bold")

    fig.suptitle("Moving-Camera MOT17-11-FRCNN Occlusion Crossover (B0 vs B1 vs B2_INDOMAIN)", fontsize=10.5, fontweight="bold", y=0.98)
    _save_fig(fig, FIGURES / "fig_qualitative_mot17_11_crossover.png")
    return dict(sequence=seq, frames=frames, anchor_switch_frame=f_sw)


def fig4_failure_case_honest():
    """Fig 4: Honest failure-boundary examples from dancetrack0014 and SportsMOT Volleyball."""
    dance_val = read(S26 / "input_inventory.json")["sequences"]["val"]
    d14_meta = dance_val["dancetrack0014"]
    d14_b1 = _load_mot_txt(S27 / "conditions/seed73/val_trackers/B1_PAFPN_RT/dancetrack0014.txt")
    d14_b2 = _load_mot_txt(S27 / "conditions/seed73/val_trackers/B2_PAFPN_RT/dancetrack0014.txt")
    ev27 = read(S27 / "official/stage_b/new_clear_events.json")
    b2_sw = ev27["B2_PAFPN_RT_s73"]["dancetrack0014"]["idsw_events"]
    b2_sw.sort(key=lambda e: -e["max_neighbor_gt_iou"])
    f_d14 = int(b2_sw[0]["frame"]) if b2_sw else 150

    # SportsMOT Volleyball worst sequence (v_cC2mHWqMcjk_c009, -6.725 HOTA)
    pre30 = read(S30 / "preflight.json")
    v_seq = "v_cC2mHWqMcjk_c009"
    v_meta = pre30["sequences"]["sports_val"][v_seq]
    v_b1 = _load_mot_txt(S30 / "students/sports/B1/seed73/val_trackers/B1_PAFPN_RT" / f"{v_seq}.txt")
    v_y2 = _load_mot_txt(S30 / "students/sports/Y2/seed73/val_trackers/B2_PAFPN_RT" / f"{v_seq}.txt")
    f_vb = v_meta["frames"] // 2

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.2))

    # Row 0: dancetrack0014 (B1 vs B2)
    bgr_d = cv2.imread(str(Path(d14_meta["image_dir"]) / f"{f_d14:08d}.jpg"))
    rgb_d = cv2.cvtColor(bgr_d, cv2.COLOR_BGR2RGB)
    h_d, w_d = rgb_d.shape[:2]
    _draw_tracks_on_crop(axes[0, 0], rgb_d, d14_b1.get(f_d14, []), (0, 0, w_d, h_d), title=f"dancetrack0014 f={f_d14} — B1_PAFPN_RT (53.10 HOTA)")
    _draw_tracks_on_crop(axes[0, 1], rgb_d, d14_b2.get(f_d14, []), (0, 0, w_d, h_d), title=f"dancetrack0014 f={f_d14} — B2_PAFPN_RT (50.23 HOTA, -2.87)")

    # Row 1: SportsMOT Volleyball (B1 vs B2_Y2)
    bgr_v = cv2.imread(str(Path(v_meta["path"]) / "img1" / f"{f_vb:0{v_meta['digits']}d}.jpg"))
    rgb_v = cv2.cvtColor(bgr_v, cv2.COLOR_BGR2RGB)
    h_v, w_v = rgb_v.shape[:2]
    _draw_tracks_on_crop(axes[1, 0], rgb_v, v_b1.get(f_vb, []), (0, 0, w_v, h_v), title=f"SportsMOT Volleyball {v_seq} f={f_vb} — B1 (77.32 HOTA)")
    _draw_tracks_on_crop(axes[1, 1], rgb_v, v_y2.get(f_vb, []), (0, 0, w_v, h_v), title=f"SportsMOT Volleyball {v_seq} f={f_vb} — B2_Y2 (70.60 HOTA, -6.72)")

    fig.suptitle("Honest Failure Boundaries: Extreme Multi-Person Overlap & Distant Small Volleyball Targets", fontsize=10.5, fontweight="bold", y=0.98)
    _save_fig(fig, FIGURES / "fig_failure_case_honest.png")
    return dict(dancetrack0014_frame=f_d14, volleyball_seq=v_seq, volleyball_frame=f_vb)


def fig5_pareto_efficiency_val25():
    """Fig 5: DanceTrack val25 Accuracy-Speed-Memory Pareto plot across 7 paradigms (incl. CVPR 2026 FDTA)."""
    b = read(RUN / "official/stage_b/bundle.json")
    s13_b1 = b["scores"]["B1_PAFPN_RT_s13_STRICT"]["COMBINED_SEQ"]["HOTA"]
    s13_b2 = b["scores"]["B2_PAFPN_RT_s13_STRICT"]["COMBINED_SEQ"]["HOTA"]
    b1_3seed = float(np.mean([s13_b1, b["s27_anchors"]["B1_PAFPN_RT_s37"]["COMBINED_SEQ"]["HOTA"], b["s27_anchors"]["B1_PAFPN_RT_s73"]["COMBINED_SEQ"]["HOTA"]]))
    b2_3seed = float(np.mean([s13_b2, b["s27_anchors"]["B2_PAFPN_RT_s37"]["COMBINED_SEQ"]["HOTA"], b["s27_anchors"]["B2_PAFPN_RT_s73"]["COMBINED_SEQ"]["HOTA"]]))
    b2_s73 = b["s27_anchors"]["B2_PAFPN_RT_s73"]["COMBINED_SEQ"]["HOTA"]

    # Verified GPU 1 batch=1 FPS & peak VRAM from S26/S27/S28/S30v2/S33
    points = [
        ("TEACHER_YOLOX_SAM2_REF\n(SAM2.1-S, S30v2)", 1.642, 30.346, 5.114, "#7f7f7f", (1.2, 1.5)),
        ("FDTA_ORIG\n(CVPR 2026, S33)", 10.433, 64.638, 0.717, "#9467bd", (-4.8, -4.5)),
        ("FDTA_HUNGARIAN\n(CVPR 2026, S33)", 10.510, 64.919, 0.717, "#8c564b", (-4.8, 1.8)),
        ("B2_VIT_T40 (86M ViT)\n(S26 s13)", 16.62, 59.371, 1.064, "#ff7f0e", (-6.2, 2.2)),
        ("YOLOX_MOTIP_BASE_V2\n(18.6M, S28 s13)", 16.95, 58.969, 0.824, "#17becf", (-6.4, -4.5)),
        ("B2_PAFPN_RT (3-seed)\n(356K, S27+S34)", 19.40, b2_3seed, 0.755, "#d62728", (-4.0, -7.8)),
        ("B2_PAFPN_RT (s73)\n(356K, S27)", 19.124, b2_s73, 0.755, "#e31a1c", (-3.5, 4.4)),
        ("B1_PAFPN_RT (3-seed)\n(356K no mask)", 19.64, b1_3seed, 0.755, "#1f77b4", (-4.6, -12.0)),
        ("B0_OCSORT_USEBYTE\n(Motion only, S26)", 22.11, 54.547, 0.716, "#2ca02c", (-6.0, -5.0)),
    ]

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    for label, fps, hota, vram, color, (dx, dy) in points:
        size = 90 + 180 * vram
        marker = "*" if "B2_PAFPN_RT" in label else "o"
        if marker == "*":
            size *= 1.4
        ax.scatter(fps, hota, s=size, c=color, marker=marker, edgecolors="black", linewidths=0.8, alpha=0.88, zorder=4)
        ax.annotate(label, (fps, hota), xytext=(fps + dx, hota + dy), fontsize=8, fontweight="bold" if "B2_PAFPN_RT" in label else "normal",
                    arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6) if abs(dx) > 1.5 or abs(dy) > 2 else None)

    # Draw Pareto frontier across non-dominated methods: B0 (22.11, 54.55) -> B2_s73 (19.12, 60.25) -> FDTA_HUNG (10.51, 64.92)
    frontier_x = [10.510, 19.124, 22.11]
    frontier_y = [64.919, b2_s73, 54.547]
    ax.plot(frontier_x, frontier_y, "--", color="#444444", lw=1.2, label="Empirical Pareto Frontier (DanceTrack val25)")

    ax.set_xlabel("Single-GPU Inference Speed (RTX 4090 D GPU 1, batch=1, FPS ↑)", fontweight="bold")
    ax.set_ylabel("DanceTrack val25 Official HOTA (% ↑)", fontweight="bold")
    ax.set_title("Cross-Paradigm Accuracy–Speed–VRAM Pareto Frontier on DanceTrack val25 (25,508 frames)", fontweight="bold")
    ax.set_xlim(0.5, 24.5)
    ax.set_ylim(27, 68.5)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True)
    _save_fig(fig, FIGURES / "fig_pareto_efficiency_val25.png")
    return dict(b1_3seed_unified=b1_3seed, b2_3seed_unified=b2_3seed, b2_s73=b2_s73)


def fig6_three_benchmark_gradient():
    """Fig 6: Three-benchmark monotonic delta-HOTA/AssA gradient + MOT17 static vs moving camera breakdown."""
    b = read(RUN / "official/stage_b/bundle.json")
    # Unified DanceTrack 3-seed deltas
    d_b1 = [b["scores"]["B1_PAFPN_RT_s13_STRICT"]["COMBINED_SEQ"], b["s27_anchors"]["B1_PAFPN_RT_s37"]["COMBINED_SEQ"], b["s27_anchors"]["B1_PAFPN_RT_s73"]["COMBINED_SEQ"]]
    d_b2 = [b["scores"]["B2_PAFPN_RT_s13_STRICT"]["COMBINED_SEQ"], b["s27_anchors"]["B2_PAFPN_RT_s37"]["COMBINED_SEQ"], b["s27_anchors"]["B2_PAFPN_RT_s73"]["COMBINED_SEQ"]]
    dance_dhota = [y["HOTA"] - x["HOTA"] for x, y in zip(d_b1, d_b2)]
    dance_dassa = [y["AssA"] - x["AssA"] for x, y in zip(d_b1, d_b2)]

    # SportsMOT 3-seed deltas (from S30v2 aggregate_metrics.csv)
    s30_agg = list(csv.DictReader((ROOT / "reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/aggregate_metrics.csv").open()))
    sp_b1 = {int(r["seed"]): r for r in s30_agg if r["scope_id"] == "sports_val" and r["condition"] == "B1_PAFPN_RT"}
    sp_y2 = {int(r["seed"]): r for r in s30_agg if r["scope_id"] == "sports_val" and r["condition"] == "B2_PAFPN_RT_Y2"}
    sports_dhota = [float(sp_y2[s]["HOTA"]) - float(sp_b1[s]["HOTA"]) for s in (13, 37, 73)]
    sports_dassa = [float(sp_y2[s]["AssA"]) - float(sp_b1[s]["AssA"]) for s in (13, 37, 73)]

    # MOT17 3-seed deltas (from S32 aggregate_metrics.csv)
    s32_agg = list(csv.DictReader((ROOT / "reports/feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/aggregate_metrics.csv").open()))
    m_b1 = {int(r["seed"]): r for r in s32_agg if r["condition"] == "B1_PAFPN_RT_INDOMAIN"}
    m_y2 = {int(r["seed"]): r for r in s32_agg if r["condition"] == "B2_PAFPN_RT_INDOMAIN"}
    mot17_dhota = [float(m_y2[s]["HOTA"]) - float(m_b1[s]["HOTA"]) for s in (13, 37, 73)]
    mot17_dassa = [float(m_y2[s]["AssA"]) - float(m_b1[s]["AssA"]) for s in (13, 37, 73)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Left panel: 3-benchmark gradient
    labels = ["DanceTrack val25\n(Dense Nonlinear)", "SportsMOT val45\n(Fast Uniform)", "MOT17 val-half\n(Pedestrian Linear)"]
    x = np.arange(3)
    w = 0.34
    dh_means = [np.mean(dance_dhota), np.mean(sports_dhota), np.mean(mot17_dhota)]
    dh_stds = [np.std(dance_dhota, ddof=1), np.std(sports_dhota, ddof=1), np.std(mot17_dhota, ddof=1)]
    da_means = [np.mean(dance_dassa), np.mean(sports_dassa), np.mean(mot17_dassa)]
    da_stds = [np.std(dance_dassa, ddof=1), np.std(sports_dassa, ddof=1), np.std(mot17_dassa, ddof=1)]

    bars1 = ax1.bar(x - w / 2, dh_means, w, yerr=dh_stds, capsize=4, label="ΔHOTA (B2 − B1)", color="#d62728", alpha=0.88)
    bars2 = ax1.bar(x + w / 2, da_means, w, yerr=da_stds, capsize=4, label="ΔAssA (B2 − B1)", color="#1f77b4", alpha=0.88)
    for bar, val in list(zip(bars1, dh_means)) + list(zip(bars2, da_means)):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.15, f"+{val:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Paired Gain over B1_PAFPN_RT (pp, 3-seed mean ± sd)", fontweight="bold")
    ax1.set_title("(a) Cross-Benchmark Monotonic Physical Gradient", fontweight="bold")
    ax1.set_ylim(0, max(da_means) + 1.4)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right")

    # Right panel: MOT17 static vs moving camera per-sequence breakdown
    s32_seq = list(csv.DictReader((ROOT / "reports/feasibility/s32_mot17_closure_and_sam2mot_fast_slow_sota_20261211/per_sequence_metrics.csv").open()))
    seqs_ordered = [
        ("MOT17-02-FRCNN", "02 (Static)"),
        ("MOT17-04-FRCNN", "04 (Static)"),
        ("MOT17-09-FRCNN", "09 (Static)"),
        ("MOT17-05-FRCNN", "05 (Moving)"),
        ("MOT17-10-FRCNN", "10 (Moving)"),
        ("MOT17-11-FRCNN", "11 (Moving)"),
        ("MOT17-13-FRCNN", "13 (Moving)"),
    ]
    seq_means, seq_stds, seq_colors = [], [], []
    for seq_id, _ in seqs_ordered:
        diffs = []
        for s in ("13", "37", "73"):
            v1 = next(float(r["HOTA"]) for r in s32_seq if r["sequence"] == seq_id and r["condition"] == "B1_PAFPN_RT_INDOMAIN" and r["seed"] == s)
            v2 = next(float(r["HOTA"]) for r in s32_seq if r["sequence"] == seq_id and r["condition"] == "B2_PAFPN_RT_INDOMAIN" and r["seed"] == s)
            diffs.append(v2 - v1)
        seq_means.append(np.mean(diffs))
        seq_stds.append(np.std(diffs, ddof=1))
        seq_colors.append("#7f7f7f" if "Static" in dict(seqs_ordered)[seq_id] else "#d62728")

    x2 = np.arange(len(seqs_ordered))
    bars_s = ax2.bar(x2, seq_means, width=0.58, yerr=seq_stds, capsize=3, color=seq_colors, alpha=0.88)
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.axvline(2.5, color="#444444", linestyle="--", lw=1.0)
    for bar, val in zip(bars_s, seq_means):
        va = "bottom" if val >= 0 else "top"
        offset = 0.06 if val >= 0 else -0.06
        ax2.text(bar.get_x() + bar.get_width() / 2, val + offset, f"{val:+.2f}", ha="center", va=va, fontsize=8, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in seqs_ordered], fontsize=8, rotation=15)
    ax2.set_ylabel("Per-Sequence ΔHOTA (B2 − B1, pp)", fontweight="bold")
    ax2.set_title("(b) MOT17-val-half Breakdown: Static vs Moving Camera", fontweight="bold")
    ax2.set_ylim(-0.95, 2.55)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.text(1.0, 2.25, "Static Camera", ha="center", fontsize=8.5, color="#555555", fontweight="bold")
    ax2.text(4.5, 2.25, "Moving Camera (High Crossover)", ha="center", fontsize=8.5, color="#b2182b", fontweight="bold")

    fig.tight_layout()
    _save_fig(fig, FIGURES / "fig_three_benchmark_gradient.png")
    return dict(dance_dhota_mean=float(np.mean(dance_dhota)), dance_dassa_mean=float(np.mean(dance_dassa)))


def main():
    dev = worker_device(1)
    FIGURES.mkdir(parents=True, exist_ok=True)
    meta = {}
    meta["fig_vis_heatmap_comparison.png"] = fig1_vis_heatmap_comparison(dev)
    meta["fig_qualitative_dancetrack_crossover.png"] = fig2_qualitative_dancetrack_crossover()
    meta["fig_qualitative_mot17_11_crossover.png"] = fig3_qualitative_mot17_11_crossover()
    meta["fig_failure_case_honest.png"] = fig4_failure_case_honest()
    meta["fig_pareto_efficiency_val25.png"] = fig5_pareto_efficiency_val25()
    meta["fig_three_benchmark_gradient.png"] = fig6_three_benchmark_gradient()

    files_info = {}
    total_bytes = 0
    for name in (
        "fig_vis_heatmap_comparison.png",
        "fig_qualitative_dancetrack_crossover.png",
        "fig_qualitative_mot17_11_crossover.png",
        "fig_failure_case_honest.png",
        "fig_pareto_efficiency_val25.png",
        "fig_three_benchmark_gradient.png",
    ):
        p = FIGURES / name
        sz = p.stat().st_size
        total_bytes += sz
        files_info[name] = dict(path=str(p.relative_to(ROOT)), bytes=sz, mb=sz / (1024 * 1024), sha256=sha(p), details=meta[name])

    total_mb = total_bytes / (1024 * 1024)
    if total_mb > 8.0:
        raise RuntimeError(f"Figures total size {total_mb:.2f} MB exceeds 8.0 MB cap!")

    manifest = dict(at=now(), total_bytes=total_bytes, total_mb=total_mb, max_mb=8.0, dpi=300, figures=files_info)
    write(REPORT / "figures_manifest.json", manifest)
    write(RUN / "figures_manifest.json", manifest)
    print(f"All 6 figures exported cleanly: {total_mb:.2f} MB <= 8.0 MB", flush=True)


if __name__ == "__main__":
    main()
