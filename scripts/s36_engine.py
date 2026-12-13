#!/usr/bin/env python3
"""S36 clean persistent SAM 2.1 Large engine (ZERO heuristic DINOv2, caches lightweight telemetry + 256-dim obj_ptr)."""

from dataclasses import dataclass, field
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F

from s36_amodal import (
    AmodalRefinerMLP,
    apply_amodal_delta,
    build_amodal_feature,
    build_features_from_cache_npz,
    decode_delta_batch_np,
)
from s36_common import (
    DANCE_ROOT,
    SAM2_CFG,
    SAM2_LARGE_CKPT,
    S26,
    S27,
)


MASK_RES = 256
IMG_RES = 1024
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class S0Config:
    tau_det: float = 0.50
    tau_det_low: float = 0.20
    tau_new: float = 0.30
    tau_match: float = 0.22
    tau_emit_s0: float = -1.0
    tau_mem_s0: float = 0.0
    min_box_area: float = 400.0
    t_lost: int = 25


def seq_paths(split: str, seq: str) -> tuple[Path, Path]:
    if split == "train":
        return DANCE_ROOT / "train" / seq / "img1", S26 / "detector_features/train" / seq
    if split == "val":
        return DANCE_ROOT / "val" / seq / "img1", S26 / "detector_features/val" / seq
    if split == "test":
        return DANCE_ROOT / "test" / seq / "img1", S27 / "test_features" / seq
    raise ValueError(f"Unknown split: {split}")


class SeqDetections:
    """Lazy reader for frozen S26/S27 YOLOX-X detection caches (gt_read=False)."""

    def __init__(self, feat_dir: Path):
        meta = json.loads((feat_dir / "summary.json").read_text())
        if meta.get("gt_read") is not False:
            raise RuntimeError(f"Cache {feat_dir} has gt_read != False!")
        self.frames = int(meta["frames"])
        self.offsets = np.load(feat_dir / "index.npz")["offsets"]
        n_boxes = int(meta["boxes"])
        self.boxes = (
            np.memmap(feat_dir / "boxes.bin", dtype=np.float32, mode="r", shape=(n_boxes, 5))
            if n_boxes > 0
            else np.zeros((0, 5), dtype=np.float32)
        )

    def get(self, frame_1based: int, img_wh: tuple[int, int]) -> np.ndarray:
        s = int(self.offsets[frame_1based - 1])
        e = int(self.offsets[frame_1based])
        if e <= s:
            return np.zeros((0, 5), dtype=np.float32)
        arr = np.array(self.boxes[s:e], dtype=np.float32, copy=True)
        W, H = float(img_wh[0]), float(img_wh[1])
        arr[:, 0] = np.clip(arr[:, 0], 0.0, W)
        arr[:, 1] = np.clip(arr[:, 1], 0.0, H)
        arr[:, 2] = np.clip(arr[:, 2], 0.0, W)
        arr[:, 3] = np.clip(arr[:, 3], 0.0, H)
        valid = (arr[:, 2] - arr[:, 0] > 2.0) & (arr[:, 3] - arr[:, 1] > 2.0)
        arr = arr[valid]
        if len(arr) > 1:
            order = np.lexsort((arr[:, 3], arr[:, 2], arr[:, 1], arr[:, 0], -arr[:, 4]))
            arr = arr[order]
        return arr


class MotionState:
    """Velocity predictor updated strictly on clean/confirmed frames."""

    def __init__(self, box: np.ndarray, t: int):
        x1, y1, x2, y2 = map(float, box)
        self.cx = 0.5 * (x1 + x2)
        self.cy = 0.5 * (y1 + y2)
        self.w = max(x2 - x1, 2.0)
        self.h = max(y2 - y1, 2.0)
        self.vx = 0.0
        self.vy = 0.0
        self.last_t = int(t)

    def predict_at(self, t: int, img_wh: tuple[int, int]) -> np.ndarray:
        dt = max(0, int(t) - self.last_t)
        decay = 0.92 ** max(dt - 1, 0)
        cx = self.cx + self.vx * dt * decay
        cy = self.cy + self.vy * dt * decay
        W, H = float(img_wh[0]), float(img_wh[1])
        x1 = float(np.clip(cx - 0.5 * self.w, 0.0, W - 2.0))
        y1 = float(np.clip(cy - 0.5 * self.h, 0.0, H - 2.0))
        x2 = float(np.clip(cx + 0.5 * self.w, x1 + 2.0, W))
        y2 = float(np.clip(cy + 0.5 * self.h, y1 + 2.0, H))
        return np.array([x1, y1, x2, y2], dtype=np.float32)

    def update(self, box: np.ndarray, t: int) -> None:
        dt = max(1, int(t) - self.last_t)
        x1, y1, x2, y2 = map(float, box)
        ncx, ncy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        nw, nh = max(x2 - x1, 2.0), max(y2 - y1, 2.0)
        self.vx = 0.65 * self.vx + 0.35 * ((ncx - self.cx) / dt)
        self.vy = 0.65 * self.vy + 0.35 * ((ncy - self.cy) / dt)
        self.w = 0.70 * self.w + 0.30 * nw
        self.h = 0.70 * self.h + 0.30 * nh
        self.cx, self.cy = ncx, ncy
        self.last_t = int(t)


@dataclass
class TrackObj:
    tid: int
    birth_t: int
    motion: MotionState
    roll_w: float
    roll_h: float
    roll_area: float
    state: str = "RELIABLE"
    lost_frames: int = 0
    unmatched_det_frames: int = 0
    cond_anchor: tuple[int, dict] | None = None
    fifo_slots: dict[int, dict] = field(default_factory=dict)
    last_modal_box: np.ndarray | None = None
    last_score: float = 0.5
    matched_det_box: np.ndarray | None = None
    matched_det_conf: float = 0.0
    cur_ell: float = 0.0
    cur_nu: float = 1.0
    cur_miou: float = 0.0
    cur_obj_ptr: np.ndarray | None = None


def _box_iou_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(1.0, (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None]
    area_b = np.maximum(1.0, (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None, :]
    return inter / (area_a + area_b - inter + 1e-6)


def _single_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(1.0, float((a[2] - a[0]) * (a[3] - a[1])))
    ab = max(1.0, float((b[2] - b[0]) * (b[3] - b[1])))
    return inter / (aa + ab - inter + 1e-6)


def _mask_to_box_orig(mask_bool: torch.Tensor, img_wh: tuple[int, int], min_pixels: int = 16) -> np.ndarray | None:
    ys, xs = torch.where(mask_bool)
    if len(ys) < min_pixels:
        return None
    W, H = float(img_wh[0]), float(img_wh[1])
    x1 = float(xs.min().item()) * (W / MASK_RES)
    x2 = float(xs.max().item() + 1) * (W / MASK_RES)
    y1 = float(ys.min().item()) * (H / MASK_RES)
    y2 = float(ys.max().item() + 1) * (H / MASK_RES)
    return np.array([max(0.0, x1), max(0.0, y1), min(W, x2), min(H, y2)], dtype=np.float32)


def _box_to_point_inputs(box: np.ndarray, img_wh: tuple[int, int], device: torch.device) -> dict:
    W, H = float(img_wh[0]), float(img_wh[1])
    x1 = float(box[0]) / W * IMG_RES
    y1 = float(box[1]) / H * IMG_RES
    x2 = float(box[2]) / W * IMG_RES
    y2 = float(box[3]) / H * IMG_RES
    return {
        "point_coords": torch.tensor([[[x1, y1], [x2, y2]]], dtype=torch.float32, device=device),
        "point_labels": torch.tensor([[2, 3]], dtype=torch.int32, device=device),
    }


def _integral_mask_overlap(masks_bool: torch.Tensor, boxes_orig: np.ndarray, img_wh: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    if len(masks_bool) == 0 or len(boxes_orig) == 0:
        return np.zeros((len(masks_bool), len(boxes_orig)), dtype=np.float32), np.zeros((len(masks_bool),), dtype=np.float32)
    W, H = float(img_wh[0]), float(img_wh[1])
    m = masks_bool.to(torch.int32)
    mask_areas = m.flatten(1).sum(dim=1).detach().cpu().numpy().astype(np.float32)
    integ = torch.zeros((len(masks_bool), MASK_RES + 1, MASK_RES + 1), dtype=torch.int32, device=m.device)
    integ[:, 1:, 1:] = m.cumsum(dim=1).cumsum(dim=2)

    bx1 = np.clip(np.floor(boxes_orig[:, 0] / W * MASK_RES).astype(np.int64), 0, MASK_RES - 1)
    by1 = np.clip(np.floor(boxes_orig[:, 1] / H * MASK_RES).astype(np.int64), 0, MASK_RES - 1)
    bx2 = np.clip(np.ceil(boxes_orig[:, 2] / W * MASK_RES).astype(np.int64), bx1 + 1, MASK_RES)
    by2 = np.clip(np.ceil(boxes_orig[:, 3] / H * MASK_RES).astype(np.int64), by1 + 1, MASK_RES)

    bx1_t = torch.from_numpy(bx1).to(m.device)
    by1_t = torch.from_numpy(by1).to(m.device)
    bx2_t = torch.from_numpy(bx2).to(m.device)
    by2_t = torch.from_numpy(by2).to(m.device)

    inter_t = (
        integ[:, by2_t, bx2_t]
        - integ[:, by1_t, bx2_t]
        - integ[:, by2_t, bx1_t]
        + integ[:, by1_t, bx1_t]
    ).to(torch.float32)
    inter = inter_t.detach().cpu().numpy()
    box_areas = ((bx2 - bx1) * (by2 - by1)).astype(np.float32)[None, :]
    m_areas = np.maximum(mask_areas[:, None], 1.0)
    mb_iou = inter / (m_areas + box_areas - inter + 1e-6)
    return mb_iou, mask_areas


def _occ_box_fraction(union_mask_256: torch.Tensor | None, boxes_orig: np.ndarray, img_wh: tuple[int, int]) -> np.ndarray:
    if union_mask_256 is None or len(boxes_orig) == 0:
        return np.zeros((len(boxes_orig),), dtype=np.float32)
    W, H = float(img_wh[0]), float(img_wh[1])
    u = union_mask_256.to(torch.int32)
    integ = torch.zeros((MASK_RES + 1, MASK_RES + 1), dtype=torch.int32, device=u.device)
    integ[1:, 1:] = u.cumsum(dim=0).cumsum(dim=1)
    bx1 = np.clip(np.floor(boxes_orig[:, 0] / W * MASK_RES).astype(np.int64), 0, MASK_RES - 1)
    by1 = np.clip(np.floor(boxes_orig[:, 1] / H * MASK_RES).astype(np.int64), 0, MASK_RES - 1)
    bx2 = np.clip(np.ceil(boxes_orig[:, 2] / W * MASK_RES).astype(np.int64), bx1 + 1, MASK_RES)
    by2 = np.clip(np.ceil(boxes_orig[:, 3] / H * MASK_RES).astype(np.int64), by1 + 1, MASK_RES)
    bx1_t = torch.from_numpy(bx1).to(u.device)
    by1_t = torch.from_numpy(by1).to(u.device)
    bx2_t = torch.from_numpy(bx2).to(u.device)
    by2_t = torch.from_numpy(by2).to(u.device)
    inter = (integ[by2_t, bx2_t] - integ[by1_t, bx2_t] - integ[by2_t, bx1_t] + integ[by1_t, bx1_t]).detach().cpu().numpy().astype(np.float32)
    area = np.maximum(((bx2 - bx1) * (by2 - by1)).astype(np.float32), 1.0)
    return inter / area


class CleanSamModels:
    """Clean SAM 2.1 Large + optional 12K M3 MLP (zero DINOv2)."""

    def __init__(self, device: torch.device, amodal_ckpt: str = ""):
        from sam2.build_sam import build_sam2_video_predictor

        self.device = device
        self.sam = build_sam2_video_predictor(SAM2_CFG, str(SAM2_LARGE_CKPT), device=str(device))
        self.sam.eval()
        self.mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.amodal_mlp: AmodalRefinerMLP | None = None
        if amodal_ckpt:
            ckpt = torch.load(amodal_ckpt, map_location="cpu", weights_only=True)
            mlp = AmodalRefinerMLP()
            mlp.load_state_dict(ckpt["state_dict"])
            mlp.to(device).eval()
            self.amodal_mlp = mlp

    def preprocess_bgr(self, bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).to(self.device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).to(torch.float32) / 255.0
        img_1024 = F.interpolate(t, size=(IMG_RES, IMG_RES), mode="bilinear", align_corners=False)
        return (img_1024 - self.mean) / self.std


def _pack_mem_entry(out: dict, maskmem_features: torch.Tensor, maskmem_pos_enc: list[torch.Tensor]) -> dict:
    return {
        "pred_masks": out["pred_masks"],
        "pred_masks_high_res": out["pred_masks_high_res"],
        "object_score_logits": out["object_score_logits"],
        "obj_ptr": out["obj_ptr"],
        "maskmem_features": maskmem_features,
        "maskmem_pos_enc": maskmem_pos_enc,
    }


def _build_step_output_dict_s0(tr: TrackObj) -> dict:
    cond = {tr.cond_anchor[0]: tr.cond_anchor[1]} if tr.cond_anchor is not None else {}
    return {"cond_frame_outputs": cond, "non_cond_frame_outputs": dict(tr.fifo_slots)}


def _prune_fifo_s0(tr: TrackObj, cur_t: int) -> None:
    keep_min = cur_t - 15
    cond_t = tr.cond_anchor[0] if tr.cond_anchor is not None else -1
    for f in [k for k in tr.fifo_slots if k < keep_min or k == cond_t]:
        tr.fifo_slots.pop(f, None)


def _batched_propagate_tracks(
    sam,
    tracks: dict[int, TrackObj],
    live_tids: list[int],
    vision_feats: list[torch.Tensor],
    vision_pos_embeds: list[torch.Tensor],
    feat_sizes: list[tuple[int, int]],
    cur_t: int,
    num_frames: int | None = None,
) -> dict[int, dict]:
    """Mathematically exact batched equivalent of sam.track_step(..., run_mem_encoder=False)."""
    from sam2.modeling.sam2_utils import get_1d_sine_pe

    if not live_tids:
        return {}
    device = vision_feats[-1].device
    C = sam.hidden_dim
    H, W = feat_sizes[-1]
    eff_num_frames = num_frames if num_frames is not None else max(cur_t + 1, sam.max_obj_ptrs_in_encoder)
    max_ptrs = min(eff_num_frames, sam.max_obj_ptrs_in_encoder)
    t_diff_max = float(max(1, max_ptrs - 1))
    tpos_dim = C if sam.proj_tpos_enc_in_obj_ptrs else sam.mem_dim
    multimask_output = sam._use_multimask(is_init_cond_frame=False, point_inputs=None)

    groups: dict[tuple, list[int]] = {}
    for tid in live_tids:
        tr = tracks[tid]
        m_trels = tuple(
            sam.num_maskmem - tp
            for tp in range(1, sam.num_maskmem)
            if (cur_t - (sam.num_maskmem - tp)) in tr.fifo_slots
            and "maskmem_features" in tr.fifo_slots[cur_t - (sam.num_maskmem - tp)]
        )
        p_tdiffs = tuple(td for td in range(1, max_ptrs) if (cur_t - td) in tr.fifo_slots)
        sig = ("s0", tr.cond_anchor is not None, m_trels, p_tdiffs)
        groups.setdefault(sig, []).append(tid)

    results: dict[int, dict] = {}
    high_res_base = [
        x.permute(1, 2, 0).view(1, x.size(2), *s) for x, s in zip(vision_feats[:-1], feat_sizes[:-1])
    ]
    curr_last = vision_feats[-1]
    pos_last = vision_pos_embeds[-1]

    for sig, full_tids in groups.items():
        has_cond = sig[1]
        if not has_cond:
            for tid in full_tids:
                results[tid] = sam.track_step(
                    frame_idx=cur_t,
                    is_init_cond_frame=False,
                    current_vision_feats=vision_feats,
                    current_vision_pos_embeds=vision_pos_embeds,
                    feat_sizes=feat_sizes,
                    point_inputs=None,
                    mask_inputs=None,
                    output_dict=_build_step_output_dict_s0(tracks[tid]),
                    num_frames=eff_num_frames,
                    track_in_reverse=False,
                    run_mem_encoder=False,
                    prev_sam_mask_logits=None,
                )
            continue

        for s_idx in range(0, len(full_tids), 16):
            tids = full_tids[s_idx : s_idx + 16]
            B = len(tids)
            batch_tr = [tracks[tid] for tid in tids]
            to_cat_mem, to_cat_pos = [], []

            c_feats = torch.cat([tr.cond_anchor[1]["maskmem_features"] for tr in batch_tr], dim=0).to(device, non_blocking=True)
            c_pos = torch.cat([tr.cond_anchor[1]["maskmem_pos_enc"][-1] for tr in batch_tr], dim=0).to(device)
            to_cat_mem.append(c_feats.flatten(2).permute(2, 0, 1))
            to_cat_pos.append(c_pos.flatten(2).permute(2, 0, 1) + sam.maskmem_tpos_enc[sam.num_maskmem - 1])

            ptrs_list = [torch.cat([tr.cond_anchor[1]["obj_ptr"] for tr in batch_tr], dim=0).unsqueeze(0)]
            pos_list = [
                torch.tensor([float(cur_t - tr.cond_anchor[0]) for tr in batch_tr], device=device, dtype=torch.float32).unsqueeze(0)
            ]

            m_trels, p_tdiffs = sig[2], sig[3]
            for t_rel in m_trels:
                prev_f = cur_t - t_rel
                m_feats = torch.cat([tr.fifo_slots[prev_f]["maskmem_features"] for tr in batch_tr], dim=0).to(device, non_blocking=True)
                m_pos = torch.cat([tr.fifo_slots[prev_f]["maskmem_pos_enc"][-1] for tr in batch_tr], dim=0).to(device)
                to_cat_mem.append(m_feats.flatten(2).permute(2, 0, 1))
                to_cat_pos.append(m_pos.flatten(2).permute(2, 0, 1) + sam.maskmem_tpos_enc[t_rel - 1])
            for td in p_tdiffs:
                prev_f = cur_t - td
                p_vec = torch.cat([tr.fifo_slots[prev_f]["obj_ptr"] for tr in batch_tr], dim=0).unsqueeze(0)
                ptrs_list.append(p_vec)
                pos_list.append(torch.full((1, B), float(td), device=device, dtype=torch.float32))

            ptrs = torch.cat(ptrs_list, dim=0)
            pos_tensor = torch.cat(pos_list, dim=0)
            if sam.add_tpos_enc_to_obj_ptrs:
                obj_pos = sam.obj_ptr_tpos_proj(get_1d_sine_pe(pos_tensor / t_diff_max, dim=tpos_dim))
            else:
                obj_pos = ptrs.new_zeros(ptrs.size(0), B, sam.mem_dim)
            if sam.mem_dim < C:
                splits = C // sam.mem_dim
                obj_ptrs = ptrs.reshape(ptrs.size(0), B, splits, sam.mem_dim).permute(0, 2, 1, 3).flatten(0, 1)
                obj_pos = obj_pos.repeat_interleave(splits, dim=0)
            else:
                obj_ptrs = ptrs
            to_cat_mem.append(obj_ptrs)
            to_cat_pos.append(obj_pos)

            memory = torch.cat(to_cat_mem, dim=0)
            memory_pos_embed = torch.cat(to_cat_pos, dim=0)
            pix_feat_with_mem = sam.memory_attention(
                curr=[curr_last.expand(-1, B, -1)],
                curr_pos=[pos_last.expand(-1, B, -1)],
                memory=memory,
                memory_pos=memory_pos_embed,
                num_obj_ptr_tokens=obj_ptrs.shape[0],
            )
            pix_feat = pix_feat_with_mem.permute(1, 2, 0).view(B, C, H, W)
            high_res = [h.expand(B, -1, -1, -1) for h in high_res_base]
            (_, _, _, low_res_masks, high_res_masks, obj_ptr_out, object_score_logits) = sam._forward_sam_heads(
                backbone_features=pix_feat,
                point_inputs=None,
                mask_inputs=None,
                high_res_features=high_res,
                multimask_output=multimask_output,
            )
            for bi, tid in enumerate(tids):
                results[tid] = {
                    "pred_masks": low_res_masks[bi : bi + 1].detach().contiguous().clone(),
                    "pred_masks_high_res": high_res_masks[bi : bi + 1].detach().contiguous().clone(),
                    "obj_ptr": obj_ptr_out[bi : bi + 1].detach().contiguous().clone(),
                    "object_score_logits": object_score_logits[bi : bi + 1].detach().contiguous().clone(),
                }
    return results


def run_s0_sequence(
    models: CleanSamModels,
    split: str,
    seq: str,
    cfg: S0Config,
    max_frames: int | None = None,
    use_rule_ctrl: bool = False,
    use_amodal_mlp: bool = False,
    save_cache_path: Path | None = None,
) -> dict:
    """Run clean persistent S0 SAM 2.1 Large on one sequence, optionally caching per-frame telemetry + 256-dim obj_ptr."""
    img_dir, feat_dir = seq_paths(split, seq)
    det_reader = SeqDetections(feat_dir)
    img_files = sorted(img_dir.glob("*.jpg"))
    total_frames = len(img_files) if max_frames is None else min(len(img_files), int(max_frames))
    if total_frames == 0:
        raise RuntimeError(f"Zero frames for {split}/{seq}")

    sam = models.sam
    device = models.device
    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()

    tracks: dict[int, TrackObj] = {}
    next_tid = 1
    emitted_rows: list[tuple] = []

    cache_lists = {
        "frames": [],
        "tids": [],
        "modal_boxes": [],
        "det_boxes": [],
        "has_det": [],
        "det_conf": [],
        "scores": [],
        "nu": [],
        "ell": [],
        "miou": [],
        "roll_wh": [],
        "nbr_boxes": [],
        "has_nbr": [],
        "obj_ptrs": [],
    }
    telemetry = {
        "persistent_sam2_recoveries": 0,
        "births": 0,
        "non_finite_events": 0,
    }
    img_wh_seq = None

    def finalize_box(modal_box, det_box, det_conf, nu_i, ell_i, miou_i, roll_wh, nbr_box, img_wh):
        if use_amodal_mlp and models.amodal_mlp is not None:
            feat = build_amodal_feature(modal_box, det_box, det_conf, nu_i, ell_i, miou_i, roll_wh, nbr_box, img_wh)
            with torch.inference_mode():
                x_t = torch.from_numpy(feat).unsqueeze(0).to(device)
                delta = models.amodal_mlp(x_t).squeeze(0).detach().cpu().numpy()
            return apply_amodal_delta(modal_box, delta, nu_i, miou_i, img_wh)
        if use_rule_ctrl and det_box is not None and det_conf >= 0.30:
            mh = max(1.0, float(modal_box[3] - modal_box[1]))
            if nu_i < 0.75 or mh < 0.85 * roll_wh[1]:
                m_area = max(1.0, float((modal_box[2] - modal_box[0]) * mh))
                dh = max(1.0, float(det_box[3] - det_box[1]))
                d_area = float((det_box[2] - det_box[0]) * dh)
                ix1, iy1 = max(modal_box[0], det_box[0]), max(modal_box[1], det_box[1])
                ix2, iy2 = min(modal_box[2], det_box[2]), min(modal_box[3], det_box[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if d_area > 1.05 * m_area and dh <= 1.35 * max(roll_wh[1], mh) and (inter / m_area >= 0.50 or _single_iou(modal_box, det_box) >= 0.35):
                    return det_box.copy()
        return modal_box

    for idx_0 in range(total_frames):
        t = idx_0 + 1
        bgr = cv2.imread(str(img_files[idx_0]))
        if bgr is None:
            raise RuntimeError(f"Failed to read {img_files[idx_0]}")
        H_orig, W_orig = bgr.shape[:2]
        img_wh = (W_orig, H_orig)
        img_wh_seq = img_wh
        dets_all = det_reader.get(t, img_wh)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            img_norm = models.preprocess_bgr(bgr)
            backbone_out = sam.forward_image(img_norm)
            _, vision_feats, vision_pos_embeds, feat_sizes = sam._prepare_backbone_features(backbone_out)
            del backbone_out

        if not torch.isfinite(vision_feats[-1]).all():
            telemetry["non_finite_events"] += 1
            raise RuntimeError(f"Non-finite backbone feature at {seq} frame {t}")

        live_tids = sorted(tid for tid, tr in tracks.items() if tr.state != "TERMINATED")
        causal_num_frames = max(t + 1, sam.max_obj_ptrs_in_encoder)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            prop_outs = _batched_propagate_tracks(
                sam=sam,
                tracks=tracks,
                live_tids=live_tids,
                vision_feats=vision_feats,
                vision_pos_embeds=vision_pos_embeds,
                feat_sizes=feat_sizes,
                cur_t=t,
                num_frames=causal_num_frames,
            )

        non_lost_tids = [tid for tid in live_tids if tracks[tid].state != "LOST"]
        lost_tids_prev = [tid for tid in live_tids if tracks[tid].state == "LOST"]
        raw_masks: dict[int, torch.Tensor] = {}
        prop_boxes: dict[int, np.ndarray] = {}

        if live_tids:
            lr_all = torch.cat([prop_outs[tid]["pred_masks"] for tid in live_tids], dim=0)[:, 0]
            raw_bool_all = lr_all > 0
            for i, tid in enumerate(live_tids):
                tr = tracks[tid]
                raw_masks[tid] = raw_bool_all[i]
                tr.cur_ell = float(prop_outs[tid]["object_score_logits"].item())
                tr.cur_obj_ptr = prop_outs[tid]["obj_ptr"].squeeze(0).detach().to(torch.float16).cpu().numpy()
                if tid in lost_tids_prev:
                    mbox_l = _mask_to_box_orig(raw_bool_all[i], img_wh)
                    if mbox_l is not None:
                        prop_boxes[tid] = mbox_l
                    tr.last_modal_box = None
                    tr.cur_nu = 0.0
                    tr.cur_miou = 0.0

        K_act = len(non_lost_tids)
        if K_act > 0:
            lr_act = torch.cat([prop_outs[tid]["pred_masks"] for tid in non_lost_tids], dim=0)[:, 0]
            winner = torch.argmax(lr_act, dim=0)
            raw_act = lr_act > 0
            raw_areas = raw_act.flatten(1).sum(dim=1).detach().cpu().numpy().astype(np.float32)

            flat_r = raw_act.flatten(1).to(torch.float32)
            inter_mat = (flat_r @ flat_r.T).detach().cpu().numpy()
            min_areas = np.maximum(1.0, np.minimum(raw_areas[:, None], raw_areas[None, :]))
            miou_mat = inter_mat / min_areas
            np.fill_diagonal(miou_mat, 0.0)

            for i, tid in enumerate(non_lost_tids):
                tr = tracks[tid]
                ex_i = raw_act[i] & (winner == i)
                r_cnt = max(float(raw_areas[i]), 1.0)
                tr.cur_nu = float(ex_i.sum().item()) / r_cnt if raw_areas[i] > 0 else 0.0
                tr.cur_miou = float(miou_mat[i].max()) if K_act > 1 else 0.0
                mbox = _mask_to_box_orig(raw_act[i], img_wh)
                tr.last_modal_box = mbox
                if mbox is not None:
                    prop_boxes[tid] = mbox

        high_mask = dets_all[:, 4] >= cfg.tau_det
        low_mask = (dets_all[:, 4] >= cfg.tau_det_low) & (~high_mask)
        dets_hi = dets_all[high_mask]
        dets_lo = dets_all[low_mask]

        for tid in live_tids:
            tracks[tid].matched_det_box = None
            tracks[tid].matched_det_conf = 0.0

        matched_hi_dets: set[int] = set()
        matched_tids: set[int] = set()

        def match_stage(cand_tids: list[int], dets_sub: np.ndarray, used_det_set: set[int] | None = None, thresh: float = cfg.tau_match) -> None:
            if not cand_tids or len(dets_sub) == 0:
                return
            t_boxes = np.stack([prop_boxes.get(tid, tracks[tid].motion.predict_at(t, img_wh)) for tid in cand_tids], axis=0)
            b_iou = _box_iou_np(t_boxes, dets_sub[:, :4])
            m_tensors = torch.stack([raw_masks[tid] for tid in cand_tids], dim=0)
            mb_iou, _ = _integral_mask_overlap(m_tensors, dets_sub[:, :4], img_wh)
            sim = np.maximum(0.5 * mb_iou + 0.5 * b_iou, 0.85 * b_iou)
            ri, ci = linear_sum_assignment(1.0 - sim)
            for r, c in zip(ri, ci):
                if sim[r, c] >= thresh:
                    tid = cand_tids[r]
                    tracks[tid].matched_det_box = dets_sub[c, :4].copy()
                    tracks[tid].matched_det_conf = float(dets_sub[c, 4])
                    tracks[tid].last_score = float(dets_sub[c, 4])
                    matched_tids.add(tid)
                    if used_det_set is not None:
                        used_det_set.add(c)

        rel_tids = [tid for tid in non_lost_tids if tracks[tid].state == "RELIABLE" and tracks[tid].unmatched_det_frames == 0]
        con_tids = [tid for tid in non_lost_tids if tid not in set(rel_tids)]
        match_stage(rel_tids, dets_hi, matched_hi_dets)
        rem_hi_idx = [i for i in range(len(dets_hi)) if i not in matched_hi_dets]
        if con_tids and rem_hi_idx:
            sub_used: set[int] = set()
            match_stage(con_tids, dets_hi[rem_hi_idx], sub_used)
            for sc in sub_used:
                matched_hi_dets.add(rem_hi_idx[sc])
        rem_active = [tid for tid in non_lost_tids if tid not in matched_tids]
        match_stage(rem_active, dets_lo, None)

        for tid in non_lost_tids:
            if tracks[tid].matched_det_box is not None:
                tracks[tid].unmatched_det_frames = 0
            else:
                tracks[tid].unmatched_det_frames += 1

        unmatched_hi_idx = [i for i in range(len(dets_hi)) if i not in matched_hi_dets]
        unmatched_hi = dets_hi[unmatched_hi_idx] if unmatched_hi_idx else np.zeros((0, 5), dtype=np.float32)

        valid_occ = [
            raw_masks[tid] for tid in non_lost_tids
            if tracks[tid].last_modal_box is not None and tracks[tid].unmatched_det_frames <= 2
        ]
        union_occ = torch.any(torch.stack(valid_occ, dim=0), dim=0) if valid_occ else None

        # Persistent SAM 2.1 propagation re-lock for LOST tracks (ZERO DINOv2)
        recovered_lost_tids: set[int] = set()
        reid_recovered_dets: set[int] = set()
        if lost_tids_prev and len(unmatched_hi) > 0:
            t_boxes_l = np.stack([prop_boxes.get(tid, tracks[tid].motion.predict_at(t, img_wh)) for tid in lost_tids_prev], axis=0)
            b_iou_l = _box_iou_np(t_boxes_l, unmatched_hi[:, :4])
            m_tensors_l = torch.stack([raw_masks[tid] for tid in lost_tids_prev], dim=0)
            mb_iou_l, _ = _integral_mask_overlap(m_tensors_l, unmatched_hi[:, :4], img_wh)
            sam2_sim = np.maximum(0.5 * mb_iou_l + 0.5 * b_iou_l, 0.85 * b_iou_l)
            for li, tid in enumerate(lost_tids_prev):
                if tracks[tid].cur_ell <= 0.0 and tid not in prop_boxes:
                    sam2_sim[li, :] = 0.0
            ri1, ci1 = linear_sum_assignment(-sam2_sim)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for r, c in zip(ri1, ci1):
                    if sam2_sim[r, c] < 0.28:
                        continue
                    tid = lost_tids_prev[r]
                    tr = tracks[tid]
                    db = unmatched_hi[c, :4].copy()
                    telemetry["persistent_sam2_recoveries"] += 1
                    pt = _box_to_point_inputs(db, img_wh, device)
                    out = sam.track_step(
                        frame_idx=t,
                        is_init_cond_frame=True,
                        current_vision_feats=vision_feats,
                        current_vision_pos_embeds=vision_pos_embeds,
                        feat_sizes=feat_sizes,
                        point_inputs=pt,
                        mask_inputs=None,
                        output_dict=_build_step_output_dict_s0(tr),
                        num_frames=causal_num_frames,
                        track_in_reverse=False,
                        run_mem_encoder=False,
                        prev_sam_mask_logits=None,
                    )
                    prop_outs[tid] = out
                    rmask = out["pred_masks"][0, 0] > 0
                    raw_masks[tid] = rmask
                    exmask = rmask & (~union_occ if union_occ is not None else torch.ones_like(rmask))
                    tmp_mb = _mask_to_box_orig(rmask, img_wh)
                    tr.last_modal_box = tmp_mb if tmp_mb is not None else db.copy()
                    tr.matched_det_box = db
                    tr.matched_det_conf = float(unmatched_hi[c, 4])
                    tr.last_score = float(unmatched_hi[c, 4])
                    tr.cur_ell = float(out["object_score_logits"].item())
                    tr.cur_nu = float(exmask.sum().item()) / max(float(rmask.sum().item()), 1.0)
                    tr.cur_miou = 0.0
                    tr.cur_obj_ptr = out["obj_ptr"].squeeze(0).detach().to(torch.float16).cpu().numpy()
                    tr.lost_frames = 0
                    tr.unmatched_det_frames = 0
                    tr.state = "RELIABLE"
                    tr.motion.update(tr.last_modal_box, t)
                    recovered_lost_tids.add(tid)
                    reid_recovered_dets.add(c)
                    union_occ = rmask if union_occ is None else (union_occ | rmask)

        # Spawn truly new tracks for unmatched high-conf detections
        occ_fracs = _occ_box_fraction(union_occ, unmatched_hi[:, :4] if len(unmatched_hi) else np.zeros((0, 4)), img_wh)
        if len(unmatched_hi) > 0:
            active_boxes_all = (
                np.stack([tracks[tid].last_modal_box for tid in non_lost_tids + list(recovered_lost_tids) if tracks[tid].last_modal_box is not None], axis=0)
                if any(tracks[tid].last_modal_box is not None for tid in non_lost_tids + list(recovered_lost_tids))
                else np.zeros((0, 4), dtype=np.float32)
            )
            max_box_ious = _box_iou_np(unmatched_hi[:, :4], active_boxes_all).max(axis=1) if len(active_boxes_all) else np.zeros((len(unmatched_hi),))
            for di in range(len(unmatched_hi)):
                if di in reid_recovered_dets:
                    continue
                db = unmatched_hi[di, :4]
                if float((db[2] - db[0]) * (db[3] - db[1])) < cfg.min_box_area:
                    continue
                if occ_fracs[di] >= cfg.tau_new or max_box_ious[di] >= 0.45:
                    continue
                tid = next_tid
                next_tid += 1
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    pt = _box_to_point_inputs(db, img_wh, device)
                    out = sam.track_step(
                        frame_idx=t,
                        is_init_cond_frame=True,
                        current_vision_feats=vision_feats,
                        current_vision_pos_embeds=vision_pos_embeds,
                        feat_sizes=feat_sizes,
                        point_inputs=pt,
                        mask_inputs=None,
                        output_dict={"cond_frame_outputs": {}, "non_cond_frame_outputs": {}},
                        num_frames=causal_num_frames,
                        track_in_reverse=False,
                        run_mem_encoder=False,
                        prev_sam_mask_logits=None,
                    )
                    rmask = out["pred_masks"][0, 0] > 0
                    tmp_mb = _mask_to_box_orig(rmask, img_wh)
                    mbox = tmp_mb if tmp_mb is not None else db.copy()
                    tr = TrackObj(
                        tid=tid,
                        birth_t=t,
                        motion=MotionState(mbox, t),
                        roll_w=float(mbox[2] - mbox[0]),
                        roll_h=float(mbox[3] - mbox[1]),
                        roll_area=max(1.0, float(rmask.sum().item())),
                        last_modal_box=mbox,
                        last_score=float(unmatched_hi[di, 4]),
                        matched_det_box=db.copy(),
                        matched_det_conf=float(unmatched_hi[di, 4]),
                        cur_ell=float(out["object_score_logits"].item()),
                        cur_nu=1.0,
                        cur_miou=0.0,
                        cur_obj_ptr=out["obj_ptr"].squeeze(0).detach().to(torch.float16).cpu().numpy(),
                    )
                    mf, mp = sam._encode_new_memory(
                        current_vision_feats=vision_feats,
                        feat_sizes=feat_sizes,
                        pred_masks_high_res=out["pred_masks_high_res"],
                        object_score_logits=out["object_score_logits"],
                        is_mask_from_pts=True,
                    )
                    tr.cond_anchor = (t, _pack_mem_entry(out, mf, mp))
                tracks[tid] = tr
                prop_outs[tid] = out
                raw_masks[tid] = rmask
                telemetry["births"] += 1
                union_occ = rmask if union_occ is None else (union_occ | rmask)

        for tid in lost_tids_prev:
            if tid not in recovered_lost_tids:
                tr = tracks[tid]
                tr.lost_frames += 1
                if tr.lost_frames > cfg.t_lost:
                    tr.state = "TERMINATED"

        to_encode_s0 = []
        for tid in non_lost_tids + list(recovered_lost_tids):
            tr = tracks[tid]
            has_mask = tr.last_modal_box is not None and tr.cur_ell > 0.0

            if tid not in recovered_lost_tids and tr.matched_det_box is not None and tr.matched_det_conf >= cfg.tau_det and not has_mask:
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    pt = _box_to_point_inputs(tr.matched_det_box, img_wh, device)
                    qr_out = sam.track_step(
                        frame_idx=t,
                        is_init_cond_frame=True,
                        current_vision_feats=vision_feats,
                        current_vision_pos_embeds=vision_pos_embeds,
                        feat_sizes=feat_sizes,
                        point_inputs=pt,
                        mask_inputs=None,
                        output_dict=_build_step_output_dict_s0(tr),
                        num_frames=causal_num_frames,
                        track_in_reverse=False,
                        run_mem_encoder=False,
                        prev_sam_mask_logits=None,
                    )
                    prop_outs[tid] = qr_out
                    rm = qr_out["pred_masks"][0, 0] > 0
                    raw_masks[tid] = rm
                    tr.cur_ell = float(qr_out["object_score_logits"].item())
                    tr.cur_obj_ptr = qr_out["obj_ptr"].squeeze(0).detach().to(torch.float16).cpu().numpy()
                    tmp_qb = _mask_to_box_orig(rm, img_wh)
                    tr.last_modal_box = tmp_qb if tmp_qb is not None else tr.matched_det_box.copy()
                    tr.cur_nu = 1.0
                    tr.cur_miou = 0.0
                    has_mask = tr.last_modal_box is not None

            if tr.unmatched_det_frames > 2:
                tr.lost_frames += 1
                tr.state = "TERMINATED" if tr.lost_frames > cfg.t_lost else "LOST"
                tr.last_modal_box = None
                continue

            if has_mask and tr.cur_ell >= cfg.tau_emit_s0:
                tr.lost_frames = 0
                tr.state = "RELIABLE" if tr.unmatched_det_frames == 0 else "CONTESTED_OCCLUDED"
                tr.motion.update(tr.last_modal_box, t)
                if tr.unmatched_det_frames == 0:
                    mw = float(tr.last_modal_box[2] - tr.last_modal_box[0])
                    mh = float(tr.last_modal_box[3] - tr.last_modal_box[1])
                    tr.roll_w = 0.85 * tr.roll_w + 0.15 * mw
                    tr.roll_h = 0.85 * tr.roll_h + 0.15 * mh
                if tr.unmatched_det_frames == 0 and tr.cur_ell >= cfg.tau_mem_s0:
                    to_encode_s0.append(tid)
            elif tr.matched_det_box is not None:
                tr.lost_frames = 0
                tr.state = "CONTESTED_OCCLUDED"
                tr.last_modal_box = tr.matched_det_box.copy()
                tr.motion.update(tr.last_modal_box, t)
            else:
                tr.lost_frames += 1
                tr.state = "TERMINATED" if tr.lost_frames > cfg.t_lost else "LOST"
                tr.last_modal_box = None

        if to_encode_s0:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                hr_all_e = torch.cat([prop_outs[tid]["pred_masks_high_res"] for tid in to_encode_s0], dim=0)
                if len(to_encode_s0) > 1:
                    hr_all_e = sam._apply_non_overlapping_constraints(hr_all_e)
                sc_all_e = torch.cat([prop_outs[tid]["object_score_logits"] for tid in to_encode_s0], dim=0)
                for s_i in range(0, len(to_encode_s0), 16):
                    sub_tids = to_encode_s0[s_i : s_i + 16]
                    B_e = len(sub_tids)
                    mf_b, mp_b = sam._encode_new_memory(
                        current_vision_feats=[vision_feats[-1].expand(-1, B_e, -1)],
                        feat_sizes=feat_sizes[-1:],
                        pred_masks_high_res=hr_all_e[s_i : s_i + 16],
                        object_score_logits=sc_all_e[s_i : s_i + 16],
                        is_mask_from_pts=False,
                    )
                    for idx_e, tid in enumerate(sub_tids):
                        tr = tracks[tid]
                        out = prop_outs[tid]
                        tr.fifo_slots[t] = _pack_mem_entry(out, mf_b[idx_e : idx_e + 1], [p[idx_e : idx_e + 1] for p in mp_b])
                        _prune_fifo_s0(tr, t)
                del hr_all_e, sc_all_e
        prop_outs.clear()

        for tid in [tid for tid, tr in tracks.items() if tr.state == "TERMINATED"]:
            tracks.pop(tid, None)

        alive_emit = sorted(
            tid for tid, tr in tracks.items()
            if tr.state in ("RELIABLE", "CONTESTED_OCCLUDED") and tr.last_modal_box is not None
        )
        emit_boxes = {tid: tracks[tid].last_modal_box for tid in alive_emit}
        for tid in alive_emit:
            tr = tracks[tid]
            mb = emit_boxes[tid]
            nbr_b = None
            best_niou = 0.0
            for oid in alive_emit:
                if oid == tid:
                    continue
                iou_o = _single_iou(mb, emit_boxes[oid])
                if iou_o > best_niou:
                    best_niou = iou_o
                    nbr_b = emit_boxes[oid]

            if save_cache_path is not None:
                cache_lists["frames"].append(t)
                cache_lists["tids"].append(tid)
                cache_lists["modal_boxes"].append(mb.copy())
                cache_lists["det_boxes"].append(tr.matched_det_box.copy() if tr.matched_det_box is not None else np.zeros(4, dtype=np.float32))
                cache_lists["has_det"].append(1 if tr.matched_det_box is not None else 0)
                cache_lists["det_conf"].append(float(tr.matched_det_conf))
                cache_lists["scores"].append(float(tr.last_score))
                cache_lists["nu"].append(float(tr.cur_nu))
                cache_lists["ell"].append(float(tr.cur_ell))
                cache_lists["miou"].append(float(tr.cur_miou))
                cache_lists["roll_wh"].append([float(tr.roll_w), float(tr.roll_h)])
                cache_lists["nbr_boxes"].append(nbr_b.copy() if nbr_b is not None else np.zeros(4, dtype=np.float32))
                cache_lists["has_nbr"].append(1 if nbr_b is not None else 0)
                ptr = tr.cur_obj_ptr if tr.cur_obj_ptr is not None else np.zeros(256, dtype=np.float16)
                cache_lists["obj_ptrs"].append(ptr)

            out_box = finalize_box(
                mb,
                tr.matched_det_box,
                float(tr.matched_det_conf),
                float(tr.cur_nu),
                float(tr.cur_ell),
                float(tr.cur_miou),
                (float(tr.roll_w), float(tr.roll_h)),
                nbr_b,
                img_wh,
            )
            x1, y1, x2, y2 = map(float, out_box)
            emitted_rows.append((t, tid, x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1), float(tr.last_score)))

    elapsed = time.perf_counter() - t_wall0
    peak_vram_gib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
    fps = float(total_frames / max(elapsed, 1e-6))

    if save_cache_path is not None and img_wh_seq is not None:
        save_cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_cache_path,
            frames=np.asarray(cache_lists["frames"], dtype=np.int32),
            tids=np.asarray(cache_lists["tids"], dtype=np.int32),
            modal_boxes=np.asarray(cache_lists["modal_boxes"], dtype=np.float32).reshape(-1, 4),
            det_boxes=np.asarray(cache_lists["det_boxes"], dtype=np.float32).reshape(-1, 4),
            has_det=np.asarray(cache_lists["has_det"], dtype=np.uint8),
            det_conf=np.asarray(cache_lists["det_conf"], dtype=np.float32),
            scores=np.asarray(cache_lists["scores"], dtype=np.float32),
            nu=np.asarray(cache_lists["nu"], dtype=np.float32),
            ell=np.asarray(cache_lists["ell"], dtype=np.float32),
            miou=np.asarray(cache_lists["miou"], dtype=np.float32),
            roll_wh=np.asarray(cache_lists["roll_wh"], dtype=np.float32).reshape(-1, 2),
            nbr_boxes=np.asarray(cache_lists["nbr_boxes"], dtype=np.float32).reshape(-1, 4),
            has_nbr=np.asarray(cache_lists["has_nbr"], dtype=np.uint8),
            obj_ptrs=np.asarray(cache_lists["obj_ptrs"], dtype=np.float16).reshape(-1, 256),
            img_wh=np.asarray(img_wh_seq, dtype=np.int32),
        )

    tracks.clear()
    torch.cuda.empty_cache()

    return {
        "sequence": seq,
        "split": split,
        "frames": total_frames,
        "elapsed_seconds": elapsed,
        "fps": fps,
        "peak_vram_gib": peak_vram_gib,
        "rows": emitted_rows,
        "telemetry": telemetry,
    }


def emit_arm_from_cache(
    cache_npz_path: Path,
    arm: str,
    amodal_ckpt: str = "",
) -> list[tuple]:
    """Deterministically materialize A0/A1/A2 MOT rows from cached S0 rollout telemetry (identical to live emit)."""
    npz = np.load(cache_npz_path)
    frames = npz["frames"]
    tids = npz["tids"]
    modals = npz["modal_boxes"].astype(np.float32)
    scores = npz["scores"].astype(np.float32)
    img_wh = (int(npz["img_wh"][0]), int(npz["img_wh"][1]))

    if arm == "A0_S0_PERSISTENT_SAM2":
        boxes = modals
    elif arm == "A1_S0_RULE_CTRL":
        dets = npz["det_boxes"].astype(np.float32)
        has_det = npz["has_det"].astype(bool)
        det_conf = npz["det_conf"].astype(np.float32)
        nu = npz["nu"].astype(np.float32)
        roll_h = npz["roll_wh"][:, 1].astype(np.float32)
        boxes = modals.copy()
        for k in range(len(boxes)):
            if not has_det[k] or det_conf[k] < 0.30:
                continue
            mb = modals[k]
            db = dets[k]
            mh = max(1.0, float(mb[3] - mb[1]))
            if nu[k] < 0.75 or mh < 0.85 * roll_h[k]:
                m_area = max(1.0, float((mb[2] - mb[0]) * mh))
                dh = max(1.0, float(db[3] - db[1]))
                d_area = float((db[2] - db[0]) * dh)
                ix1, iy1 = max(mb[0], db[0]), max(mb[1], db[1])
                ix2, iy2 = min(mb[2], db[2]), min(mb[3], db[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if d_area > 1.05 * m_area and dh <= 1.35 * max(roll_h[k], mh) and (inter / m_area >= 0.50 or _single_iou(mb, db) >= 0.35):
                    boxes[k] = db
    elif arm == "A2_S0_M3_ONLINE":
        assert amodal_ckpt, "amodal_ckpt required for A2_S0_M3_ONLINE"
        ckpt = torch.load(amodal_ckpt, map_location="cpu", weights_only=True)
        mlp = AmodalRefinerMLP()
        mlp.load_state_dict(ckpt["state_dict"])
        mlp.eval()
        feats = build_features_from_cache_npz(npz)
        with torch.inference_mode():
            deltas = mlp(torch.from_numpy(feats)).numpy()
        boxes = decode_delta_batch_np(modals, deltas, npz["nu"].astype(np.float32), npz["miou"].astype(np.float32), img_wh)
    else:
        raise ValueError(f"Unsupported cache emission arm: {arm}")

    rows = []
    for k in range(len(frames)):
        x1, y1, x2, y2 = map(float, boxes[k])
        rows.append((int(frames[k]), int(tids[k]), x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1), float(scores[k])))
    return rows


def write_mot_txt(rows: list[tuple], out_txt: Path) -> None:
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{int(fr)},{int(tid)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{sc:.4f},-1,-1,-1\n"
        for (fr, tid, x, y, w, h, sc) in rows
    ]
    out_txt.write_text("".join(lines))
