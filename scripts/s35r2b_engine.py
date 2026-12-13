#!/usr/bin/env python3
"""S35-rev2b CA-BiSAM v2b engine: Persistent SAM 2.1 propagation, chronological clean memory, closed-bijection M2 BI-Island, & 6 arms."""

from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F

from s35r2b_amodal import (
    AmodalRefinerMLP,
    apply_amodal_delta,
    build_amodal_feature,
)
from s35r2b_common import (
    DANCE_ROOT,
    DINO_CKPT,
    DINO_REPO,
    SAM2_CFG,
    SAM2_LARGE_CKPT,
    S26,
    S27,
)


MASK_RES = 256
IMG_RES = 1024
DINO_RES = 518
DINO_GRID = 37
W_MAX = 45

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class ArmConfig:
    arm_name: str
    tau_det: float = 0.50
    tau_det_low: float = 0.20
    tau_new: float = 0.35
    tau_match: float = 0.22
    tau_emit_s0: float = -1.0
    tau_mem_s0: float = 0.0
    min_box_area: float = 400.0
    t_lost: int = 25
    # M1
    use_m1: bool = False
    theta_nu: float = 0.60
    tau_occ: float = 0.25
    tau_ell_clean: float = 1.2
    tau_reid: float = 0.68
    coi_miou: float = 0.75
    # M2
    use_m2: bool = False
    w_max: int = W_MAX
    alpha_f: float = 0.25
    alpha_b: float = 0.35
    alpha_a: float = 0.28
    alpha_m: float = 0.12
    delta_swap: float = 0.08
    tau_stitch: float = 0.52
    # M3
    use_rule_ctrl: bool = False
    use_amodal_mlp: bool = False
    tau_amodal_nu: float = 0.75
    amodal_ckpt: str = ""

    @classmethod
    def for_arm(cls, arm: str, overrides: dict | None = None) -> "ArmConfig":
        if arm == "S0_SAM2_NATIVE_BASE":
            cfg = cls(arm_name=arm, t_lost=25, use_m1=False, use_m2=False)
        elif arm == "S1_CA_MEM_ONLINE":
            cfg = cls(arm_name=arm, t_lost=28, use_m1=True, use_m2=False)
        elif arm == "S1_M3_ONLINE":
            cfg = cls(arm_name=arm, t_lost=28, use_m1=True, use_m2=False, use_amodal_mlp=True)
        elif arm == "S2_CA_BI_ISLAND":
            cfg = cls(arm_name=arm, t_lost=28, use_m1=True, use_m2=True)
        elif arm == "S3_RULE_CTRL":
            cfg = cls(arm_name=arm, t_lost=28, use_m1=True, use_m2=True, use_rule_ctrl=True)
        elif arm == "S3_CA_BI_AMODAL":
            cfg = cls(arm_name=arm, t_lost=28, use_m1=True, use_m2=True, use_amodal_mlp=True)
        else:
            raise ValueError(f"Unknown arm: {arm}")
        if overrides:
            for k, v in overrides.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
        return cfg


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

    def update(self, box: np.ndarray, t: int, clean: bool = True) -> None:
        if not clean:
            return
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
    state: str = "RELIABLE"  # RELIABLE | CONTESTED_OCCLUDED | LOST | TERMINATED
    lost_frames: int = 0
    unmatched_det_frames: int = 0
    last_clean_t: int = 0
    last_anchor_t: int = 0
    cond_anchor: tuple[int, dict] | None = None
    # Chronological queue of <= 6 MOST RECENT clean RELIABLE slots (Fix 2)
    reliable_slots: list[tuple[int, dict]] = field(default_factory=list)
    fifo_slots: dict[int, dict] = field(default_factory=dict)
    dino_anchor: np.ndarray | None = None
    last_modal_box: np.ndarray | None = None
    last_score: float = 0.9
    matched_det_box: np.ndarray | None = None
    matched_det_conf: float = 0.0
    cur_ell: float = 0.0
    cur_nu: float = 1.0
    cur_miou: float = 0.0
    cur_smot: float = 1.0
    coi_suppressed: bool = False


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
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(1.0, float((a[2] - a[0]) * (a[3] - a[1])))
    ab = max(1.0, float((b[2] - b[0]) * (b[3] - b[1])))
    return inter / (aa + ab - inter + 1e-6)


def _mask_to_box_orig(mask_bool: torch.Tensor, img_wh: tuple[int, int], min_pixels: int = 16) -> np.ndarray | None:
    if int(mask_bool.sum().item()) < min_pixels:
        return None
    ys, xs = torch.nonzero(mask_bool, as_tuple=True)
    x1 = float(xs.min().item()) * (img_wh[0] / MASK_RES)
    y1 = float(ys.min().item()) * (img_wh[1] / MASK_RES)
    x2 = float(xs.max().item() + 1) * (img_wh[0] / MASK_RES)
    y2 = float(ys.max().item() + 1) * (img_wh[1] / MASK_RES)
    if x2 - x1 < 2.0 or y2 - y1 < 2.0:
        return None
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def _box_to_point_inputs(box: np.ndarray, img_wh: tuple[int, int], device: torch.device) -> dict:
    sx = IMG_RES / float(img_wh[0])
    sy = IMG_RES / float(img_wh[1])
    coords = torch.tensor(
        [[[box[0] * sx, box[1] * sy], [box[2] * sx, box[3] * sy]]],
        dtype=torch.float32,
        device=device,
    )
    labels = torch.tensor([[2, 3]], dtype=torch.int32, device=device)
    return {"point_coords": coords, "point_labels": labels}


def _integral_mask_overlap(masks_bool: torch.Tensor, boxes_orig: np.ndarray, img_wh: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    K = masks_bool.shape[0]
    M = len(boxes_orig)
    if K == 0 or M == 0:
        return np.zeros((K, M), dtype=np.float32), np.zeros((K,), dtype=np.float32)

    m_f = masks_bool.to(torch.int32)
    mask_areas = m_f.flatten(1).sum(dim=1).detach().cpu().numpy().astype(np.float32)
    ii = torch.zeros((K, MASK_RES + 1, MASK_RES + 1), dtype=torch.int32, device=masks_bool.device)
    ii[:, 1:, 1:] = m_f.cumsum(dim=1).cumsum(dim=2)

    sx = MASK_RES / float(img_wh[0])
    sy = MASK_RES / float(img_wh[1])
    x1 = np.clip(np.floor(boxes_orig[:, 0] * sx).astype(np.int64), 0, MASK_RES - 1)
    y1 = np.clip(np.floor(boxes_orig[:, 1] * sy).astype(np.int64), 0, MASK_RES - 1)
    x2 = np.maximum(np.clip(np.ceil(boxes_orig[:, 2] * sx).astype(np.int64), 1, MASK_RES), x1 + 1)
    y2 = np.maximum(np.clip(np.ceil(boxes_orig[:, 3] * sy).astype(np.int64), 1, MASK_RES), y1 + 1)

    t_x1 = torch.from_numpy(x1).to(masks_bool.device)
    t_y1 = torch.from_numpy(y1).to(masks_bool.device)
    t_x2 = torch.from_numpy(x2).to(masks_bool.device)
    t_y2 = torch.from_numpy(y2).to(masks_bool.device)

    inter = (
        ii[:, t_y2, t_x2] - ii[:, t_y1, t_x2] - ii[:, t_y2, t_x1] + ii[:, t_y1, t_x1]
    ).detach().cpu().numpy().astype(np.float32)
    box_areas = np.maximum(1.0, (x2 - x1) * (y2 - y1)).astype(np.float32)[None, :]
    union = mask_areas[:, None] + box_areas - inter + 1e-6
    return inter / union, mask_areas


def _occ_box_fraction(union_mask_256: torch.Tensor | None, boxes_orig: np.ndarray, img_wh: tuple[int, int]) -> np.ndarray:
    M = len(boxes_orig)
    if union_mask_256 is None or M == 0:
        return np.zeros((M,), dtype=np.float32)
    ii = torch.zeros((MASK_RES + 1, MASK_RES + 1), dtype=torch.int32, device=union_mask_256.device)
    ii[1:, 1:] = union_mask_256.to(torch.int32).cumsum(dim=0).cumsum(dim=1)
    sx = MASK_RES / float(img_wh[0])
    sy = MASK_RES / float(img_wh[1])
    x1 = np.clip(np.floor(boxes_orig[:, 0] * sx).astype(np.int64), 0, MASK_RES - 1)
    y1 = np.clip(np.floor(boxes_orig[:, 1] * sy).astype(np.int64), 0, MASK_RES - 1)
    x2 = np.maximum(np.clip(np.ceil(boxes_orig[:, 2] * sx).astype(np.int64), 1, MASK_RES), x1 + 1)
    y2 = np.maximum(np.clip(np.ceil(boxes_orig[:, 3] * sy).astype(np.int64), 1, MASK_RES), y1 + 1)
    tx1 = torch.from_numpy(x1).to(union_mask_256.device)
    ty1 = torch.from_numpy(y1).to(union_mask_256.device)
    tx2 = torch.from_numpy(x2).to(union_mask_256.device)
    ty2 = torch.from_numpy(y2).to(union_mask_256.device)
    inter = (ii[ty2, tx2] - ii[ty1, tx2] - ii[ty2, tx1] + ii[ty1, tx1]).detach().cpu().numpy().astype(np.float32)
    area = np.maximum(1.0, (x2 - x1) * (y2 - y1)).astype(np.float32)
    return inter / area


class EngineModels:
    """SAM 2.1 Large + optional Apache-2.0 DINOv2 + optional M3 MLP."""

    def __init__(self, device: torch.device, load_dino: bool = True, amodal_ckpt: str = ""):
        self.device = device
        torch.backends.cudnn.benchmark = False
        from sam2.build_sam import build_sam2_video_predictor

        self.sam = build_sam2_video_predictor(SAM2_CFG, str(SAM2_LARGE_CKPT), device=str(device))
        self.sam.eval()

        self.mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

        self.dino = None
        if load_dino:
            self.dino = torch.hub.load(str(DINO_REPO), "dinov2_vitb14_reg", source="local", pretrained=False)
            sd = torch.load(str(DINO_CKPT), map_location="cpu", weights_only=True)
            self.dino.load_state_dict(sd, strict=True)
            self.dino.to(device).eval()

        self.amodal_mlp = None
        if amodal_ckpt:
            ck = torch.load(amodal_ckpt, map_location="cpu", weights_only=True)
            self.amodal_mlp = AmodalRefinerMLP().to(device)
            self.amodal_mlp.load_state_dict(ck["state_dict"], strict=True)
            self.amodal_mlp.eval()

    @torch.inference_mode()
    def preprocess_bgr(self, bgr: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t_u8 = torch.from_numpy(rgb).to(self.device, non_blocking=True)
        t_f = t_u8.permute(2, 0, 1).unsqueeze(0).to(torch.float32) / 255.0
        resized = F.interpolate(t_f, size=(IMG_RES, IMG_RES), mode="bilinear", align_corners=False, antialias=True)
        normed = (resized - self.mean) / self.std
        return normed, t_f

    @torch.inference_mode()
    def extract_dino_grid(self, rgb_float_1chw: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(rgb_float_1chw, size=(DINO_RES, DINO_RES), mode="bilinear", align_corners=False, antialias=True)
        x = (x - self.mean) / self.std
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.dino.forward_features(x)
            tokens = out["x_norm_patchtokens"]
        return tokens.reshape(DINO_GRID, DINO_GRID, -1).to(torch.float32)

    @torch.inference_mode()
    def pool_mask_feature(
        self,
        dino_grid: torch.Tensor,
        mask_256: torch.Tensor | None = None,
        box_orig: np.ndarray | None = None,
        img_wh: tuple[int, int] | None = None,
        occ_mask_256: torch.Tensor | None = None,
    ) -> np.ndarray | None:
        if mask_256 is not None and int(mask_256.sum().item()) >= 12:
            w = F.interpolate(
                mask_256.to(torch.float32).unsqueeze(0).unsqueeze(0),
                size=(DINO_GRID, DINO_GRID),
                mode="area",
            ).squeeze(0).squeeze(0)
            if w.sum().item() > 0.25:
                feat = (dino_grid * w.unsqueeze(-1)).sum(dim=(0, 1)) / w.sum()
                return F.normalize(feat, dim=0).detach().cpu().numpy().astype(np.float32)

        if box_orig is not None and img_wh is not None:
            W, H = float(img_wh[0]), float(img_wh[1])
            x1, y1, x2, y2 = map(float, box_orig)
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            hw, hh = 0.35 * (x2 - x1), 0.35 * (y2 - y1)
            gx1 = max(0, min(DINO_GRID - 1, int((cx - hw) / W * DINO_GRID)))
            gy1 = max(0, min(DINO_GRID - 1, int((cy - hh) / H * DINO_GRID)))
            gx2 = max(gx1 + 1, min(DINO_GRID, int(np.ceil((cx + hw) / W * DINO_GRID))))
            gy2 = max(gy1 + 1, min(DINO_GRID, int(np.ceil((cy + hh) / H * DINO_GRID))))
            mask_box = torch.zeros((DINO_GRID, DINO_GRID), dtype=torch.float32, device=dino_grid.device)
            mask_box[gy1:gy2, gx1:gx2] = 1.0
            if occ_mask_256 is not None:
                occ_g = F.interpolate(
                    occ_mask_256.to(torch.float32).unsqueeze(0).unsqueeze(0),
                    size=(DINO_GRID, DINO_GRID),
                    mode="area",
                ).squeeze(0).squeeze(0)
                clean_box = mask_box * (1.0 - occ_g).clamp(min=0.0)
                if clean_box.sum().item() > 0.5:
                    mask_box = clean_box
            feat = (dino_grid * mask_box.unsqueeze(-1)).sum(dim=(0, 1)) / mask_box.sum().clamp(min=1e-4)
            return F.normalize(feat, dim=0).detach().cpu().numpy().astype(np.float32)
        return None


def _pack_mem_entry(out: dict, maskmem_features: torch.Tensor, maskmem_pos_enc: list[torch.Tensor]) -> dict:
    return {
        "maskmem_features": maskmem_features.detach().contiguous().clone(),
        "maskmem_pos_enc": [p.detach().contiguous().clone() for p in maskmem_pos_enc],
        "obj_ptr": out["obj_ptr"].detach().contiguous().clone(),
    }


def _build_step_output_dict_s0(tr: TrackObj) -> dict:
    cond = {tr.cond_anchor[0]: tr.cond_anchor[1]} if tr.cond_anchor is not None else {}
    return {"cond_frame_outputs": cond, "non_cond_frame_outputs": tr.fifo_slots}


def _build_step_output_dict_m1(tr: TrackObj, cur_t: int) -> dict:
    """Exact chronological dict matching sam2_base.py: recent 6 clean slots mapped contiguously to t-m..t-1."""
    cond = {tr.cond_anchor[0]: tr.cond_anchor[1]} if tr.cond_anchor is not None else {}
    non_cond = {}
    slots = tr.reliable_slots[-6:]
    m = len(slots)
    for k, (_, entry) in enumerate(slots):
        alias_t = cur_t - (m - k)
        non_cond[alias_t] = entry
    return {"cond_frame_outputs": cond, "non_cond_frame_outputs": non_cond}


def _batched_propagate_tracks(
    sam,
    tracks: dict[int, TrackObj],
    live_tids: list[int],
    vision_feats: list[torch.Tensor],
    vision_pos_embeds: list[torch.Tensor],
    feat_sizes: list[tuple[int, int]],
    cur_t: int,
    use_m1: bool,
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
        if use_m1:
            m = len(tr.reliable_slots[-6:])
            sig = ("m1", tr.cond_anchor is not None, m)
        else:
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
                step_d = _build_step_output_dict_m1(tracks[tid], cur_t) if use_m1 else _build_step_output_dict_s0(tracks[tid])
                results[tid] = sam.track_step(
                    frame_idx=cur_t,
                    is_init_cond_frame=False,
                    current_vision_feats=vision_feats,
                    current_vision_pos_embeds=vision_pos_embeds,
                    feat_sizes=feat_sizes,
                    point_inputs=None,
                    mask_inputs=None,
                    output_dict=step_d,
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

            if use_m1:
                m = sig[2]
                recent_lists = [tr.reliable_slots[-6:] for tr in batch_tr]
                for k in range(m):
                    t_rel = m - k
                    m_feats = torch.cat([sl[k][1]["maskmem_features"] for sl in recent_lists], dim=0).to(device, non_blocking=True)
                    m_pos = torch.cat([sl[k][1]["maskmem_pos_enc"][-1] for sl in recent_lists], dim=0).to(device)
                    to_cat_mem.append(m_feats.flatten(2).permute(2, 0, 1))
                    to_cat_pos.append(m_pos.flatten(2).permute(2, 0, 1) + sam.maskmem_tpos_enc[t_rel - 1])
                for td in range(1, min(m + 1, max_ptrs)):
                    k = m - td
                    p_vec = torch.cat([sl[k][1]["obj_ptr"] for sl in recent_lists], dim=0).unsqueeze(0)
                    ptrs_list.append(p_vec)
                    pos_list.append(torch.full((1, B), float(td), device=device, dtype=torch.float32))
            else:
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


def _prune_fifo_s0(tr: TrackObj, cur_t: int) -> None:
    keep_min = cur_t - 15
    mem_min = cur_t - 6
    cond_t = tr.cond_anchor[0] if tr.cond_anchor is not None else -1
    for f in [k for k in tr.fifo_slots if k < keep_min or k == cond_t]:
        tr.fifo_slots.pop(f, None)
    for f, entry in list(tr.fifo_slots.items()):
        if f < mem_min and "maskmem_features" in entry:
            tr.fifo_slots[f] = {"obj_ptr": entry["obj_ptr"]}


def _add_clean_slot_chrono(tr: TrackObj, t: int, entry: dict, max_slots: int = 6) -> None:
    """Fix 2: Retain strictly the 6 MOST RECENT clean RELIABLE frames in chronological order."""
    tr.reliable_slots.append((int(t), entry))
    if len(tr.reliable_slots) > max_slots:
        tr.reliable_slots = tr.reliable_slots[-max_slots:]


@dataclass
class BufferedFrame:
    t: int
    img_wh: tuple[int, int]
    dets: np.ndarray
    records: dict[int, dict] = field(default_factory=dict)


@dataclass
class ActiveIsland:
    tracks_at_pre: dict[int, dict]
    t_pre: int
    t_start: int
    tids: set[int]
    min_nu: dict[int, float] = field(default_factory=dict)
    lost_in_island: set[int] = field(default_factory=set)
    post_newborns: set[int] = field(default_factory=set)


def resolve_bijective_island_actions(
    pre_surviving: list[int],
    pre_lost: list[int],
    post_newborns: list[int],
    s_swap: np.ndarray | None,
    s_stitch: np.ndarray | None,
    delta_swap: float,
    tau_stitch: float,
) -> tuple[dict[int, int], dict[int, str], list[dict]]:
    """Amendment 1: Closed-bijection swaps within pre_surviving + disjoint 1-to-1 pre_lost -> post_newborns stitches."""
    actions: dict[int, int] = {}
    action_types: dict[int, str] = {}
    commit_details: list[dict] = []

    if len(pre_surviving) >= 2 and s_swap is not None:
        ks = len(pre_surviving)
        assert s_swap.shape == (ks, ks), f"s_swap shape mismatch: {s_swap.shape} vs ({ks},{ks})"
        idx_map = {tid: i for i, tid in enumerate(pre_surviving)}
        r_s, c_s = linear_sum_assignment(-s_swap)
        perm = {pre_surviving[r]: pre_surviving[c] for r, c in zip(r_s, c_s)}
        seen: set[int] = set()
        for start in pre_surviving:
            if start in seen:
                continue
            cyc: list[int] = []
            cur = start
            while cur not in seen:
                seen.add(cur)
                cyc.append(cur)
                cur = perm[cur]
            if len(cyc) <= 1:
                continue
            margins = [
                float(s_swap[idx_map[u], idx_map[perm[u]]] - s_swap[idx_map[u], idx_map[u]])
                for u in cyc
            ]
            avg_margin = float(sum(margins) / len(cyc))
            if avg_margin >= delta_swap:
                for u, m_u in zip(cyc, margins):
                    v = perm[u]
                    actions[u] = v
                    action_types[u] = "swap"
                    commit_details.append({
                        "type": "swap",
                        "pre": u,
                        "post": v,
                        "score": round(float(s_swap[idx_map[u], idx_map[v]]), 4),
                        "margin": round(m_u, 4),
                        "cycle_avg_margin": round(avg_margin, 4),
                        "cycle_len": len(cyc),
                    })

    swap_keys = {k for k, at in action_types.items() if at == "swap"}
    swap_vals = {actions[k] for k in swap_keys}
    assert swap_keys == swap_vals and swap_keys.issubset(set(pre_surviving)), (
        f"Non-bijective swap rejected: keys={swap_keys}, vals={swap_vals}"
    )

    if pre_lost and post_newborns and s_stitch is not None:
        assert s_stitch.shape == (len(pre_lost), len(post_newborns))
        r_t, c_t = linear_sum_assignment(-s_stitch)
        for r, c in zip(r_t, c_t):
            ti, tj = pre_lost[r], post_newborns[c]
            sc = float(s_stitch[r, c])
            if sc >= tau_stitch:
                assert ti not in actions and tj not in actions and tj not in actions.values()
                actions[ti] = tj
                action_types[ti] = "stitch"
                commit_details.append({
                    "type": "stitch",
                    "pre_lost": ti,
                    "post_newborn": tj,
                    "score": round(sc, 4),
                })

    return actions, action_types, commit_details


def _run_generalized_island(
    models: EngineModels,
    island: ActiveIsland,
    t_post: int,
    backbone_buf: dict[int, tuple],
    post_records: dict[int, dict],
    post_tracks: dict[int, TrackObj],
    img_wh: tuple[int, int],
    cfg: ArmConfig,
) -> tuple[dict[int, int], dict[int, str], dict[int, dict[int, np.ndarray]], dict]:
    """Amendment 1: Partitioned closed-bijection swaps in pre_surviving + 1-to-1 LOST->newborn stitches."""
    t_pre = island.t_pre
    pre_tids = sorted(island.tracks_at_pre.keys())
    pre_surviving = [
        tid for tid in pre_tids
        if tid in post_records and tid in post_tracks and post_tracks[tid].state != "LOST"
    ]
    surv_set = set(pre_surviving)
    pre_lost = [tid for tid in pre_tids if tid not in surv_set]
    pre_set = set(pre_tids)
    post_newborns = [
        tid for tid in sorted(island.post_newborns)
        if tid not in pre_set
        and tid in post_records
        and tid in post_tracks
        and post_tracks[tid].state != "LOST"
        and post_tracks[tid].birth_t >= t_pre
    ]
    post_tids = pre_surviving + post_newborns
    if len(pre_tids) == 0 or len(post_tids) == 0:
        return {}, {}, {}, {"skipped": True, "reason": "empty_endpoints"}

    can_swap = len(pre_surviving) >= 2
    can_stitch = bool(pre_lost and post_newborns)
    if not (can_swap or can_stitch):
        return {}, {}, {}, {"skipped": True, "reason": f"trivial_K=(surv={len(pre_surviving)},lost={len(pre_lost)},new={len(post_newborns)})"}
    if len(pre_tids) > 8 or len(post_tids) > 8:
        return {}, {}, {}, {"skipped": True, "reason": f"too_large=({len(pre_tids)},{len(post_tids)})"}

    C_k = len(post_tids)
    sam = models.sam

    bwd_dicts = {tid: {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}} for tid in post_tids}
    bwd_boxes: dict[int, dict[int, np.ndarray]] = {tid: {} for tid in post_tids}
    bwd_masks_at_pre: dict[int, torch.Tensor | None] = {tid: None for tid in post_tids}

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        vf, vp, fs = backbone_buf[t_post]
        hr_list, out_list = [], []
        for tid in post_tids:
            pt = _box_to_point_inputs(post_records[tid]["modal_box"], img_wh, models.device)
            out = sam.track_step(
                frame_idx=t_post,
                is_init_cond_frame=True,
                current_vision_feats=vf,
                current_vision_pos_embeds=vp,
                feat_sizes=fs,
                point_inputs=pt,
                mask_inputs=None,
                output_dict=bwd_dicts[tid],
                num_frames=t_post + 1,
                track_in_reverse=True,
                run_mem_encoder=False,
                prev_sam_mask_logits=None,
            )
            out_list.append(out)
            hr_list.append(out["pred_masks_high_res"])
        hr_stack = sam._apply_non_overlapping_constraints(torch.cat(hr_list, dim=0))
        sc_stack = torch.cat([o["object_score_logits"] for o in out_list], dim=0)
        mf_b, mp_b = sam._encode_new_memory(
            current_vision_feats=[vf[-1].expand(-1, C_k, -1)],
            feat_sizes=fs[-1:],
            pred_masks_high_res=hr_stack,
            object_score_logits=sc_stack,
            is_mask_from_pts=True,
        )
        for idx, tid in enumerate(post_tids):
            bwd_dicts[tid]["cond_frame_outputs"][t_post] = _pack_mem_entry(
                out_list[idx], mf_b[idx : idx + 1], [p[idx : idx + 1] for p in mp_b]
            )
            bwd_boxes[tid][t_post] = post_records[tid]["modal_box"]

        # Backward loop t_post - 1 down to t_pre
        for f in range(t_post - 1, t_pre - 1, -1):
            if f not in backbone_buf:
                break
            vf, vp, fs = backbone_buf[f]
            lr_list, hr_list, out_list = [], [], []
            for tid in post_tids:
                out = sam.track_step(
                    frame_idx=f,
                    is_init_cond_frame=False,
                    current_vision_feats=vf,
                    current_vision_pos_embeds=vp,
                    feat_sizes=fs,
                    point_inputs=None,
                    mask_inputs=None,
                    output_dict=bwd_dicts[tid],
                    num_frames=t_post + 1,
                    track_in_reverse=True,
                    run_mem_encoder=False,
                    prev_sam_mask_logits=None,
                )
                out_list.append(out)
                lr_list.append(out["pred_masks"])
                hr_list.append(out["pred_masks_high_res"])
            lr_stack = torch.cat(lr_list, dim=0)[:, 0]
            winner = torch.argmax(lr_stack, dim=0)
            hr_stack = sam._apply_non_overlapping_constraints(torch.cat(hr_list, dim=0))
            sc_stack = torch.cat([o["object_score_logits"] for o in out_list], dim=0)
            mf_b, mp_b = sam._encode_new_memory(
                current_vision_feats=[vf[-1].expand(-1, C_k, -1)],
                feat_sizes=fs[-1:],
                pred_masks_high_res=hr_stack,
                object_score_logits=sc_stack,
                is_mask_from_pts=False,
            )
            for idx, tid in enumerate(post_tids):
                m_excl = (lr_stack[idx] > 0) & (winner == idx)
                ell = float(out_list[idx]["object_score_logits"].item())
                box_f = _mask_to_box_orig(m_excl, img_wh)
                if box_f is not None and ell > 0:
                    bwd_boxes[tid][f] = box_f
                if f == t_pre:
                    bwd_masks_at_pre[tid] = m_excl
                if ell > cfg.tau_ell_clean and int(m_excl.sum().item()) >= 20:
                    bwd_dicts[tid]["non_cond_frame_outputs"][f] = _pack_mem_entry(
                        out_list[idx], mf_b[idx : idx + 1], [p[idx : idx + 1] for p in mp_b]
                    )
                for ok in [k for k in bwd_dicts[tid]["non_cond_frame_outputs"] if k > f + 7]:
                    bwd_dicts[tid]["non_cond_frame_outputs"].pop(ok, None)

    dt = max(1, t_post - t_pre)

    def _pair_score(ti: int, tj: int) -> float:
        pre_info = island.tracks_at_pre[ti]
        m_pre = pre_info["mask_256"].to(models.device)
        m_pre_area = max(1.0, float(m_pre.sum().item()))
        pred_box_at_post = pre_info["motion"].predict_at(t_post, img_wh)
        diag_norm = max(20.0, float(np.hypot(pre_info["box"][2] - pre_info["box"][0], pre_info["box"][3] - pre_info["box"][1])))
        dino_pre = pre_info["dino"]

        w_fwd = float(np.clip(island.min_nu.get(ti, 0.25), 0.05, 0.60)) if ti == tj else 0.0
        mb = bwd_masks_at_pre[tj]
        if mb is not None and int(mb.sum().item()) >= 12:
            inter = float((m_pre & mb).sum().item())
            b_ji = inter / (m_pre_area + float(mb.sum().item()) - inter + 1e-6)
        else:
            bj = bwd_boxes[tj].get(t_pre)
            b_ji = _single_iou(pre_info["box"], bj) if bj is not None else 0.0

        dino_post = post_records[tj].get("dino")
        a_ij = float(np.clip(np.dot(dino_pre, dino_post), 0.0, 1.0)) if (dino_pre is not None and dino_post is not None) else 0.5

        post_box = post_records[tj]["modal_box"]
        kin_iou = _single_iou(pred_box_at_post, post_box)
        pcx, pcy = 0.5 * (pred_box_at_post[0] + pred_box_at_post[2]), 0.5 * (pred_box_at_post[1] + pred_box_at_post[3])
        qcx, qcy = 0.5 * (post_box[0] + post_box[2]), 0.5 * (post_box[1] + post_box[3])
        dist = float(np.hypot(pcx - qcx, pcy - qcy))
        m_ij = 0.6 * kin_iou + 0.4 * float(np.exp(-dist / max(diag_norm * (0.4 + 0.05 * dt), 20.0)))
        return cfg.alpha_f * w_fwd + cfg.alpha_b * b_ji + cfg.alpha_a * a_ij + cfg.alpha_m * m_ij

    s_swap = None
    if can_swap:
        s_swap = np.array([[_pair_score(ti, tj) for tj in pre_surviving] for ti in pre_surviving], dtype=np.float32)

    s_stitch = None
    if can_stitch:
        s_stitch = np.array([[_pair_score(ti, tj) for tj in post_newborns] for ti in pre_lost], dtype=np.float32)

    actions, action_types, commit_details = resolve_bijective_island_actions(
        pre_surviving=pre_surviving,
        pre_lost=pre_lost,
        post_newborns=post_newborns,
        s_swap=s_swap,
        s_stitch=s_stitch,
        delta_swap=cfg.delta_swap,
        tau_stitch=cfg.tau_stitch,
    )

    diag = {
        "t_pre": t_pre,
        "t_post": t_post,
        "pre_tids": pre_tids,
        "post_tids": post_tids,
        "pre_surviving": pre_surviving,
        "pre_lost": pre_lost,
        "post_newborns": post_newborns,
        "committed": bool(actions),
        "actions": commit_details,
        "opt_sum": round(float(sum(d["score"] for d in commit_details)), 4),
    }
    return actions, action_types, bwd_boxes, diag


def run_sequence(
    models: EngineModels,
    split: str,
    seq: str,
    cfg: ArmConfig,
    max_frames: int | None = None,
    collect_amodal_samples: bool = False,
) -> dict:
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

    backbone_buf: dict[int, tuple] = {}
    dino_buf: dict[int, torch.Tensor] = {}
    rgb_buf: dict[int, torch.Tensor] = {}
    frame_buf: deque[BufferedFrame] = deque()
    active_islands: list[ActiveIsland] = []
    history_masks: dict[int, dict[int, torch.Tensor]] = {}

    emitted_rows: list[tuple] = []
    island_logs: list[dict] = []
    amodal_samples = {"frames": [], "features": [], "modal_boxes": [], "img_wh": []}
    telemetry = {
        "quarantined_writes": 0,
        "clean_writes": 0,
        "coi_suppressions": 0,
        "persistent_sam2_recoveries": 0,
        "lost_reid_recoveries": 0,
        "births": 0,
        "islands_opened": 0,
        "islands_evaluated": 0,
        "islands_swapped": 0,
        "islands_stitched": 0,
        "m2_deleted_surviving_tracks": 0,
        "non_finite_events": 0,
        "max_lookahead_verified": 0,
    }

    def finalize_box(rec: dict, img_wh: tuple[int, int]) -> np.ndarray:
        modal = rec["modal_box"]
        if cfg.use_amodal_mlp and models.amodal_mlp is not None:
            feat = build_amodal_feature(
                modal_box=modal,
                det_box=rec["det_box"],
                det_conf=rec["det_conf"],
                nu_i=rec["nu"],
                ell_i=rec["ell"],
                miou_i=rec["miou"],
                roll_wh=(rec["roll_w"], rec["roll_h"]),
                nbr_box=rec["nbr_box"],
                img_wh=img_wh,
            )
            with torch.inference_mode():
                x_t = torch.from_numpy(feat).unsqueeze(0).to(device)
                delta = models.amodal_mlp(x_t).squeeze(0).detach().cpu().numpy()
            return apply_amodal_delta(modal, delta, rec["nu"], rec["miou"], img_wh)
        if cfg.use_rule_ctrl:
            det = rec["det_box"]
            if det is not None and rec["det_conf"] >= 0.30:
                mh = max(1.0, float(modal[3] - modal[1]))
                if rec["nu"] < cfg.tau_amodal_nu or mh < 0.85 * rec["roll_h"]:
                    m_area = max(1.0, float((modal[2] - modal[0]) * mh))
                    dh = max(1.0, float(det[3] - det[1]))
                    d_area = float((det[2] - det[0]) * dh)
                    ix1, iy1 = max(modal[0], det[0]), max(modal[1], det[1])
                    ix2, iy2 = min(modal[2], det[2]), min(modal[3], det[3])
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    if d_area > 1.05 * m_area and dh <= 1.35 * max(rec["roll_h"], mh) and (inter / m_area >= 0.50 or _single_iou(modal, det) >= 0.35):
                        return det.copy()
        return modal

    def emit_buffered(bf: BufferedFrame, cur_stream_t: int) -> None:
        if cfg.use_m2:
            telemetry["max_lookahead_verified"] = max(telemetry["max_lookahead_verified"], cur_stream_t - bf.t)
            if cur_stream_t - bf.t > cfg.w_max:
                raise RuntimeError(f"Causality violation: emit t={bf.t} at stream t={cur_stream_t} > w_max={cfg.w_max}")
        for tid in sorted(bf.records):
            rec = bf.records[tid]
            if not rec.get("emit", True):
                continue
            box = finalize_box(rec, bf.img_wh)
            x1, y1, x2, y2 = map(float, box)
            w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
            emitted_rows.append((bf.t, tid, x1, y1, w, h, rec["score"]))
            if collect_amodal_samples:
                feat = build_amodal_feature(
                    modal_box=rec["modal_box"],
                    det_box=rec["det_box"],
                    det_conf=rec["det_conf"],
                    nu_i=rec["nu"],
                    ell_i=rec["ell"],
                    miou_i=rec["miou"],
                    roll_wh=(rec["roll_w"], rec["roll_h"]),
                    nbr_box=rec["nbr_box"],
                    img_wh=bf.img_wh,
                )
                amodal_samples["frames"].append(bf.t)
                amodal_samples["features"].append(feat)
                amodal_samples["modal_boxes"].append(rec["modal_box"].copy())
                amodal_samples["img_wh"].append([bf.img_wh[0], bf.img_wh[1]])

    for idx_0 in range(total_frames):
        t = idx_0 + 1
        bgr = cv2.imread(str(img_files[idx_0]))
        if bgr is None:
            raise RuntimeError(f"Failed to read {img_files[idx_0]}")
        H_orig, W_orig = bgr.shape[:2]
        img_wh = (W_orig, H_orig)
        dets_all = det_reader.get(t, img_wh)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            img_norm, rgb_f = models.preprocess_bgr(bgr)
            backbone_out = sam.forward_image(img_norm)
            _, vision_feats, vision_pos_embeds, feat_sizes = sam._prepare_backbone_features(backbone_out)
            del backbone_out

        if not torch.isfinite(vision_feats[-1]).all():
            telemetry["non_finite_events"] += 1
            raise RuntimeError(f"Non-finite backbone feature at {seq} frame {t}")

        if cfg.use_m2:
            backbone_buf[t] = (vision_feats, vision_pos_embeds, feat_sizes)
            rgb_buf[t] = rgb_f

        # ------------------------------------------------------------------
        # 1. FIX 1 PERSISTENT PROPAGATION: EVERY non-TERMINATED track
        # (RELIABLE, CONTESTED_OCCLUDED, AND LOST <= T_lost) stays in batch!
        # ------------------------------------------------------------------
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
                use_m1=cfg.use_m1,
                num_frames=causal_num_frames,
            )

        # 2. Pixel arbitration STRICTLY among non-LOST tracks + CoI & raw masks for all
        non_lost_tids = [tid for tid in live_tids if tracks[tid].state != "LOST"]
        lost_tids_prev = [tid for tid in live_tids if tracks[tid].state == "LOST"]
        raw_masks: dict[int, torch.Tensor] = {}
        excl_masks: dict[int, torch.Tensor] = {}
        prop_boxes: dict[int, np.ndarray] = {}

        if live_tids:
            lr_all = torch.cat([prop_outs[tid]["pred_masks"] for tid in live_tids], dim=0)[:, 0]
            raw_bool_all = lr_all > 0
            for i, tid in enumerate(live_tids):
                tr = tracks[tid]
                raw_masks[tid] = raw_bool_all[i]
                tr.cur_ell = float(prop_outs[tid]["object_score_logits"].item())
                tr.coi_suppressed = False
                if tid in lost_tids_prev:
                    # Save SAM2 persistent prop box for LOST track matching, do NOT participate in winner steal
                    excl_masks[tid] = raw_bool_all[i]
                    mbox_l = _mask_to_box_orig(raw_bool_all[i], img_wh)
                    if mbox_l is not None:
                        prop_boxes[tid] = mbox_l
                    tr.last_modal_box = None
                    tr.cur_nu = 0.0
                    tr.cur_miou = 0.0
                    tr.cur_smot = 0.0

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
                excl_masks[tid] = ex_i
                r_cnt = max(float(raw_areas[i]), 1.0)
                ex_cnt = float(ex_i.sum().item())
                tr.cur_nu = ex_cnt / r_cnt if raw_areas[i] > 0 else 0.0
                tr.cur_miou = float(miou_mat[i].max()) if K_act > 1 else 0.0
                use_m = raw_act[i] if (not cfg.use_m1 or tr.cur_nu < 0.45) else ex_i
                mbox = _mask_to_box_orig(use_m, img_wh)
                mbox_raw = _mask_to_box_orig(raw_act[i], img_wh)
                if mbox is None and raw_areas[i] >= 16:
                    mbox = mbox_raw
                tr.last_modal_box = mbox
                track_box = mbox_raw if mbox_raw is not None else mbox
                if track_box is not None:
                    prop_boxes[tid] = track_box
                    pred_b = tr.motion.predict_at(t, img_wh)
                    tr.cur_smot = _single_iou(track_box, pred_b)
                else:
                    tr.cur_smot = 0.0

        # 3. Two-stage Hungarian matching: non-LOST active first, then LOST persistent SAM2 + DINOv2 re-lock!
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
            m_tensors = torch.stack(
                [(excl_masks[tid] if (cfg.use_m1 and int(excl_masks[tid].sum().item()) >= 16) else raw_masks[tid]) for tid in cand_tids],
                dim=0,
            )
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

        # Priority Hungarian matching: RELIABLE tracks first (prevents contested zombie ping-ponging!)
        rel_tids = [tid for tid in non_lost_tids if tracks[tid].state == "RELIABLE" and tracks[tid].unmatched_det_frames == 0]
        con_tids = [tid for tid in non_lost_tids if tid not in set(rel_tids)]
        match_stage(rel_tids, dets_hi, matched_hi_dets)
        rem_hi_idx = [i for i in range(len(dets_hi)) if i not in matched_hi_dets]
        if con_tids and rem_hi_idx:
            # Map back to original dets_hi indices
            sub_dets = dets_hi[rem_hi_idx]
            sub_used: set[int] = set()
            match_stage(con_tids, sub_dets, sub_used)
            for sc in sub_used:
                matched_hi_dets.add(rem_hi_idx[sc])
        rem_active = [tid for tid in non_lost_tids if tid not in matched_tids]
        match_stage(rem_active, dets_lo, None)

        # Update unmatched_det_frames for non_lost
        for tid in non_lost_tids:
            if tracks[tid].matched_det_box is not None:
                tracks[tid].unmatched_det_frames = 0
            else:
                tracks[tid].unmatched_det_frames += 1

        unmatched_hi_idx = [i for i in range(len(dets_hi)) if i not in matched_hi_dets]
        unmatched_hi = dets_hi[unmatched_hi_idx] if unmatched_hi_idx else np.zeros((0, 5), dtype=np.float32)

        valid_occ = [
            (excl_masks[tid] if cfg.use_m1 else raw_masks[tid])
            for tid in non_lost_tids
            if tracks[tid].last_modal_box is not None and tracks[tid].unmatched_det_frames <= 2
        ]
        union_occ = torch.any(torch.stack(valid_occ, dim=0), dim=0) if valid_occ else None

        # Stage 3b: Persistent SAM 2.1 propagation re-lock AND/OR Clean-Anchor DINOv2 Re-ID for LOST tracks
        recovered_lost_tids: set[int] = set()
        reid_recovered_dets: set[int] = set()
        if lost_tids_prev and len(unmatched_hi) > 0:
            # 1) SAM2 persistent propagated mask affinity
            t_boxes_l = np.stack([prop_boxes.get(tid, tracks[tid].motion.predict_at(t, img_wh)) for tid in lost_tids_prev], axis=0)
            b_iou_l = _box_iou_np(t_boxes_l, unmatched_hi[:, :4])
            m_tensors_l = torch.stack([raw_masks[tid] for tid in lost_tids_prev], dim=0)
            mb_iou_l, _ = _integral_mask_overlap(m_tensors_l, unmatched_hi[:, :4], img_wh)
            sam2_sim = np.maximum(0.5 * mb_iou_l + 0.5 * b_iou_l, 0.85 * b_iou_l)
            # Zero out sam2_sim where track's mask vanished and motion distance is too large
            for li, tid in enumerate(lost_tids_prev):
                tr = tracks[tid]
                if tr.cur_ell <= 0.0 and tid not in prop_boxes:
                    sam2_sim[li, :] = 0.0

            # Tier 1: Persistent SAM 2.1 propagation matching FIRST (instance-faithful across uniform crowds)
            sam2_pairs = []
            used_l_rows, used_d_cols = set(), set()
            ri1, ci1 = linear_sum_assignment(-sam2_sim)
            for r, c in zip(ri1, ci1):
                if sam2_sim[r, c] >= 0.28:
                    sam2_pairs.append((r, c, True))
                    used_l_rows.add(r)
                    used_d_cols.add(c)

            # Tier 2: Clean-Anchor DINOv2 backup ONLY for remaining unmatched LOST tracks & truly unoccupied dets
            rem_rows = [r for r in range(len(lost_tids_prev)) if r not in used_l_rows]
            act_boxes_reid = (
                np.stack([tracks[tid].last_modal_box for tid in non_lost_tids if tracks[tid].last_modal_box is not None], axis=0)
                if any(tracks[tid].last_modal_box is not None for tid in non_lost_tids)
                else np.zeros((0, 4), dtype=np.float32)
            )
            rem_cols = []
            for c in range(len(unmatched_hi)):
                if c in used_d_cols:
                    continue
                if len(act_boxes_reid) > 0 and _box_iou_np(unmatched_hi[c : c + 1, :4], act_boxes_reid).max() >= 0.45:
                    continue
                rem_cols.append(c)
            if cfg.use_m1 and models.dino is not None and rem_rows and rem_cols:
                if t not in dino_buf:
                    dino_buf[t] = models.extract_dino_grid(rgb_f)
                dgrid = dino_buf[t]
                det_feats = {
                    di: models.pool_mask_feature(dgrid, box_orig=unmatched_hi[di, :4], img_wh=img_wh, occ_mask_256=union_occ)
                    for di in rem_cols
                }
                sub_mat = np.full((len(rem_rows), len(rem_cols)), -1.0, dtype=np.float32)
                for ii, li in enumerate(rem_rows):
                    tr = tracks[lost_tids_prev[li]]
                    if tr.dino_anchor is None:
                        continue
                    pred_b = tr.motion.predict_at(t, img_wh)
                    pcx, pcy = 0.5 * (pred_b[0] + pred_b[2]), 0.5 * (pred_b[1] + pred_b[3])
                    gap = max(1, t - tr.motion.last_t)
                    max_dist = tr.roll_w * 2.0 + 22.0 * gap
                    for jj, di in enumerate(rem_cols):
                        db = unmatched_hi[di, :4]
                        dcx, dcy = 0.5 * (db[0] + db[2]), 0.5 * (db[1] + db[3])
                        dist = float(np.hypot(dcx - pcx, dcy - pcy))
                        df = det_feats.get(di)
                        if dist <= max_dist and df is not None:
                            cos_a = float(np.clip(np.dot(tr.dino_anchor, df), 0.0, 1.0))
                            m_sc = float(np.exp(-dist / max(tr.roll_w * 1.6, 25.0)))
                            sub_mat[ii, jj] = 0.65 * cos_a + 0.35 * m_sc
                ri2, ci2 = linear_sum_assignment(-sub_mat)
                for r2, c2 in zip(ri2, ci2):
                    if sub_mat[r2, c2] >= cfg.tau_reid:
                        sam2_pairs.append((rem_rows[r2], rem_cols[c2], False))

            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for r, c, used_sam2_only in sam2_pairs:
                    tid = lost_tids_prev[r]
                    tr = tracks[tid]
                    db = unmatched_hi[c, :4].copy()
                    if used_sam2_only:
                        telemetry["persistent_sam2_recoveries"] += 1
                    else:
                        telemetry["lost_reid_recoveries"] += 1
                    # Refresh mask cleanly from matched detection box (keeping SAM2 anchor)
                    pt = _box_to_point_inputs(db, img_wh, device)
                    out = sam.track_step(
                        frame_idx=t,
                        is_init_cond_frame=True,
                        current_vision_feats=vision_feats,
                        current_vision_pos_embeds=vision_pos_embeds,
                        feat_sizes=feat_sizes,
                        point_inputs=pt,
                        mask_inputs=None,
                        output_dict=_build_step_output_dict_m1(tr, t) if cfg.use_m1 else _build_step_output_dict_s0(tr),
                        num_frames=causal_num_frames,
                        track_in_reverse=False,
                        run_mem_encoder=False,
                        prev_sam_mask_logits=None,
                    )
                    prop_outs[tid] = out
                    rmask = out["pred_masks"][0, 0] > 0
                    raw_masks[tid] = rmask
                    exmask = rmask & (~union_occ if union_occ is not None else torch.ones_like(rmask))
                    excl_masks[tid] = exmask
                    tmp_mb = _mask_to_box_orig(exmask if cfg.use_m1 else rmask, img_wh)
                    tr.last_modal_box = tmp_mb if tmp_mb is not None else db.copy()
                    tr.matched_det_box = db
                    tr.matched_det_conf = float(unmatched_hi[c, 4])
                    tr.last_score = float(unmatched_hi[c, 4])
                    tr.cur_ell = float(out["object_score_logits"].item())
                    tr.cur_nu = float(exmask.sum().item()) / max(float(rmask.sum().item()), 1.0)
                    tr.cur_miou = 0.0
                    tr.lost_frames = 0
                    tr.unmatched_det_frames = 0
                    tr.state = "RELIABLE"
                    tr.motion.update(tr.last_modal_box, t, clean=True)
                    recovered_lost_tids.add(tid)
                    reid_recovered_dets.add(c)
                    if union_occ is None:
                        union_occ = exmask if cfg.use_m1 else rmask
                    else:
                        union_occ = union_occ | (exmask if cfg.use_m1 else rmask)

        # 4. Spawn truly new tracks for remaining unmatched high-conf detections
        newborn_tids: list[int] = []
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
                    empty_dict = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
                    out = sam.track_step(
                        frame_idx=t,
                        is_init_cond_frame=True,
                        current_vision_feats=vision_feats,
                        current_vision_pos_embeds=vision_pos_embeds,
                        feat_sizes=feat_sizes,
                        point_inputs=pt,
                        mask_inputs=None,
                        output_dict=empty_dict,
                        num_frames=causal_num_frames,
                        track_in_reverse=False,
                        run_mem_encoder=False,
                        prev_sam_mask_logits=None,
                    )
                    rmask = out["pred_masks"][0, 0] > 0
                    exmask = rmask & (~union_occ if union_occ is not None else torch.ones_like(rmask))
                    tmp_mb = _mask_to_box_orig(exmask if cfg.use_m1 else rmask, img_wh)
                    mbox = tmp_mb if tmp_mb is not None else db.copy()
                    tr = TrackObj(
                        tid=tid,
                        birth_t=t,
                        motion=MotionState(mbox, t),
                        roll_w=float(mbox[2] - mbox[0]),
                        roll_h=float(mbox[3] - mbox[1]),
                        roll_area=max(1.0, float(exmask.sum().item())),
                        last_clean_t=t,
                        last_anchor_t=t,
                        last_modal_box=mbox,
                        last_score=float(unmatched_hi[di, 4]),
                        matched_det_box=db.copy(),
                        matched_det_conf=float(unmatched_hi[di, 4]),
                        cur_ell=float(out["object_score_logits"].item()),
                        cur_nu=1.0,
                        cur_miou=0.0,
                        cur_smot=1.0,
                    )
                    mf, mp = sam._encode_new_memory(
                        current_vision_feats=vision_feats,
                        feat_sizes=feat_sizes,
                        pred_masks_high_res=out["pred_masks_high_res"],
                        object_score_logits=out["object_score_logits"],
                        is_mask_from_pts=True,
                    )
                    tr.cond_anchor = (t, _pack_mem_entry(out, mf, mp))
                    if models.dino is not None and cfg.use_m1:
                        if t not in dino_buf:
                            dino_buf[t] = models.extract_dino_grid(rgb_f)
                        tr.dino_anchor = models.pool_mask_feature(dino_buf[t], mask_256=exmask, box_orig=mbox, img_wh=img_wh)
                tracks[tid] = tr
                prop_outs[tid] = out
                raw_masks[tid] = rmask
                excl_masks[tid] = exmask
                newborn_tids.append(tid)
                telemetry["births"] += 1
                union_occ = exmask if union_occ is None else (union_occ | exmask)

        # 5. CoI Overlap Guard, Quality Reconstruction, Lifecycle State Updates, & Memory Writes
        # CoI Guard (M1): suppress & quarantine true duplicate mask collapses (Union IoU > 0.75 & >=1 unmatched)
        if cfg.use_m1:
            check_coi = [tid for tid in non_lost_tids if tracks[tid].last_modal_box is not None and tid in raw_masks]
            if len(check_coi) > 1:
                for ii in range(len(check_coi)):
                    ti = check_coi[ii]
                    for jj in range(ii + 1, len(check_coi)):
                        tj = check_coi[jj]
                        if tracks[ti].matched_det_box is not None and tracks[tj].matched_det_box is not None:
                            continue  # Distinct dancers with independent YOLOX matches are NOT duplicate collapses
                        mi, mj = raw_masks[ti], raw_masks[tj]
                        inter = float((mi & mj).sum().item())
                        if inter == 0:
                            continue
                        union_ij = max(1.0, float((mi | mj).sum().item()))
                        if inter / union_ij > cfg.coi_miou:
                            if tracks[ti].matched_det_box is not None and tracks[tj].matched_det_box is None:
                                loser = tj
                            elif tracks[tj].matched_det_box is not None and tracks[ti].matched_det_box is None:
                                loser = ti
                            else:
                                loser = ti if tracks[ti].cur_ell < tracks[tj].cur_ell else tj
                            tracks[loser].coi_suppressed = True
                            telemetry["coi_suppressions"] += 1

        # Increment lost_frames ONLY for LOST tracks not recovered this frame
        for tid in lost_tids_prev:
            if tid not in recovered_lost_tids:
                tr = tracks[tid]
                tr.lost_frames += 1
                if tr.lost_frames > cfg.t_lost:
                    tr.state = "TERMINATED"

        to_encode_s0 = []
        to_encode_m1 = []
        for tid in non_lost_tids + list(recovered_lost_tids):
            tr = tracks[tid]
            has_mask = tr.last_modal_box is not None and tr.cur_ell > 0.0

            # Quality Reconstruction: if cleanly matched to high-conf det yet SAM2 mask collapsed
            if tid not in recovered_lost_tids and tr.matched_det_box is not None and tr.matched_det_conf >= cfg.tau_det:
                m_det_iou = _single_iou(tr.last_modal_box, tr.matched_det_box) if tr.last_modal_box is not None else 0.0
                if (not has_mask) or (cfg.use_m1 and m_det_iou < 0.25 and tr.cur_miou < cfg.tau_occ):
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
                            output_dict=_build_step_output_dict_m1(tr, t) if cfg.use_m1 else _build_step_output_dict_s0(tr),
                            num_frames=causal_num_frames,
                            track_in_reverse=False,
                            run_mem_encoder=False,
                            prev_sam_mask_logits=None,
                        )
                        prop_outs[tid] = qr_out
                        rm = qr_out["pred_masks"][0, 0] > 0
                        raw_masks[tid] = rm
                        excl_masks[tid] = rm & (~union_occ if union_occ is not None else torch.ones_like(rm))
                        tr.cur_ell = float(qr_out["object_score_logits"].item())
                        use_qm = excl_masks[tid] if cfg.use_m1 else rm
                        tmp_qb = _mask_to_box_orig(use_qm, img_wh)
                        tr.last_modal_box = tmp_qb if tmp_qb is not None else tr.matched_det_box.copy()
                        tr.cur_nu = float(excl_masks[tid].sum().item()) / max(float(rm.sum().item()), 1.0)
                        tr.cur_miou = 0.0
                        has_mask = tr.last_modal_box is not None

            # Fix 1: Transition to LOST when unmatched > 2 (stops EMISSION & memory, KEEPS propagation!)
            if tr.unmatched_det_frames > 2:
                tr.lost_frames += 1
                tr.state = "TERMINATED" if tr.lost_frames > cfg.t_lost else "LOST"
                tr.last_modal_box = None
                continue

            if not cfg.use_m1:
                if has_mask and tr.cur_ell >= cfg.tau_emit_s0:
                    tr.lost_frames = 0
                    tr.state = "RELIABLE" if tr.unmatched_det_frames == 0 else "CONTESTED_OCCLUDED"
                    tr.motion.update(tr.last_modal_box, t, clean=(tr.unmatched_det_frames == 0))
                    if tr.unmatched_det_frames == 0 and tr.cur_ell >= cfg.tau_mem_s0:
                        to_encode_s0.append(tid)
                elif tr.matched_det_box is not None:
                    tr.lost_frames = 0
                    tr.state = "CONTESTED_OCCLUDED"
                    tr.last_modal_box = tr.matched_det_box.copy()
                    tr.motion.update(tr.last_modal_box, t, clean=True)
                else:
                    tr.lost_frames += 1
                    tr.state = "TERMINATED" if tr.lost_frames > cfg.t_lost else "LOST"
                    tr.last_modal_box = None
            else:
                area_now = float(excl_masks[tid].sum().item()) if tid in excl_masks else 0.0
                if not has_mask or area_now < 16.0:
                    tr.lost_frames += 1
                    tr.state = "TERMINATED" if tr.lost_frames > cfg.t_lost else "LOST"
                    tr.last_modal_box = None
                else:
                    tr.lost_frames = 0
                    is_clean = (
                        not tr.coi_suppressed
                        and tr.unmatched_det_frames == 0
                        and tr.cur_nu >= cfg.theta_nu
                        and tr.cur_miou < cfg.tau_occ
                        and tr.cur_ell >= cfg.tau_ell_clean
                        and tr.cur_smot >= 0.30
                        and area_now >= 0.35 * max(tr.roll_area, 16.0)
                    )
                    if is_clean:
                        tr.state = "RELIABLE"
                        tr.last_clean_t = t
                        tr.motion.update(tr.last_modal_box, t, clean=True)
                        mw = float(tr.last_modal_box[2] - tr.last_modal_box[0])
                        mh = float(tr.last_modal_box[3] - tr.last_modal_box[1])
                        tr.roll_w = 0.85 * tr.roll_w + 0.15 * mw
                        tr.roll_h = 0.85 * tr.roll_h + 0.15 * mh
                        tr.roll_area = 0.85 * tr.roll_area + 0.15 * area_now
                        to_encode_m1.append(tid)
                        telemetry["clean_writes"] += 1
                    else:
                        tr.state = "CONTESTED_OCCLUDED"
                        if tr.matched_det_box is not None and tr.cur_nu >= 0.65 and not tr.coi_suppressed:
                            tr.motion.update(tr.last_modal_box, t, clean=True)
                        telemetry["quarantined_writes"] += 1

        # Batched memory encoding for approved tracks ONLY
        encode_list = to_encode_s0 if not cfg.use_m1 else to_encode_m1
        if encode_list:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                hr_all_e = torch.cat([prop_outs[tid]["pred_masks_high_res"] for tid in encode_list], dim=0)
                if len(encode_list) > 1:
                    hr_all_e = sam._apply_non_overlapping_constraints(hr_all_e)
                sc_all_e = torch.cat([prop_outs[tid]["object_score_logits"] for tid in encode_list], dim=0)
                for s_i in range(0, len(encode_list), 16):
                    sub_tids = encode_list[s_i : s_i + 16]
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
                        entry = _pack_mem_entry(out, mf_b[idx_e : idx_e + 1], [p[idx_e : idx_e + 1] for p in mp_b])
                        if not cfg.use_m1:
                            tr.fifo_slots[t] = entry
                            _prune_fifo_s0(tr, t)
                        else:
                            _add_clean_slot_chrono(tr, t, entry, max_slots=6)
                            if (
                                (t - tr.last_anchor_t >= 12)
                                and tr.cur_nu >= 0.85
                                and tr.cur_miou < 0.08
                                and tr.cur_ell >= 3.0
                                and tr.matched_det_box is not None
                                and _single_iou(tr.last_modal_box, tr.matched_det_box) >= 0.65
                            ):
                                tr.cond_anchor = (t, entry)
                                tr.last_anchor_t = t
                                if models.dino is not None:
                                    if t not in dino_buf:
                                        dino_buf[t] = models.extract_dino_grid(rgb_f)
                                    new_a = models.pool_mask_feature(dino_buf[t], mask_256=excl_masks[tid], box_orig=tr.last_modal_box, img_wh=img_wh)
                                    if new_a is not None:
                                        tr.dino_anchor = new_a
                del hr_all_e, sc_all_e
        prop_outs.clear()

        # Garbage-collect TERMINATED tracks immediately
        terminated_now = [tid for tid, tr in tracks.items() if tr.state == "TERMINATED"]
        for tid in terminated_now:
            tracks.pop(tid, None)

        # Build BufferedFrame (only RELIABLE / CONTESTED_OCCLUDED and NOT CoI-suppressed emit boxes!)
        bf = BufferedFrame(t=t, img_wh=img_wh, dets=dets_all)
        alive_emit = [
            tid for tid, tr in tracks.items()
            if tr.state in ("RELIABLE", "CONTESTED_OCCLUDED") and tr.last_modal_box is not None and not tr.coi_suppressed
        ]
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
            bf.records[tid] = {
                "emit": True,
                "modal_box": mb.copy(),
                "det_box": tr.matched_det_box.copy() if tr.matched_det_box is not None else None,
                "det_conf": float(tr.matched_det_conf),
                "score": float(tr.last_score),
                "nu": float(tr.cur_nu),
                "ell": float(tr.cur_ell),
                "miou": float(tr.cur_miou),
                "roll_w": float(tr.roll_w),
                "roll_h": float(tr.roll_h),
                "nbr_box": nbr_b.copy() if nbr_b is not None else None,
                "dino": None,
            }

        # 6. Generalized M2 Contact Islands (Swap + LOST->Newborn Stitch)
        if cfg.use_m2:
            history_masks[t] = {tid: excl_masks[tid].detach().cpu() for tid in alive_emit}

            # Track min_nu, lost_in_island, and post_newborns for open islands
            for isl in active_islands:
                for tid in isl.tracks_at_pre:
                    if tid not in tracks or tracks[tid].state in ("LOST", "TERMINATED"):
                        isl.lost_in_island.add(tid)
                    elif tid in alive_emit:
                        isl.min_nu[tid] = min(isl.min_nu.get(tid, 1.0), tracks[tid].cur_nu)
                # Associate newborns or recovered LOST tracks near any island member's predicted box
                if isl.lost_in_island or True:
                    pred_centers = [isl.tracks_at_pre[u]["motion"].predict_at(t, img_wh) for u in isl.tracks_at_pre]
                    for nid in newborn_tids:
                        if nid in isl.tids or nid in isl.tracks_at_pre or tracks[nid].birth_t < isl.t_pre:
                            continue
                        nb = tracks[nid].last_modal_box
                        if nb is None:
                            continue
                        ncx, ncy = 0.5 * (nb[0] + nb[2]), 0.5 * (nb[1] + nb[3])
                        for pb in pred_centers:
                            pcx, pcy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
                            diag = max(30.0, float(np.hypot(pb[2] - pb[0], pb[3] - pb[1])))
                            if _single_iou(nb, pb) > 0.05 or float(np.hypot(ncx - pcx, ncy - pcy)) <= 1.8 * diag:
                                isl.post_newborns.add(nid)
                                break

            # Detect interacting pairs among alive_emit
            edges: dict[int, set[int]] = {tid: set() for tid in alive_emit}
            for i in range(len(alive_emit)):
                ti = alive_emit[i]
                bi = emit_boxes[ti]
                for j in range(i + 1, len(alive_emit)):
                    tj = alive_emit[j]
                    bj = emit_boxes[tj]
                    if _single_iou(bi, bj) > 0.15 or (tracks[ti].cur_miou > 0.05 and tracks[tj].cur_miou > 0.05 and _single_iou(bi, bj) > 0.05):
                        edges[ti].add(tj)
                        edges[tj].add(ti)
            interacting = {tid for tid, ns in edges.items() if ns}

            if interacting:
                visited = set()
                for root_tid in sorted(interacting):
                    if root_tid in visited:
                        continue
                    comp, stack = set(), [root_tid]
                    while stack:
                        u = stack.pop()
                        if u in visited:
                            continue
                        visited.add(u)
                        comp.add(u)
                        stack.extend(edges[u] - visited)
                    if len(comp) < 2:
                        continue
                    merged = None
                    for isl in active_islands:
                        if isl.tids & comp:
                            isl.tids |= comp
                            for u_c in comp:
                                if u_c not in isl.tracks_at_pre and u_c in tracks and tracks[u_c].birth_t >= isl.t_pre:
                                    isl.post_newborns.add(u_c)
                            merged = isl
                            break
                    if merged is None and t > 1:
                        t_pre = max(1, t - 1)
                        tracks_pre = {}
                        for f_cand in range(t - 1, max(0, t - 6), -1):
                            hmasks = history_masks.get(f_cand)
                            bf_cand = next((b for b in frame_buf if b.t == f_cand), None)
                            if hmasks is None or bf_cand is None:
                                continue
                            if all((u in hmasks and u in bf_cand.records and bf_cand.records[u]["nu"] >= 0.55) for u in comp):
                                t_pre = f_cand
                                if f_cand not in dino_buf and f_cand in rgb_buf and models.dino is not None:
                                    dino_buf[f_cand] = models.extract_dino_grid(rgb_buf[f_cand])
                                dgrid_pre = dino_buf.get(f_cand)
                                for u in comp:
                                    rec_u = bf_cand.records[u]
                                    if rec_u["dino"] is None and dgrid_pre is not None:
                                        rec_u["dino"] = models.pool_mask_feature(dgrid_pre, mask_256=hmasks[u].to(device))
                                    tracks_pre[u] = {
                                        "box": rec_u["modal_box"].copy(),
                                        "mask_256": hmasks[u],
                                        "dino": rec_u["dino"],
                                        "motion": MotionState(rec_u["modal_box"], f_cand),
                                    }
                                break
                        if len(tracks_pre) >= 2:
                            init_nu = {u: tracks[u].cur_nu for u in tracks_pre}
                            active_islands.append(
                                ActiveIsland(tracks_at_pre=tracks_pre, t_pre=t_pre, t_start=t, tids=comp, min_nu=init_nu)
                            )
                            telemetry["islands_opened"] += 1

            # Evaluate closure of open islands
            still_open = []
            for idx_isl, isl in enumerate(active_islands):
                dur = t - isl.t_pre
                valid_newborns = {
                    u for u in isl.post_newborns
                    if u not in isl.tracks_at_pre and u in tracks and tracks[u].birth_t >= isl.t_pre
                }
                cand_post = [
                    u for u in (set(isl.tracks_at_pre.keys()) | valid_newborns)
                    if u in bf.records and u in tracks and tracks[u].state != "LOST"
                ]
                separated = False
                if len(cand_post) >= 1 and all(tracks[u].state == "RELIABLE" and tracks[u].cur_nu >= 0.70 and tracks[u].cur_ell >= 2.0 for u in cand_post):
                    max_p = 0.0
                    for ii in range(len(cand_post)):
                        for jj in range(ii + 1, len(cand_post)):
                            max_p = max(max_p, _single_iou(bf.records[cand_post[ii]]["modal_box"], bf.records[cand_post[jj]]["modal_box"]))
                    separated = max_p < 0.12
                hit_cap = dur >= (cfg.w_max - 2)

                if separated or hit_cap:
                    if models.dino is not None and cand_post:
                        if t not in dino_buf:
                            dino_buf[t] = models.extract_dino_grid(rgb_f)
                        dgrid_post = dino_buf[t]
                        for u in cand_post:
                            if bf.records[u]["dino"] is None and u in excl_masks:
                                bf.records[u]["dino"] = models.pool_mask_feature(dgrid_post, mask_256=excl_masks[u])

                    actions, action_types, bwd_boxes, isl_diag = _run_generalized_island(
                        models=models,
                        island=isl,
                        t_post=t,
                        backbone_buf=backbone_buf,
                        post_records=bf.records,
                        post_tracks=tracks,
                        img_wh=img_wh,
                        cfg=cfg,
                    )
                    if not isl_diag.get("skipped"):
                        telemetry["islands_evaluated"] += 1
                    island_logs.append(isl_diag)
                    if actions:
                        for ti, atype in action_types.items():
                            if atype == "swap":
                                telemetry["islands_swapped"] += 1
                            else:
                                telemetry["islands_stitched"] += 1
                        # Map tj (post track id) -> ti (true pre-contact identity)
                        inv_map = {tj: ti for ti, tj in actions.items()}
                        swap_pres = {ti for ti, at in action_types.items() if at == "swap"}
                        swap_posts = {actions[ti] for ti in swap_pres}
                        assert swap_pres == swap_posts, f"Closed-bijection swap invariant failed: {swap_pres} vs {swap_posts}"

                        # 1) Rewrite buffered frames (t_pre, t]
                        for buf_f in frame_buf:
                            if buf_f.t <= isl.t_pre:
                                continue
                            new_recs = {}
                            for old_tid, rec_val in buf_f.records.items():
                                if old_tid not in inv_map and old_tid not in swap_pres:
                                    new_recs[old_tid] = rec_val
                            for old_tid, rec_val in buf_f.records.items():
                                if old_tid in inv_map:
                                    true_tid = inv_map[old_tid]
                                    if old_tid not in swap_pres and true_tid in new_recs:
                                        continue  # Pre-lost track still existed on overlap frame; preserve without double emit
                                    if old_tid in bwd_boxes and buf_f.t in bwd_boxes[old_tid]:
                                        rec_val = dict(rec_val)
                                        rec_val["modal_box"] = bwd_boxes[old_tid][buf_f.t].copy()
                                    new_recs[true_tid] = rec_val
                            buf_f.records = new_recs

                        # Rewrite current bf.records with strict zero-track-deletion invariant
                        before_bf_len = len(bf.records)
                        before_bf_keys = set(bf.records.keys())
                        new_cur = {}
                        for old_tid, rec_val in bf.records.items():
                            if old_tid not in inv_map and old_tid not in swap_pres:
                                new_cur[old_tid] = rec_val
                        for old_tid, rec_val in bf.records.items():
                            if old_tid in inv_map:
                                new_cur[inv_map[old_tid]] = rec_val
                        if len(new_cur) != before_bf_len:
                            telemetry["m2_deleted_surviving_tracks"] += max(0, before_bf_len - len(new_cur))
                            raise RuntimeError(
                                f"M2 track deletion invariant violated on {seq} frame {t}: "
                                f"before={sorted(before_bf_keys)} after={sorted(new_cur.keys())} actions={actions}"
                            )
                        pre_surv_set = set(isl_diag["pre_surviving"])
                        if not pre_surv_set.issubset(set(new_cur.keys())):
                            telemetry["m2_deleted_surviving_tracks"] += len(pre_surv_set - set(new_cur.keys()))
                            raise RuntimeError(
                                f"M2 surviving tracks lost on {seq} frame {t}: missing={pre_surv_set - set(new_cur.keys())}"
                            )
                        bf.records = new_cur

                        # Update history_masks (t_pre, t]
                        for hf in range(isl.t_pre + 1, t + 1):
                            hm = history_masks.get(hf)
                            if hm is None:
                                continue
                            new_hm = {}
                            for old_tid, mt in hm.items():
                                if old_tid not in inv_map and old_tid not in swap_pres:
                                    new_hm[old_tid] = mt
                            for old_tid, mt in hm.items():
                                if old_tid in inv_map:
                                    true_tid = inv_map[old_tid]
                                    if old_tid not in swap_pres and true_tid in new_hm:
                                        continue
                                    new_hm[true_tid] = mt
                            history_masks[hf] = new_hm

                        # 2) STATEFUL SYNC at t_post
                        snap_live = {tid_k: tracks[tid_k] for tid_k in set(actions.values()) if tid_k in tracks}
                        pre_saved = {}
                        for ti in actions:
                            if ti in tracks:
                                tr_p = tracks[ti]
                                pre_saved[ti] = (tr_p.cond_anchor, tr_p.dino_anchor, tr_p.birth_t, tr_p.roll_w, tr_p.roll_h, tr_p.roll_area)
                            else:
                                pre_i = isl.tracks_at_pre[ti]
                                b_p = pre_i["box"]
                                pre_saved[ti] = (None, pre_i["dino"], t, float(b_p[2] - b_p[0]), float(b_p[3] - b_p[1]), float(pre_i["mask_256"].sum().item()))

                        # Pop displaced post keys first so swaps don't collide cleanly
                        for tj in set(actions.values()):
                            if tj not in actions:
                                tracks.pop(tj, None)
                        for ti, tj in actions.items():
                            if tj not in snap_live:
                                continue
                            live_tr = snap_live[tj]
                            c_anc, d_anc, b_t, rw, rh, ra = pre_saved[ti]
                            live_tr.tid = ti
                            if c_anc is not None:
                                live_tr.cond_anchor = c_anc
                            if d_anc is not None:
                                live_tr.dino_anchor = d_anc
                            live_tr.birth_t = b_t
                            live_tr.roll_w, live_tr.roll_h, live_tr.roll_area = rw, rh, ra
                            tracks[ti] = live_tr

                        for tid_s in isl_diag["pre_surviving"]:
                            if tid_s not in tracks or tracks[tid_s].state == "LOST":
                                telemetry["m2_deleted_surviving_tracks"] += 1
                                raise RuntimeError(f"M2 surviving TrackObj lost on {seq} frame {t}: tid={tid_s}")

                        # Propagate ID rewrites to any remaining open islands
                        for other_isl in still_open + active_islands[idx_isl + 1 :]:
                            other_isl.tids = {inv_map.get(u, u) for u in other_isl.tids}
                            other_isl.post_newborns = {inv_map.get(u, u) for u in other_isl.post_newborns}
                            other_isl.lost_in_island = {inv_map.get(u, u) for u in other_isl.lost_in_island}
                            other_isl.min_nu = {inv_map.get(u, u): v for u, v in other_isl.min_nu.items()}
                            if other_isl.t_pre > isl.t_pre:
                                other_isl.tracks_at_pre = {inv_map.get(u, u): v for u, v in other_isl.tracks_at_pre.items()}
                else:
                    still_open.append(isl)
            active_islands = still_open

            frame_buf.append(bf)
            while frame_buf and (t - frame_buf[0].t) >= cfg.w_max:
                emit_buffered(frame_buf.popleft(), t)

            cutoff = t - cfg.w_max - 2
            for buf in (backbone_buf, dino_buf, rgb_buf, history_masks):
                for kf in [kf for kf in buf if kf < cutoff]:
                    buf.pop(kf, None)
        else:
            emit_buffered(bf, t)
            dino_buf.clear()
            rgb_buf.clear()

    while frame_buf:
        emit_buffered(frame_buf.popleft(), total_frames)

    elapsed = time.perf_counter() - t_wall0
    peak_vram_gib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
    fps = float(total_frames / max(elapsed, 1e-6))

    backbone_buf.clear()
    dino_buf.clear()
    rgb_buf.clear()
    history_masks.clear()
    tracks.clear()
    torch.cuda.empty_cache()

    return {
        "sequence": seq,
        "split": split,
        "arm": cfg.arm_name,
        "frames": total_frames,
        "elapsed_seconds": elapsed,
        "fps": fps,
        "peak_vram_gib": peak_vram_gib,
        "rows": emitted_rows,
        "island_logs": island_logs,
        "telemetry": telemetry,
        "amodal_samples": amodal_samples if collect_amodal_samples else None,
    }


def write_mot_txt(rows: list[tuple], out_txt: Path) -> None:
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{int(fr)},{int(tid)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{sc:.4f},-1,-1,-1\n"
        for (fr, tid, x, y, w, h, sc) in rows
    ]
    out_txt.write_text("".join(lines))
