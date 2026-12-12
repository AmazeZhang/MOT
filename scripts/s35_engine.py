#!/usr/bin/env python3
"""S35 CA-BiSAM streaming SAM 2.1 + M1 (CA-Mem) + M2 (BI-Island) + M3 (Amodal) engine."""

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

from s35_amodal import (
    AmodalRefinerMLP,
    apply_amodal_delta,
    build_amodal_feature,
)
from s35_common import (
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
DINO_GRID = 37  # 518 / 14
W_MAX = 45

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class ArmConfig:
    arm_name: str
    tau_det: float = 0.55
    tau_det_low: float = 0.25
    tau_new: float = 0.35
    tau_match: float = 0.22
    min_box_area: float = 400.0
    t_lost: int = 30
    # M1
    use_m1: bool = False
    theta_nu: float = 0.65
    tau_occ: float = 0.22
    tau_ell_clean: float = 1.5
    tau_reid: float = 0.55
    # M2
    use_m2: bool = False
    w_max: int = W_MAX
    alpha_f: float = 0.25
    alpha_b: float = 0.35
    alpha_a: float = 0.30
    alpha_m: float = 0.10
    delta_bi: float = 0.10
    # M3
    use_rule_ctrl: bool = False
    use_amodal_mlp: bool = False
    tau_amodal_nu: float = 0.75
    amodal_ckpt: str = ""

    @classmethod
    def for_arm(cls, arm: str, overrides: dict | None = None) -> "ArmConfig":
        if arm == "S0_SAM2_NATIVE_BASE":
            cfg = cls(arm_name=arm, t_lost=30, use_m1=False, use_m2=False)
        elif arm == "S1_CA_MEM_ONLINE":
            cfg = cls(arm_name=arm, t_lost=45, use_m1=True, use_m2=False)
        elif arm == "S2_CA_BI_ISLAND":
            cfg = cls(arm_name=arm, t_lost=45, use_m1=True, use_m2=True)
        elif arm == "S3_RULE_CTRL":
            cfg = cls(arm_name=arm, t_lost=45, use_m1=True, use_m2=True, use_rule_ctrl=True)
        elif arm == "S3_CA_BI_AMODAL":
            cfg = cls(arm_name=arm, t_lost=45, use_m1=True, use_m2=True, use_amodal_mlp=True)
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
        s_path = feat_dir / "summary.json"
        meta = json.loads(s_path.read_text())
        if meta.get("gt_read") is not False:
            raise RuntimeError(f"Cache {feat_dir} has gt_read != False!")
        self.frames = int(meta["frames"])
        idx_npz = np.load(feat_dir / "index.npz")
        self.offsets = idx_npz["offsets"]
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
    """Deterministic exponential-velocity box predictor for motion plausibility & coasting."""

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
        dt = max(1, int(t) - self.last_t)
        x1, y1, x2, y2 = map(float, box)
        ncx, ncy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        nw, nh = max(x2 - x1, 2.0), max(y2 - y1, 2.0)
        if clean:
            inst_vx = (ncx - self.cx) / dt
            inst_vy = (ncy - self.cy) / dt
            self.vx = 0.65 * self.vx + 0.35 * inst_vx
            self.vy = 0.65 * self.vy + 0.35 * inst_vy
            self.w = 0.70 * self.w + 0.30 * nw
            self.h = 0.70 * self.h + 0.30 * nh
            self.cx, self.cy = ncx, ncy
            self.last_t = int(t)

    def clone(self) -> "MotionState":
        m = MotionState.__new__(MotionState)
        m.cx, m.cy, m.w, m.h = self.cx, self.cy, self.w, self.h
        m.vx, m.vy, m.last_t = self.vx, self.vy, self.last_t
        return m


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
    # SAM2 memory slots kept bounded O(1) per track
    cond_anchor: tuple[int, dict] | None = None
    reliable_slots: list[tuple[int, float, dict]] = field(default_factory=list)
    fifo_slots: dict[int, dict] = field(default_factory=dict)
    # Cached appearance & latest state
    dino_anchor: np.ndarray | None = None
    last_modal_box: np.ndarray | None = None
    last_score: float = 0.9
    matched_det_box: np.ndarray | None = None
    matched_det_conf: float = 0.0
    # Cached current-frame raw mask & telemetry
    cur_ell: float = 0.0
    cur_nu: float = 1.0
    cur_miou: float = 0.0
    cur_smot: float = 1.0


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
    """Compute tight modal bounding box in original image coordinates from 256x256 GPU mask."""
    cnt = int(mask_bool.sum().item())
    if cnt < min_pixels:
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
    """Vectorized GPU mask-box intersection & mask areas via 2D prefix sums.

    Returns (mask_box_iou [K, M], mask_areas [K]).
    """
    K = masks_bool.shape[0]
    M = len(boxes_orig)
    if K == 0 or M == 0:
        return np.zeros((K, M), dtype=np.float32), np.zeros((K,), dtype=np.float32)

    m_f = masks_bool.to(torch.int32)
    mask_areas = m_f.flatten(1).sum(dim=1).detach().cpu().numpy().astype(np.float32)
    # Padded 2D integral image (K, 257, 257)
    ii = torch.zeros((K, MASK_RES + 1, MASK_RES + 1), dtype=torch.int32, device=masks_bool.device)
    ii[:, 1:, 1:] = m_f.cumsum(dim=1).cumsum(dim=2)

    sx = MASK_RES / float(img_wh[0])
    sy = MASK_RES / float(img_wh[1])
    x1 = np.clip(np.floor(boxes_orig[:, 0] * sx).astype(np.int64), 0, MASK_RES - 1)
    y1 = np.clip(np.floor(boxes_orig[:, 1] * sy).astype(np.int64), 0, MASK_RES - 1)
    x2 = np.clip(np.ceil(boxes_orig[:, 2] * sx).astype(np.int64), 1, MASK_RES)
    y2 = np.clip(np.ceil(boxes_orig[:, 3] * sy).astype(np.int64), 1, MASK_RES)
    x2 = np.maximum(x2, x1 + 1)
    y2 = np.maximum(y2, y1 + 1)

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
    """Fraction of each det box occupied by existing active union foreground mask."""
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
    """Holds SAM 2.1 Large video predictor + optional Apache-2.0 DINOv2 + optional M3 MLP."""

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
        """Convert BGR HxWx3 uint8 image to normalized 1x3x1024x1024 GPU tensor + RGB float base."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t_u8 = torch.from_numpy(rgb).to(self.device, non_blocking=True)
        t_f = t_u8.permute(2, 0, 1).unsqueeze(0).to(torch.float32) / 255.0
        resized = F.interpolate(t_f, size=(IMG_RES, IMG_RES), mode="bilinear", align_corners=False, antialias=True)
        normed = (resized - self.mean) / self.std
        return normed, t_f

    @torch.inference_mode()
    def extract_dino_grid(self, rgb_float_1chw: torch.Tensor) -> torch.Tensor:
        """Compute normalized (37, 37, 768) DINOv2 patch feature grid cleanly."""
        x = F.interpolate(rgb_float_1chw, size=(DINO_RES, DINO_RES), mode="bilinear", align_corners=False, antialias=True)
        x = (x - self.mean) / self.std
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.dino.forward_features(x)
            tokens = out["x_norm_patchtokens"]  # (1, 37*37, 768)
        grid = tokens.reshape(DINO_GRID, DINO_GRID, -1).to(torch.float32)
        return grid

    @torch.inference_mode()
    def pool_mask_feature(
        self,
        dino_grid: torch.Tensor,
        mask_256: torch.Tensor | None = None,
        box_orig: np.ndarray | None = None,
        img_wh: tuple[int, int] | None = None,
        occ_mask_256: torch.Tensor | None = None,
    ) -> np.ndarray | None:
        """Mask-purified DINOv2 feature vector (768,) L2-normalized."""
        if mask_256 is not None and int(mask_256.sum().item()) >= 12:
            w = F.interpolate(
                mask_256.to(torch.float32).unsqueeze(0).unsqueeze(0),
                size=(DINO_GRID, DINO_GRID),
                mode="area",
            ).squeeze(0).squeeze(0)
            if w.sum().item() > 0.25:
                feat = (dino_grid * w.unsqueeze(-1)).sum(dim=(0, 1)) / w.sum()
                feat = F.normalize(feat, dim=0)
                return feat.detach().cpu().numpy().astype(np.float32)

        if box_orig is not None and img_wh is not None:
            # Core 70% box excluding any already-occupied foreground masks
            W, H = float(img_wh[0]), float(img_wh[1])
            x1, y1, x2, y2 = map(float, box_orig)
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            hw, hh = 0.35 * (x2 - x1), 0.35 * (y2 - y1)
            gx1 = max(0, min(DINO_GRID - 1, int((cx - hw) / W * DINO_GRID)))
            gy1 = max(0, min(DINO_GRID - 1, int((cy - hh) / H * DINO_GRID)))
            gx2 = max(gx1 + 1, min(DINO_GRID, int(np.ceil((cx + hw) / W * DINO_GRID))))
            gy2 = max(gy1 + 1, min(DINO_GRID, int(np.ceil((cy + hh) / H * DINO_GRID))))
            sub = torch.ones((DINO_GRID, DINO_GRID), dtype=torch.float32, device=dino_grid.device)
            mask_box = torch.zeros_like(sub)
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
            feat = F.normalize(feat, dim=0)
            return feat.detach().cpu().numpy().astype(np.float32)
        return None


def _pack_mem_entry(out: dict, maskmem_features: torch.Tensor, maskmem_pos_enc: list[torch.Tensor]) -> dict:
    return {
        "maskmem_features": maskmem_features.detach().contiguous().clone(),
        "maskmem_pos_enc": [p.detach().contiguous().clone() for p in maskmem_pos_enc],
        "obj_ptr": out["obj_ptr"].detach().contiguous().clone(),
    }


def _batched_propagate_tracks(
    sam,
    tracks: dict[int, TrackObj],
    live_tids: list[int],
    vision_feats: list[torch.Tensor],
    vision_pos_embeds: list[torch.Tensor],
    feat_sizes: list[tuple[int, int]],
    cur_t: int,
    use_m1: bool,
) -> dict[int, dict]:
    """Mathematically equivalent batched propagation grouping tracks with identical memory/ptr counts."""
    from sam2.modeling.sam2_utils import get_1d_sine_pe

    if not live_tids:
        return {}
    device = vision_feats[-1].device
    C = sam.hidden_dim
    H, W = feat_sizes[-1]
    max_ptrs = sam.max_obj_ptrs_in_encoder  # 16
    t_diff_max = float(max(1, max_ptrs - 1))
    tpos_dim = C if sam.proj_tpos_enc_in_obj_ptrs else sam.mem_dim
    multimask_output = sam._use_multimask(is_init_cond_frame=False, point_inputs=None)

    groups: dict[tuple, list[int]] = {}
    for tid in live_tids:
        tr = tracks[tid]
        if use_m1:
            slots = sorted(tr.reliable_slots, key=lambda x: x[0])
            m = len(slots)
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
                    num_frames=max(cur_t + 1, max_ptrs),
                    track_in_reverse=False,
                    run_mem_encoder=False,
                    prev_sam_mask_logits=None,
                )
            continue

        for s_idx in range(0, len(full_tids), 16):
            tids = full_tids[s_idx : s_idx + 16]
            B = len(tids)
            batch_tr = [tracks[tid] for tid in tids]
            to_cat_mem = []
            to_cat_pos = []

            # 1) Cond anchor memory (t_pos = 0 -> maskmem_tpos_enc[num_maskmem - 1])
            c_feats = torch.cat([tr.cond_anchor[1]["maskmem_features"] for tr in batch_tr], dim=0).to(device, non_blocking=True)
            c_pos = torch.cat([tr.cond_anchor[1]["maskmem_pos_enc"][-1] for tr in batch_tr], dim=0).to(device)
            to_cat_mem.append(c_feats.flatten(2).permute(2, 0, 1))
            to_cat_pos.append(c_pos.flatten(2).permute(2, 0, 1) + sam.maskmem_tpos_enc[sam.num_maskmem - 1])

            # 2) Non-cond spatial memories & pointers
            ptrs_list = [torch.cat([tr.cond_anchor[1]["obj_ptr"] for tr in batch_tr], dim=0).unsqueeze(0)]
            pos_list = [
                torch.tensor([float(cur_t - tr.cond_anchor[0]) for tr in batch_tr], device=device, dtype=torch.float32).unsqueeze(0)
            ]

            if use_m1:
                m = sig[2]
                sorted_slots = [sorted(tr.reliable_slots, key=lambda x: x[0]) for tr in batch_tr]
                for k in range(m):
                    t_rel = m - k
                    m_feats = torch.cat([sl[k][2]["maskmem_features"] for sl in sorted_slots], dim=0).to(device, non_blocking=True)
                    m_pos = torch.cat([sl[k][2]["maskmem_pos_enc"][-1] for sl in sorted_slots], dim=0).to(device)
                    to_cat_mem.append(m_feats.flatten(2).permute(2, 0, 1))
                    to_cat_pos.append(m_pos.flatten(2).permute(2, 0, 1) + sam.maskmem_tpos_enc[t_rel - 1])
                for td in range(1, m + 1):
                    k = m - td
                    p_vec = torch.cat([sl[k][2]["obj_ptr"] for sl in sorted_slots], dim=0).unsqueeze(0)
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

            ptrs = torch.cat(ptrs_list, dim=0)  # (P, B, C)
            pos_tensor = torch.cat(pos_list, dim=0)  # (P, B)
            obj_pos = sam.obj_ptr_tpos_proj(get_1d_sine_pe(pos_tensor / t_diff_max, dim=tpos_dim))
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


def _build_step_output_dict_s0(tr: TrackObj) -> dict:
    cond = {tr.cond_anchor[0]: tr.cond_anchor[1]} if tr.cond_anchor is not None else {}
    return {"cond_frame_outputs": cond, "non_cond_frame_outputs": tr.fifo_slots}


def _build_step_output_dict_m1(tr: TrackObj, cur_t: int) -> dict:
    """Map stratified reliable slots chronologically into t-m..t-1 so SAM2 attends to ALL clean slots across gaps."""
    cond = {tr.cond_anchor[0]: tr.cond_anchor[1]} if tr.cond_anchor is not None else {}
    non_cond = {}
    slots = sorted(tr.reliable_slots, key=lambda x: x[0])
    m = len(slots)
    for k, (_, _, entry) in enumerate(slots):
        alias_t = cur_t - (m - k)
        non_cond[alias_t] = entry
    return {"cond_frame_outputs": cond, "non_cond_frame_outputs": non_cond}


def _prune_fifo_s0(tr: TrackObj, cur_t: int) -> None:
    """Keep O(1) bounded memory per track in S0: last 6 full memories + up to 15 obj_ptrs."""
    keep_min = cur_t - 15
    mem_min = cur_t - 6
    cond_t = tr.cond_anchor[0] if tr.cond_anchor is not None else -1
    to_del = [f for f in tr.fifo_slots if f < keep_min or f == cond_t]
    for f in to_del:
        tr.fifo_slots.pop(f, None)
    for f, entry in tr.fifo_slots.items():
        if f < mem_min and "maskmem_features" in entry:
            tr.fifo_slots[f] = {"obj_ptr": entry["obj_ptr"]}


def _add_reliable_slot(tr: TrackObj, t: int, quality: float, entry: dict, max_slots: int = 6) -> None:
    tr.reliable_slots.append((t, float(quality), entry))
    if len(tr.reliable_slots) > max_slots:
        # Always preserve the newest reliable slot + top (max_slots - 1) quality-ranked prior slots
        latest = tr.reliable_slots[-1]
        prior = sorted(tr.reliable_slots[:-1], key=lambda x: (x[1], x[0]), reverse=True)[: max_slots - 1]
        prior.sort(key=lambda x: x[0])
        tr.reliable_slots = prior + [latest]


@dataclass
class BufferedFrame:
    t: int
    img_wh: tuple[int, int]
    dets: np.ndarray
    # Track entries emitted/editable for this frame: tid -> dict(box, modal_box, score, nu, ell, miou, feat, excl_mask_256)
    records: dict[int, dict] = field(default_factory=dict)


@dataclass
class ActiveIsland:
    tracks_at_pre: dict[int, dict]  # tid -> {"box": ..., "mask_256": ..., "dino": ..., "motion": ...}
    t_pre: int
    t_start: int
    tids: set[int]


def _run_backward_island(
    models: EngineModels,
    island: ActiveIsland,
    t_post: int,
    backbone_buf: dict[int, tuple],
    dino_buf: dict[int, torch.Tensor],
    post_records: dict[int, dict],
    post_tracks: dict[int, TrackObj],
    img_wh: tuple[int, int],
    cfg: ArmConfig,
    rng_frames: int,
) -> tuple[dict[int, int], dict[int, dict[int, np.ndarray]], dict]:
    """Run local backward SAM 2.1 propagation in [t_pre, t_post] & solve KxK arbitration."""
    t_pre = island.t_pre
    pre_tids = sorted(t for t in island.tracks_at_pre if t in post_records)
    # Wait: only keep tracks present cleanly at both t_pre and t_post
    common_tids = [t for t in pre_tids if post_tracks.get(t) is not None and post_tracks[t].state == "RELIABLE"]
    if len(common_tids) < 2 or len(common_tids) > 8:
        return {}, {}, {"skipped": True, "reason": f"K={len(common_tids)}"}

    K = len(common_tids)
    sam = models.sam
    bwd_dicts = {tid: {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}} for tid in common_tids}
    bwd_boxes: dict[int, dict[int, np.ndarray]] = {tid: {} for tid in common_tids}
    bwd_masks_at_pre: dict[int, torch.Tensor | None] = {tid: None for tid in common_tids}

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        # Step at t_post (init backward masklets from clean post boxes)
        vf, vp, fs = backbone_buf[t_post]
        hr_list = []
        out_list = []
        for tid in common_tids:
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
        for idx, tid in enumerate(common_tids):
            hr_i = hr_stack[idx : idx + 1]
            mf, mp = sam._encode_new_memory(
                current_vision_feats=vf,
                feat_sizes=fs,
                pred_masks_high_res=hr_i,
                object_score_logits=out_list[idx]["object_score_logits"],
                is_mask_from_pts=True,
            )
            bwd_dicts[tid]["cond_frame_outputs"][t_post] = _pack_mem_entry(out_list[idx], mf, mp)
            bwd_boxes[tid][t_post] = post_records[tid]["modal_box"]

        # Propagate backward t_post - 1 down to t_pre
        for f in range(t_post - 1, t_pre - 1, -1):
            if f not in backbone_buf:
                break
            vf, vp, fs = backbone_buf[f]
            lr_list, hr_list, out_list = [], [], []
            for tid in common_tids:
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
            lr_stack = torch.cat(lr_list, dim=0)[:, 0]  # (K, 256, 256)
            winner = torch.argmax(lr_stack, dim=0)
            hr_stack = sam._apply_non_overlapping_constraints(torch.cat(hr_list, dim=0))
            for idx, tid in enumerate(common_tids):
                m_excl = (lr_stack[idx] > 0) & (winner == idx)
                ell = float(out_list[idx]["object_score_logits"].item())
                box_f = _mask_to_box_orig(m_excl, img_wh)
                if box_f is not None and ell > 0:
                    bwd_boxes[tid][f] = box_f
                if f == t_pre:
                    bwd_masks_at_pre[tid] = m_excl
                # Keep memory bounded <= 6 slots in backward dict
                if ell > cfg.tau_ell_clean and int(m_excl.sum().item()) >= 24:
                    mf, mp = sam._encode_new_memory(
                        current_vision_feats=vf,
                        feat_sizes=fs,
                        pred_masks_high_res=hr_stack[idx : idx + 1],
                        object_score_logits=out_list[idx]["object_score_logits"],
                        is_mask_from_pts=False,
                    )
                    bwd_dicts[tid]["non_cond_frame_outputs"][f] = _pack_mem_entry(out_list[idx], mf, mp)
                # Drop older non_cond frames > f + 7
                old_keys = [k for k in bwd_dicts[tid]["non_cond_frame_outputs"] if k > f + 7]
                for ok in old_keys:
                    bwd_dicts[tid]["non_cond_frame_outputs"].pop(ok, None)

    # Compute K x K affinity matrix S[i_pre, j_post]
    S_mat = np.zeros((K, K), dtype=np.float32)
    dt = max(1, t_post - t_pre)
    for ii, tid_i in enumerate(common_tids):
        pre_info = island.tracks_at_pre[tid_i]
        m_pre = pre_info["mask_256"].to(models.device)
        m_pre_area = max(1.0, float(m_pre.sum().item()))
        pred_box_at_post = pre_info["motion"].predict_at(t_post, img_wh)
        diag_norm = max(20.0, float(np.hypot(pre_info["box"][2] - pre_info["box"][0], pre_info["box"][3] - pre_info["box"][1])))
        dino_pre = pre_info["dino"]
        for jj, tid_j in enumerate(common_tids):
            # 1) F_ij: forward anchor identity confidence (diagonal = mean visibility; off-diag = 0)
            f_ij = 1.0 if ii == jj else 0.0
            # 2) B_ji: backward mask IoU at t_pre
            mb = bwd_masks_at_pre[tid_j]
            if mb is not None and int(mb.sum().item()) >= 12:
                inter = float((m_pre & mb).sum().item())
                union = m_pre_area + float(mb.sum().item()) - inter + 1e-6
                b_ji = inter / union
            else:
                # fallback box IoU if backward mask hit brief loss right at t_pre
                bj = bwd_boxes[tid_j].get(t_pre)
                b_ji = _single_iou(pre_info["box"], bj) if bj is not None else 0.0
            # 3) A_dino: exclusive visible mask DINOv2 raw cosine similarity
            dino_post = post_records[tid_j].get("dino")
            if dino_pre is not None and dino_post is not None:
                a_ij = float(np.clip(np.dot(dino_pre, dino_post), 0.0, 1.0))
            else:
                a_ij = 0.5
            # 4) M_kin: kinematic extrapolation IoU + proximity
            post_box = post_records[tid_j]["modal_box"]
            kin_iou = _single_iou(pred_box_at_post, post_box)
            pcx, pcy = 0.5 * (pred_box_at_post[0] + pred_box_at_post[2]), 0.5 * (pred_box_at_post[1] + pred_box_at_post[3])
            qcx, qcy = 0.5 * (post_box[0] + post_box[2]), 0.5 * (post_box[1] + post_box[3])
            dist = float(np.hypot(pcx - qcx, pcy - qcy))
            m_ij = 0.6 * kin_iou + 0.4 * float(np.exp(-dist / max(diag_norm * (0.4 + 0.05 * dt), 20.0)))

            S_mat[ii, jj] = cfg.alpha_f * f_ij + cfg.alpha_b * b_ji + cfg.alpha_a * a_ij + cfg.alpha_m * m_ij

    r_ind, c_ind = linear_sum_assignment(-S_mat)
    perm = {common_tids[r]: common_tids[c] for r, c in zip(r_ind, c_ind)}
    is_identity = all(k == v for k, v in perm.items())
    if is_identity:
        return {}, {}, {
            "t_pre": t_pre,
            "t_post": t_post,
            "k": K,
            "tids": common_tids,
            "swap": False,
            "id_sum": float(np.trace(S_mat)),
            "opt_sum": float(S_mat[r_ind, c_ind].sum()),
            "margin": 0.0,
        }

    changed = [(r, c) for r, c in zip(r_ind, c_ind) if r != c]
    opt_pair_avg = float(np.mean([S_mat[r, c] for r, c in changed]))
    id_pair_avg = float(np.mean([S_mat[r, r] for r, _ in changed]))
    margin = opt_pair_avg - id_pair_avg
    all_gain = all(S_mat[r, c] > S_mat[r, r] + 0.5 * cfg.delta_bi for r, c in changed)
    commit = (margin >= cfg.delta_bi) and all_gain
    diag = {
        "t_pre": t_pre,
        "t_post": t_post,
        "k": K,
        "tids": common_tids,
        "perm": {str(k): int(v) for k, v in perm.items()} if commit else {},
        "swap": bool(commit),
        "id_pair_avg": round(id_pair_avg, 4),
        "opt_pair_avg": round(opt_pair_avg, 4),
        "margin": round(margin, 4),
    }
    if not commit:
        return {}, {}, diag
    return perm, bwd_boxes, diag


def run_sequence(
    models: EngineModels,
    split: str,
    seq: str,
    cfg: ArmConfig,
    max_frames: int | None = None,
    collect_amodal_samples: bool = False,
) -> dict:
    """Run causal/bounded-near-online CA-BiSAM on a single sequence with O(N_t) constant VRAM."""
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

    # Rolling buffers (bounded by W_MAX; strictly causal <= t + W_MAX)
    backbone_buf: dict[int, tuple] = {}
    dino_buf: dict[int, torch.Tensor] = {}
    rgb_buf: dict[int, torch.Tensor] = {}
    frame_buf: deque[BufferedFrame] = deque()
    active_islands: list[ActiveIsland] = []
    history_masks: dict[int, dict[int, torch.Tensor]] = {}  # frame -> tid -> cpu bool mask_256 (last W_MAX+5 frames only)

    emitted_rows: list[tuple] = []
    island_logs: list[dict] = []
    amodal_samples = {"frames": [], "features": [], "modal_boxes": [], "img_wh": []}
    telemetry = {
        "quarantined_writes": 0,
        "clean_writes": 0,
        "lost_reid_recoveries": 0,
        "births": 0,
        "islands_opened": 0,
        "islands_evaluated": 0,
        "islands_swapped": 0,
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
        t = idx_0 + 1  # 1-based DanceTrack frame index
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

        # Non-finite sanity check
        if not torch.isfinite(vision_feats[-1]).all():
            telemetry["non_finite_events"] += 1
            raise RuntimeError(f"Non-finite backbone feature at {seq} frame {t}")

        if cfg.use_m2:
            backbone_buf[t] = (vision_feats, vision_pos_embeds, feat_sizes)
            rgb_buf[t] = rgb_f
        elif models.dino is not None:
            rgb_buf[t] = rgb_f  # keep single current frame only

        # 1. Propagate ONLY non-LOST alive tracks WITHOUT encoding memory yet (BATCHED!)
        live_tids = sorted(tid for tid, tr in tracks.items() if tr.state in ("RELIABLE", "CONTESTED_OCCLUDED"))
        lost_tids_all = sorted(tid for tid, tr in tracks.items() if tr.state == "LOST")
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
            )

        # 2. Pixel-exclusive arbitration & raw mask telemetry across live tracks
        K = len(live_tids)
        raw_masks = {}
        excl_masks = {}
        prop_boxes = {}
        if K > 0:
            lr_stack = torch.cat([prop_outs[tid]["pred_masks"] for tid in live_tids], dim=0)[:, 0]  # (K, 256, 256)
            winner = torch.argmax(lr_stack, dim=0)
            raw_bool = lr_stack > 0
            raw_areas = raw_bool.flatten(1).sum(dim=1).detach().cpu().numpy().astype(np.float32)

            # Pairwise overlap matrix (K, K)
            flat_r = raw_bool.flatten(1).to(torch.float32)
            inter_mat = (flat_r @ flat_r.T).detach().cpu().numpy()
            min_areas = np.maximum(1.0, np.minimum(raw_areas[:, None], raw_areas[None, :]))
            miou_mat = inter_mat / min_areas
            np.fill_diagonal(miou_mat, 0.0)

            for i, tid in enumerate(live_tids):
                tr = tracks[tid]
                r_i = raw_bool[i]
                ex_i = r_i & (winner == i)
                raw_masks[tid] = r_i
                excl_masks[tid] = ex_i
                tr.cur_ell = float(prop_outs[tid]["object_score_logits"].item())
                r_cnt = max(float(raw_areas[i]), 1.0)
                ex_cnt = float(ex_i.sum().item())
                tr.cur_nu = ex_cnt / r_cnt if raw_areas[i] > 0 else 0.0
                # Max pairwise overlap weighted cleanly when competitor wins
                tr.cur_miou = float(miou_mat[i].max()) if K > 1 else 0.0

                use_m = ex_i if cfg.use_m1 else r_i
                mbox = _mask_to_box_orig(use_m, img_wh)
                if mbox is None and raw_areas[i] >= 16 and not cfg.use_m1:
                    mbox = _mask_to_box_orig(r_i, img_wh)
                tr.last_modal_box = mbox
                if mbox is not None:
                    prop_boxes[tid] = mbox
                    pred_b = tr.motion.predict_at(t, img_wh)
                    tr.cur_smot = _single_iou(mbox, pred_b)
                else:
                    tr.cur_smot = 0.0

        # 3. Two-stage Hungarian track-to-detection matching (high-conf first, then low-conf recovery)
        high_mask = dets_all[:, 4] >= cfg.tau_det
        low_mask = (dets_all[:, 4] >= cfg.tau_det_low) & (~high_mask)
        dets_hi = dets_all[high_mask]
        dets_lo = dets_all[low_mask]

        for tid in live_tids:
            tracks[tid].matched_det_box = None
            tracks[tid].matched_det_conf = 0.0

        matched_hi_dets = set()
        matched_tids = set()

        def match_stage(cand_tids: list[int], dets_sub: np.ndarray, used_det_set: set[int] | None = None) -> None:
            if not cand_tids or len(dets_sub) == 0:
                return
            t_boxes = np.stack([prop_boxes.get(tid, tracks[tid].motion.predict_at(t, img_wh)) for tid in cand_tids], axis=0)
            b_iou = _box_iou_np(t_boxes, dets_sub[:, :4])
            m_tensors = torch.stack(
                [
                    (excl_masks[tid] if (cfg.use_m1 and int(excl_masks[tid].sum().item()) >= 16) else raw_masks[tid])
                    for tid in cand_tids
                ],
                dim=0,
            )
            mb_iou, _ = _integral_mask_overlap(m_tensors, dets_sub[:, :4], img_wh)
            # Hybrid affinity + motion fallback when SAM2 mask briefly shrunk
            sim = np.maximum(0.5 * mb_iou + 0.5 * b_iou, 0.85 * b_iou)
            ri, ci = linear_sum_assignment(1.0 - sim)
            for r, c in zip(ri, ci):
                if sim[r, c] >= cfg.tau_match:
                    tid = cand_tids[r]
                    tracks[tid].matched_det_box = dets_sub[c, :4].copy()
                    tracks[tid].matched_det_conf = float(dets_sub[c, 4])
                    tracks[tid].last_score = float(dets_sub[c, 4])
                    matched_tids.add(tid)
                    if used_det_set is not None:
                        used_det_set.add(c)

        active_non_lost = list(live_tids)
        match_stage(active_non_lost, dets_hi, matched_hi_dets)
        rem_non_lost = [tid for tid in active_non_lost if tid not in matched_tids]
        match_stage(rem_non_lost, dets_lo, None)
        for tid in active_non_lost:
            if tracks[tid].matched_det_box is not None:
                tracks[tid].unmatched_det_frames = 0
            else:
                tracks[tid].unmatched_det_frames += 1

        # 4. Update track lifecycle, M1 Clean-Anchor LOST Re-Detection, & Unmatched Newborn Spawns
        unmatched_hi_idx = [i for i in range(len(dets_hi)) if i not in matched_hi_dets]
        unmatched_hi = dets_hi[unmatched_hi_idx] if unmatched_hi_idx else np.zeros((0, 5), dtype=np.float32)

        # Union foreground mask currently occupied by alive non-LOST tracks
        valid_occ = [
            (excl_masks[tid] if cfg.use_m1 else raw_masks[tid])
            for tid in live_tids
            if tracks[tid].last_modal_box is not None and tracks[tid].unmatched_det_frames <= 2
        ]
        union_occ = torch.any(torch.stack(valid_occ, dim=0), dim=0) if valid_occ else None

        # M1 Clean-Anchor Re-Detection for LOST tracks BEFORE spawning new IDs
        lost_tids = lost_tids_all
        reid_recovered_dets = set()
        if cfg.use_m1 and lost_tids and len(unmatched_hi) > 0 and models.dino is not None:
            if t not in dino_buf:
                dino_buf[t] = models.extract_dino_grid(rgb_f)
            dgrid = dino_buf[t]
            score_mat = np.full((len(lost_tids), len(unmatched_hi)), -1.0, dtype=np.float32)
            det_feats = []
            for di in range(len(unmatched_hi)):
                det_feats.append(models.pool_mask_feature(dgrid, box_orig=unmatched_hi[di, :4], img_wh=img_wh, occ_mask_256=union_occ))
            for li, tid in enumerate(lost_tids):
                tr = tracks[tid]
                if tr.dino_anchor is None:
                    continue
                pred_b = tr.motion.predict_at(t, img_wh)
                pcx, pcy = 0.5 * (pred_b[0] + pred_b[2]), 0.5 * (pred_b[1] + pred_b[3])
                gap = max(1, t - tr.motion.last_t)
                max_dist = tr.roll_w * 1.8 + 18.0 * gap
                for di in range(len(unmatched_hi)):
                    db = unmatched_hi[di, :4]
                    dcx, dcy = 0.5 * (db[0] + db[2]), 0.5 * (db[1] + db[3])
                    dist = float(np.hypot(dcx - pcx, dcy - pcy))
                    if dist > max_dist or det_feats[di] is None:
                        continue
                    cos_a = float(np.clip(np.dot(tr.dino_anchor, det_feats[di]), 0.0, 1.0))
                    m_sc = float(np.exp(-dist / max(tr.roll_w * 1.5, 25.0)))
                    score_mat[li, di] = 0.65 * cos_a + 0.35 * m_sc

            ri, ci = linear_sum_assignment(-score_mat)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for r, c in zip(ri, ci):
                    if score_mat[r, c] >= cfg.tau_reid:
                        tid = lost_tids[r]
                        tr = tracks[tid]
                        db = unmatched_hi[c, :4].copy()
                        pt = _box_to_point_inputs(db, img_wh, device)
                        out = sam.track_step(
                            frame_idx=t,
                            is_init_cond_frame=True,
                            current_vision_feats=vision_feats,
                            current_vision_pos_embeds=vision_pos_embeds,
                            feat_sizes=feat_sizes,
                            point_inputs=pt,
                            mask_inputs=None,
                            output_dict=_build_step_output_dict_m1(tr, t),
                            num_frames=causal_num_frames,
                            track_in_reverse=False,
                            run_mem_encoder=False,
                            prev_sam_mask_logits=None,
                        )
                        prop_outs[tid] = out
                        rmask = out["pred_masks"][0, 0] > 0
                        raw_masks[tid] = rmask
                        excl_masks[tid] = rmask & (~union_occ if union_occ is not None else torch.ones_like(rmask))
                        tmp_mb = _mask_to_box_orig(excl_masks[tid], img_wh)
                        tr.last_modal_box = tmp_mb if tmp_mb is not None else db.copy()
                        tr.matched_det_box = db
                        tr.matched_det_conf = float(unmatched_hi[c, 4])
                        tr.last_score = float(unmatched_hi[c, 4])
                        tr.cur_ell = float(out["object_score_logits"].item())
                        tr.cur_nu = 1.0
                        tr.cur_miou = 0.0
                        tr.lost_frames = 0
                        tr.state = "RELIABLE"
                        tr.motion.update(tr.last_modal_box, t, clean=True)
                        reid_recovered_dets.add(c)
                        telemetry["lost_reid_recoveries"] += 1

        # Evaluate track lifecycle state updates & selective memory encoding (M1 vs S0)
        newborn_tids = []
        # Update union_occ if any reid recovered
        occ_fracs = _occ_box_fraction(union_occ, unmatched_hi[:, :4] if len(unmatched_hi) else np.zeros((0, 4)), img_wh)

        if len(unmatched_hi) > 0:
            active_boxes_all = (
                np.stack([prop_boxes[tid] for tid in prop_boxes], axis=0)
                if prop_boxes
                else np.zeros((0, 4), dtype=np.float32)
            )
            max_box_ious = _box_iou_np(unmatched_hi[:, :4], active_boxes_all).max(axis=1) if len(active_boxes_all) else np.zeros((len(unmatched_hi),))
            for di in range(len(unmatched_hi)):
                if di in reid_recovered_dets:
                    continue
                db = unmatched_hi[di, :4]
                area = float((db[2] - db[0]) * (db[3] - db[1]))
                if area < cfg.min_box_area:
                    continue
                if occ_fracs[di] >= cfg.tau_new or max_box_ious[di] >= 0.45:
                    continue
                # Spawn newborn track via SAM 2.1 box prompt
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
                    tmp_mb = _mask_to_box_orig(exmask, img_wh)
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
                    hr = out["pred_masks_high_res"]
                    mf, mp = sam._encode_new_memory(
                        current_vision_feats=vision_feats,
                        feat_sizes=feat_sizes,
                        pred_masks_high_res=hr,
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

        # 5. State transitions, duplicate ghost suppression, Quality Reconstruction, & Memory Hygiene
        # Suppress obvious duplicate tracks collapsed onto an already-matched sibling (same dancer)
        dup_lost = set()
        cand_emit = [tid for tid in live_tids if tracks[tid].last_modal_box is not None]
        for ii in range(len(cand_emit)):
            ti = cand_emit[ii]
            for jj in range(ii + 1, len(cand_emit)):
                tj = cand_emit[jj]
                if _single_iou(tracks[ti].last_modal_box, tracks[tj].last_modal_box) >= 0.72:
                    if tracks[ti].matched_det_box is not None and tracks[tj].matched_det_box is None:
                        dup_lost.add(tj)
                    elif tracks[tj].matched_det_box is not None and tracks[ti].matched_det_box is None:
                        dup_lost.add(ti)
                    elif tracks[ti].matched_det_box is None and tracks[tj].matched_det_box is None:
                        dup_lost.add(tj)

        # Increment LOST gap for already-LOST tracks that were NOT recovered this frame
        for tid in lost_tids_all:
            tr = tracks[tid]
            if tr.state == "LOST":
                tr.lost_frames += 1
                if tr.lost_frames > cfg.t_lost:
                    tr.state = "TERMINATED"

        to_encode_s0 = []
        to_encode_m1 = []
        for tid in live_tids:
            tr = tracks[tid]
            if tid in dup_lost:
                tr.lost_frames += 1
                tr.state = "TERMINATED" if tr.lost_frames > cfg.t_lost else "LOST"
                continue

            has_mask = tr.last_modal_box is not None and tr.cur_ell > 0.0
            # Quality Reconstruction: if matched to high-conf YOLOX det but SAM2 mask collapsed/drifted, re-prompt
            if tr.matched_det_box is not None and tr.matched_det_conf >= cfg.tau_det:
                m_det_iou = _single_iou(tr.last_modal_box, tr.matched_det_box) if tr.last_modal_box is not None else 0.0
                need_qr = (not has_mask) or (cfg.use_m1 and m_det_iou < 0.25 and tr.cur_miou < cfg.tau_occ)
                if need_qr:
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
                        tr.cur_nu = float(excl_masks[tid].sum().item()) / max(float(rm.sum().item()), 1.0) if int(rm.sum().item()) > 0 else 1.0
                        tr.cur_miou = 0.0
                        has_mask = tr.last_modal_box is not None

            # Ghost suppression: pause into LOST if unmatched by detector > 2 frames
            if tr.unmatched_det_frames > 2:
                tr.lost_frames += 1
                tr.state = "TERMINATED" if tr.lost_frames > cfg.t_lost else "LOST"
                continue

            if not cfg.use_m1:
                if has_mask:
                    tr.lost_frames = 0
                    tr.state = "RELIABLE" if tr.unmatched_det_frames == 0 else "CONTESTED_OCCLUDED"
                    tr.motion.update(tr.last_modal_box, t, clean=(tr.unmatched_det_frames == 0))
                    if tr.unmatched_det_frames == 0:
                        to_encode_s0.append(tid)
                elif tr.matched_det_box is not None:
                    tr.lost_frames = 0
                    tr.state = "CONTESTED_OCCLUDED"
                    tr.last_modal_box = tr.matched_det_box.copy()
                    tr.motion.update(tr.last_modal_box, t, clean=True)
                else:
                    tr.lost_frames += 1
                    tr.state = "TERMINATED" if tr.lost_frames > cfg.t_lost else "LOST"
            else:
                area_now = float(excl_masks[tid].sum().item()) if tid in excl_masks else 0.0
                if not has_mask or area_now < 16.0:
                    tr.lost_frames += 1
                    tr.state = "TERMINATED" if tr.lost_frames > cfg.t_lost else "LOST"
                else:
                    tr.lost_frames = 0
                    is_clean = (
                        tr.unmatched_det_frames == 0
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
                        tr.motion.update(tr.last_modal_box, t, clean=(tr.matched_det_box is not None and tr.cur_nu >= 0.65))
                        telemetry["quarantined_writes"] += 1

        # Execute batched non-overlapping memory encoding for approved tracks ONLY
        encode_list = to_encode_s0 if not cfg.use_m1 else to_encode_m1
        if encode_list:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                B_e = len(encode_list)
                hr_batch = torch.cat([prop_outs[tid]["pred_masks_high_res"] for tid in encode_list], dim=0)
                if B_e > 1:
                    hr_batch = sam._apply_non_overlapping_constraints(hr_batch)
                sc_batch = torch.cat([prop_outs[tid]["object_score_logits"] for tid in encode_list], dim=0)
                mf_batch, mp_batch = sam._encode_new_memory(
                    current_vision_feats=[vision_feats[-1].expand(-1, B_e, -1)],
                    feat_sizes=feat_sizes[-1:],
                    pred_masks_high_res=hr_batch,
                    object_score_logits=sc_batch,
                    is_mask_from_pts=False,
                )
                for idx_e, tid in enumerate(encode_list):
                    tr = tracks[tid]
                    out = prop_outs[tid]
                    entry = _pack_mem_entry(
                        out,
                        mf_batch[idx_e : idx_e + 1],
                        [p[idx_e : idx_e + 1] for p in mp_batch],
                    )
                    if not cfg.use_m1:
                        tr.fifo_slots[t] = entry
                        _prune_fifo_s0(tr, t)
                    else:
                        sig_e = 1.0 / (1.0 + np.exp(-np.clip(tr.cur_ell / 3.0, -8.0, 8.0)))
                        qual = float(sig_e * tr.cur_nu * (0.5 + 0.5 * tr.cur_smot))
                        _add_reliable_slot(tr, t, qual, entry, max_slots=6)
                        # Clean anchor quality refresh if super-clean & det-confirmed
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
                del hr_batch, sc_batch, mf_batch, mp_batch
        prop_outs.clear()

        # Garbage-collect TERMINATED tracks immediately to guarantee constant O(N_t) VRAM
        dead = [tid for tid, tr in tracks.items() if tr.state == "TERMINATED"]
        for tid in dead:
            tracks.pop(tid, None)

        # Build buffered emission record for frame t
        bf = BufferedFrame(t=t, img_wh=img_wh, dets=dets_all)
        alive_emit = [
            tid for tid, tr in tracks.items()
            if tr.state in ("RELIABLE", "CONTESTED_OCCLUDED") and tr.last_modal_box is not None
        ]
        # Precompute top-1 overlapping neighbor box per track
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
            rec = {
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
            bf.records[tid] = rec

        if cfg.use_m2:
            history_masks[t] = {tid: excl_masks[tid].detach().cpu() for tid in alive_emit}

            # Detect interacting pairs for Contact Islands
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

            # Merge/open active islands
            if interacting:
                # Extract connected components
                visited = set()
                for root_tid in sorted(interacting):
                    if root_tid in visited:
                        continue
                    comp = set()
                    stack = [root_tid]
                    while stack:
                        u = stack.pop()
                        if u in visited:
                            continue
                        visited.add(u)
                        comp.add(u)
                        stack.extend(edges[u] - visited)
                    if len(comp) < 2:
                        continue
                    # Merge with existing island if overlapping
                    merged = None
                    for isl in active_islands:
                        if isl.tids & comp:
                            isl.tids |= comp
                            merged = isl
                            break
                    if merged is None and t > 1:
                        # Find clean pre-contact anchor frame within [max(1, t-5), t-1] present in history_masks
                        t_pre = max(1, t - 1)
                        tracks_pre = {}
                        for f_cand in range(t - 1, max(0, t - 6), -1):
                            hmasks = history_masks.get(f_cand)
                            if hmasks is None:
                                continue
                            # Check corresponding BufferedFrame
                            bf_cand = next((b for b in frame_buf if b.t == f_cand), None)
                            if bf_cand is None:
                                continue
                            if all(
                                (u in hmasks and u in bf_cand.records and bf_cand.records[u]["nu"] >= 0.60)
                                for u in comp
                            ):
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
                            active_islands.append(ActiveIsland(tracks_at_pre=tracks_pre, t_pre=t_pre, t_start=t, tids=comp))
                            telemetry["islands_opened"] += 1

            # Check closure of active islands (all separated & RELIABLE OR reached W_max - 2)
            still_open = []
            for isl in active_islands:
                dur = t - isl.t_pre
                present = [u for u in isl.tracks_at_pre if u in bf.records]
                separated = False
                if len(present) >= 2 and all(tracks[u].state == "RELIABLE" and tracks[u].cur_nu >= 0.70 and tracks[u].cur_ell >= 2.0 for u in present):
                    max_pair_iou = 0.0
                    for ii in range(len(present)):
                        for jj in range(ii + 1, len(present)):
                            max_pair_iou = max(max_pair_iou, _single_iou(emit_boxes[present[ii]], emit_boxes[present[jj]]))
                    separated = max_pair_iou < 0.10
                hit_cap = dur >= (cfg.w_max - 2)

                if separated or hit_cap:
                    if len(present) >= 2 and models.dino is not None:
                        if t not in dino_buf:
                            dino_buf[t] = models.extract_dino_grid(rgb_f)
                        dgrid_post = dino_buf[t]
                        for u in present:
                            if bf.records[u]["dino"] is None:
                                bf.records[u]["dino"] = models.pool_mask_feature(dgrid_post, mask_256=excl_masks[u])
                        perm, bwd_boxes, isl_diag = _run_backward_island(
                            models=models,
                            island=isl,
                            t_post=t,
                            backbone_buf=backbone_buf,
                            dino_buf=dino_buf,
                            post_records=bf.records,
                            post_tracks=tracks,
                            img_wh=img_wh,
                            cfg=cfg,
                            rng_frames=total_frames,
                        )
                        telemetry["islands_evaluated"] += 1
                        island_logs.append(isl_diag)
                        if perm:
                            telemetry["islands_swapped"] += 1
                            # Apply permutation i_pre -> j_post = perm[i_pre]:
                            # Track j_post's spatial state & trajectories inside (t_pre, t_post] actually belong to identity i_pre!
                            inv_perm = {j_post: i_pre for i_pre, j_post in perm.items()}
                            # 1) Rewrite buffered frames (t_pre, t]
                            for buf_f in frame_buf:
                                if buf_f.t <= isl.t_pre:
                                    continue
                                new_recs = {}
                                for old_tid, rec_val in buf_f.records.items():
                                    if old_tid in inv_perm:
                                        true_tid = inv_perm[old_tid]
                                        if old_tid in bwd_boxes and buf_f.t in bwd_boxes[old_tid]:
                                            rec_val = dict(rec_val)
                                            rec_val["modal_box"] = bwd_boxes[old_tid][buf_f.t].copy()
                                        new_recs[true_tid] = rec_val
                                    else:
                                        new_recs[old_tid] = rec_val
                                buf_f.records = new_recs
                            # Rewrite current bf.records too
                            new_cur = {}
                            for old_tid, rec_val in bf.records.items():
                                if old_tid in inv_perm:
                                    new_cur[inv_perm[old_tid]] = rec_val
                                else:
                                    new_cur[old_tid] = rec_val
                            bf.records = new_cur

                            # Update history_masks inside (t_pre, t] so downstream islands see swapped identities
                            for hf in range(isl.t_pre + 1, t + 1):
                                hm = history_masks.get(hf)
                                if hm is None:
                                    continue
                                new_hm = {}
                                for old_tid, mask_t in hm.items():
                                    new_hm[inv_perm.get(old_tid, old_tid)] = mask_t
                                history_masks[hf] = new_hm

                            # 2) STATEFUL SYNC at t_post: assign identity tid, anchor & stats from i_pre onto j_post's live spatial track
                            snap_tr = {tid_k: tracks[tid_k] for tid_k in perm if tid_k in tracks}
                            saved_anchors = {
                                i_pre: (
                                    snap_tr[i_pre].cond_anchor,
                                    snap_tr[i_pre].dino_anchor,
                                    snap_tr[i_pre].birth_t,
                                    snap_tr[i_pre].roll_w,
                                    snap_tr[i_pre].roll_h,
                                    snap_tr[i_pre].roll_area,
                                )
                                for i_pre in perm
                                if i_pre in snap_tr
                            }
                            for i_pre, j_post in perm.items():
                                if j_post not in snap_tr or i_pre not in saved_anchors:
                                    continue
                                live_tr = snap_tr[j_post]
                                c_anc, d_anc, b_t, rw, rh, ra = saved_anchors[i_pre]
                                live_tr.tid = i_pre
                                live_tr.cond_anchor = c_anc
                                live_tr.dino_anchor = d_anc
                                live_tr.birth_t = b_t
                                live_tr.roll_w, live_tr.roll_h, live_tr.roll_area = rw, rh, ra
                                tracks[i_pre] = live_tr
                else:
                    still_open.append(isl)
            active_islands = still_open

            frame_buf.append(bf)
            # Emit frames outside causal latency window <= t - cfg.w_max
            while frame_buf and (t - frame_buf[0].t) >= cfg.w_max:
                emit_buffered(frame_buf.popleft(), t)

            # Prune rolling GPU/CPU frame buffers strictly <= t - w_max - 2
            cutoff = t - cfg.w_max - 2
            for buf in (backbone_buf, dino_buf, rgb_buf, history_masks):
                old_f = [kf for kf in buf if kf < cutoff]
                for kf in old_f:
                    buf.pop(kf, None)
        else:
            # Strictly online S0 / S1: zero buffering delay, emit frame t immediately!
            emit_buffered(bf, t)
            dino_buf.clear()
            rgb_buf.clear()

    # Flush any remaining buffered frames cleanly at end of stream
    while frame_buf:
        emit_buffered(frame_buf.popleft(), total_frames)

    elapsed = time.perf_counter() - t_wall0
    peak_vram_gib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
    fps = float(total_frames / max(elapsed, 1e-6))

    # Free sequence buffers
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
