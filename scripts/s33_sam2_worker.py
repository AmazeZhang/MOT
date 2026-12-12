"""Persistent SAM 2.1 Large short-window arbitrator subprocess worker (runs in envs/sam2)."""

from collections import OrderedDict
import json
import os
os.environ.setdefault("TQDM_DISABLE", "1")
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

from s33_common import SAM2_CONFIG, SAM2_WEIGHT, sha


IMG_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMG_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


def load_norm_image(path: Path, image_size: int) -> torch.Tensor:
    with Image.open(path) as pil:
        rgb = pil.convert("RGB").resize((image_size, image_size))
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return (t - IMG_MEAN) / IMG_STD


class CausalFrameStore:
    """Strictly causal lazy frame list for frames [t_pre .. t_cur] never accessing > t_cur."""

    def __init__(self, img_dir: Path, digits: int, t_pre: int, image_size: int, host_cache: OrderedDict):
        self.img_dir = img_dir
        self.digits = digits
        self.t_pre = t_pre
        self.image_size = image_size
        self.host_cache = host_cache
        self.length = 0

    def set_end(self, t_cur: int):
        self.length = max(0, t_cur - self.t_pre + 1)

    def __len__(self):
        return self.length

    def __getitem__(self, rel_idx: int) -> torch.Tensor:
        if rel_idx < 0 or rel_idx >= self.length:
            raise IndexError(f"CausalFrameStore index out of bounds: {rel_idx} vs {self.length}")
        abs_frame = self.t_pre + rel_idx
        cached = self.host_cache.get(abs_frame)
        if cached is not None:
            self.host_cache.move_to_end(abs_frame)
            return cached
        path = self.img_dir / f"{abs_frame:0{self.digits}d}.jpg"
        tensor = load_norm_image(path, self.image_size)
        self.host_cache[abs_frame] = tensor
        while len(self.host_cache) > 48:
            self.host_cache.popitem(last=False)
        return tensor


def build_cached_predictor():
    from sam2.build_sam import build_sam2_video_predictor

    expected_sha = "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318"
    if not SAM2_WEIGHT.is_file() or sha(SAM2_WEIGHT) != expected_sha:
        raise RuntimeError(f"SAM 2.1 Large weight missing or SHA mismatch: {SAM2_WEIGHT}")
    predictor = build_sam2_video_predictor(SAM2_CONFIG, str(SAM2_WEIGHT), device="cuda")
    predictor.fill_hole_area = 0
    predictor.eval()
    return predictor


def compute_mask_box_matrices(masks_gpu: torch.Tensor, det_boxes: np.ndarray, h: int, w: int):
    """Compute mask_iou (K, M), mask_cov (K, M), mask_areas (K,) using integer-clipped masks on GPU."""
    k_cnt = int(masks_gpu.shape[0])
    m_cnt = int(len(det_boxes))
    areas = masks_gpu.flatten(1).sum(dim=1).float().cpu().numpy().tolist()
    iou = np.zeros((k_cnt, m_cnt), dtype=np.float32)
    cov = np.zeros((k_cnt, m_cnt), dtype=np.float32)
    if k_cnt == 0 or m_cnt == 0:
        return iou.tolist(), cov.tolist(), areas

    for m, box in enumerate(det_boxes):
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        ax = max(0, min(w - 1, int(np.floor(x1))))
        ay = max(0, min(h - 1, int(np.floor(y1))))
        bx = max(ax + 1, min(w, int(np.ceil(x2))))
        by = max(ay + 1, min(h, int(np.ceil(y2))))
        box_area = float((bx - ax) * (by - ay))
        inters = masks_gpu[:, ay:by, ax:bx].flatten(1).sum(dim=1).float().cpu().numpy()
        for k in range(k_cnt):
            inter = float(inters[k])
            union = max(float(areas[k]) + box_area - inter, 1.0)
            iou[k, m] = inter / union
            cov[k, m] = inter / max(box_area, 1.0)
    return iou.tolist(), cov.tolist(), areas


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    predictor = build_cached_predictor()

    # Attach sequence-local GPU backbone feature cache (keyed by abs_frame <= t_cur).
    gpu_feat_cache = OrderedDict()
    backbone_misses = [0]

    def cached_get_image_feature(inference_state, frame_idx, batch_size):
        abs_frame = int(inference_state["t_pre"]) + int(frame_idx)
        entry = gpu_feat_cache.get(abs_frame)
        if entry is None:
            device = inference_state["device"]
            image = inference_state["images"][frame_idx].to(device).float().unsqueeze(0)
            backbone_out = predictor.forward_image(image)
            gpu_feat_cache[abs_frame] = (image, backbone_out)
            while len(gpu_feat_cache) > 28:
                gpu_feat_cache.popitem(last=False)
            backbone_misses[0] += 1
        else:
            gpu_feat_cache.move_to_end(abs_frame)
            image, backbone_out = entry

        expanded_image = image.expand(batch_size, -1, -1, -1)
        expanded_backbone_out = {
            "backbone_fpn": [feat.expand(batch_size, -1, -1, -1) for feat in backbone_out["backbone_fpn"]],
            "vision_pos_enc": [pos.expand(batch_size, -1, -1, -1) for pos in backbone_out["vision_pos_enc"]],
        }
        features = predictor._prepare_backbone_features(expanded_backbone_out)
        return (expanded_image,) + features

    predictor._get_image_feature = cached_get_image_feature

    seq_cfg = None
    host_cache = OrderedDict()
    active = None  # dict(key=..., state=..., store=..., next_rel=...)
    torch.cuda.reset_peak_memory_stats()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req["cmd"]

        if cmd == "ping":
            sys.stdout.write(json.dumps({"ok": True, "cuda_name": torch.cuda.get_device_name(0)}) + "\n")
            sys.stdout.flush()
            continue

        if cmd == "open_seq":
            seq_cfg = dict(
                seq=req["seq"],
                img_dir=Path(req["img_dir"]),
                digits=int(req["digits"]),
                width=int(req["width"]),
                height=int(req["height"]),
            )
            host_cache.clear()
            gpu_feat_cache.clear()
            active = None
            torch.cuda.reset_peak_memory_stats()
            sys.stdout.write(json.dumps({"ok": True}) + "\n")
            sys.stdout.flush()
            continue

        if cmd == "close":
            sys.stdout.write(json.dumps({"ok": True}) + "\n")
            sys.stdout.flush()
            break

        if cmd == "arbitrate":
            if seq_cfg is None:
                raise RuntimeError("arbitrate called before open_seq")
            t0 = time.perf_counter()
            t_cur = int(req["frame"])
            t_pre = int(req["t_pre"])
            track_ids = [int(x) for x in req["track_ids"]]
            pre_boxes = [list(map(float, b[:4])) for b in req["pre_boxes"]]
            det_boxes = np.asarray(req["det_boxes"], dtype=np.float32).reshape(-1, 4)

            if t_pre > t_cur or (t_cur - t_pre + 1) > 20:
                raise RuntimeError(f"Invalid causal window [{t_pre}, {t_cur}]")

            win_key = (
                seq_cfg["seq"],
                t_pre,
                tuple(track_ids),
                tuple(tuple(round(v, 3) for v in b) for b in pre_boxes),
            )
            miss_before = backbone_misses[0]
            mem_steps = 0

            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                can_step = (
                    active is not None
                    and active["key"] == win_key
                    and active["last_frame"] + 1 == t_cur
                )
                if not can_step:
                    store = CausalFrameStore(
                        seq_cfg["img_dir"],
                        seq_cfg["digits"],
                        t_pre,
                        predictor.image_size,
                        host_cache,
                    )
                    store.set_end(t_cur)
                    state = {
                        "t_pre": t_pre,
                        "images": store,
                        "num_frames": len(store),
                        "offload_video_to_cpu": True,
                        "offload_state_to_cpu": False,
                        "video_height": seq_cfg["height"],
                        "video_width": seq_cfg["width"],
                        "device": predictor.device,
                        "storage_device": predictor.device,
                        "point_inputs_per_obj": {},
                        "mask_inputs_per_obj": {},
                        "cached_features": {},
                        "constants": {},
                        "obj_id_to_idx": OrderedDict(),
                        "obj_idx_to_id": OrderedDict(),
                        "obj_ids": [],
                        "output_dict_per_obj": {},
                        "temp_output_dict_per_obj": {},
                        "frames_tracked_per_obj": {},
                    }
                    # Warm frame 0 and add pre-conflict boxes on frame_idx=0 (== t_pre).
                    predictor._get_image_feature(state, frame_idx=0, batch_size=1)
                    for tid, box in zip(track_ids, pre_boxes):
                        predictor.add_new_points_or_box(
                            state,
                            frame_idx=0,
                            obj_id=tid,
                            box=np.asarray(box, dtype=np.float32),
                        )
                    target_rel = t_cur - t_pre
                    last_masks = None
                    for rel_idx, obj_ids, logits in predictor.propagate_in_video(
                        state, start_frame_idx=0, max_frame_num_to_track=target_rel
                    ):
                        if not torch.isfinite(logits).all():
                            raise RuntimeError(f"Non-finite SAM2 logits in {seq_cfg['seq']} frame {t_pre + rel_idx}")
                        mem_steps += 1
                        if rel_idx == target_rel:
                            last_masks = logits[:, 0] > 0
                    active = dict(key=win_key, state=state, store=store, last_frame=t_cur)
                else:
                    store = active["store"]
                    state = active["state"]
                    store.set_end(t_cur)
                    state["num_frames"] = len(store)
                    target_rel = t_cur - t_pre
                    _, obj_ids, logits = next(
                        predictor.propagate_in_video(
                            state, start_frame_idx=target_rel, max_frame_num_to_track=0
                        )
                    )
                    if not torch.isfinite(logits).all():
                        raise RuntimeError(f"Non-finite SAM2 logits in {seq_cfg['seq']} frame {t_cur}")
                    mem_steps += 1
                    last_masks = logits[:, 0] > 0
                    active["last_frame"] = t_cur

                iou, cov, areas = compute_mask_box_matrices(
                    last_masks, det_boxes, seq_cfg["height"], seq_cfg["width"]
                )

            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            resp = {
                "ok": True,
                "frame": t_cur,
                "t_pre": t_pre,
                "obj_ids": [int(x) for x in obj_ids],
                "iou": iou,
                "cov": cov,
                "mask_areas": areas,
                "backbone_runs": backbone_misses[0] - miss_before,
                "mem_steps": mem_steps,
                "elapsed_ms": elapsed_ms,
                "peak_vram_gib": torch.cuda.max_memory_allocated() / (1024 ** 3),
            }
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue

        raise RuntimeError(f"Unknown SAM2 worker command: {cmd}")


if __name__ == "__main__":
    main()
