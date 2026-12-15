#!/usr/bin/env python3
"""S39-rev2 SAM 3.1 Object Multiplex rollout engine with synchronized prob threshold & configurable batch size."""

import inspect
from pathlib import Path
import shutil
import time
import uuid

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F

from s36_engine import (
    SeqDetections,
    _box_iou_np,
    _integral_mask_overlap,
    _single_iou,
    write_mot_txt,
)
from s39r2_amodal import (
    AmodalRefinerMLP,
    apply_amodal_delta,
    build_amodal_feature,
    build_features_from_cache_npz,
    decode_delta_batch_np,
)
from s39r2_common import RUN, SAM31_CKPT


def _logit_np(prob: np.ndarray) -> np.ndarray:
    p = np.clip(prob.astype(np.float32), 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p)).astype(np.float32)


def _norm_xywh_to_xyxy(boxes_xywh: np.ndarray, img_wh: tuple[int, int]) -> np.ndarray:
    if len(boxes_xywh) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    W, H = float(img_wh[0]), float(img_wh[1])
    x1 = np.clip(boxes_xywh[:, 0] * W, 0.0, W - 2.0)
    y1 = np.clip(boxes_xywh[:, 1] * H, 0.0, H - 2.0)
    x2 = np.clip((boxes_xywh[:, 0] + boxes_xywh[:, 2]) * W, x1 + 2.0, W)
    y2 = np.clip((boxes_xywh[:, 1] + boxes_xywh[:, 3]) * H, y1 + 2.0, H)
    return np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32)


def _match_yolox_detections(
    modal_boxes: np.ndarray,
    ex_masks_gpu: torch.Tensor,
    dets_all: np.ndarray,
    img_wh: tuple[int, int],
    tau_det: float = 0.50,
    tau_det_low: float = 0.20,
    tau_match: float = 0.22,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match SAM 3.1 objects on a single frame against frozen train40 YOLOX-X boxes."""
    K = len(modal_boxes)
    det_boxes = np.zeros((K, 4), dtype=np.float32)
    has_det = np.zeros((K,), dtype=np.uint8)
    det_conf = np.zeros((K,), dtype=np.float32)
    if K == 0 or len(dets_all) == 0:
        return det_boxes, has_det, det_conf

    m256 = (
        F.interpolate(ex_masks_gpu.unsqueeze(1).float(), size=(256, 256), mode="nearest").squeeze(1) > 0.5
    )

    high_mask = dets_all[:, 4] >= tau_det
    low_mask = (dets_all[:, 4] >= tau_det_low) & (~high_mask)
    dets_hi = dets_all[high_mask]
    dets_lo = dets_all[low_mask]

    unmatched_obj = list(range(K))
    if len(dets_hi) > 0:
        b_iou = _box_iou_np(modal_boxes, dets_hi[:, :4])
        mb_iou, _ = _integral_mask_overlap(m256, dets_hi[:, :4], img_wh)
        sim = np.maximum(0.5 * mb_iou + 0.5 * b_iou, 0.85 * b_iou)
        ri, ci = linear_sum_assignment(1.0 - sim)
        matched_set = set()
        for r, c in zip(ri, ci):
            if sim[r, c] >= tau_match:
                det_boxes[r] = dets_hi[c, :4]
                has_det[r] = 1
                det_conf[r] = float(dets_hi[c, 4])
                matched_set.add(r)
        unmatched_obj = [i for i in range(K) if i not in matched_set]

    if unmatched_obj and len(dets_lo) > 0:
        sub_boxes = modal_boxes[unmatched_obj]
        sub_masks = m256[unmatched_obj]
        b_iou = _box_iou_np(sub_boxes, dets_lo[:, :4])
        mb_iou, _ = _integral_mask_overlap(sub_masks, dets_lo[:, :4], img_wh)
        sim = np.maximum(0.5 * mb_iou + 0.5 * b_iou, 0.85 * b_iou)
        ri, ci = linear_sum_assignment(1.0 - sim)
        for r, c in zip(ri, ci):
            if sim[r, c] >= tau_match:
                oidx = unmatched_obj[r]
                det_boxes[oidx] = dets_lo[c, :4]
                has_det[oidx] = 1
                det_conf[oidx] = float(dets_lo[c, 4])

    return det_boxes, has_det, det_conf


def emit_arm_from_cache(cache_npz_path: Path, arm: str, amodal_ckpt: str = "") -> list[tuple]:
    """Deterministically emit M31_A0 / M31_A1 / M31_A2 rows from cached SAM 3.1 rollout .npz."""
    npz = np.load(cache_npz_path)
    frames = npz["frames"]
    tids = npz["tids"]
    modals = npz["modal_boxes"].astype(np.float32)
    scores = npz["scores"].astype(np.float32)
    img_wh = (int(npz["img_wh"][0]), int(npz["img_wh"][1]))

    if arm == "M31_A0_NATIVE_SAM31":
        boxes = modals
    elif arm == "M31_A1_RULE_CTRL":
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
    elif arm in ("M31_A2_M3_ZERO_SHOT_SAM2", "M31_A2_M3_INDOMAIN"):
        assert amodal_ckpt, f"amodal_ckpt required for {arm}"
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


class Sam31MultiplexEngine:
    """Wrapper around official SAM 3.1 Object Multiplex predictor with synchronized threshold & batch size."""

    def __init__(
        self,
        device: torch.device,
        ckpt_path: Path = SAM31_CKPT,
        amodal_ckpt: str = "",
        max_num_objects: int = 128,
        multiplex_count: int = 16,
        prob_thresh: float = 0.50,
        batch_size: int = 2,
    ):
        from sam3.model_builder import build_sam3_multiplex_video_predictor

        self.device = device
        self.ckpt_path = Path(ckpt_path)
        self.prob_thresh = float(prob_thresh)
        self.batch_size = int(batch_size)
        self.predictor = build_sam3_multiplex_video_predictor(
            checkpoint_path=str(self.ckpt_path),
            max_num_objects=int(max_num_objects),
            multiplex_count=int(multiplex_count),
            use_fa3=False,
            use_rope_real=True,
            compile=False,
            warm_up=False,
            default_output_prob_thresh=self.prob_thresh,
            async_loading_frames=True,
        )
        # Synchronize effective detector & birth thresholds because Sam3MultiplexTracking.propagate_in_video
        # accepts output_prob_thresh without applying it to det_keep or new_det_thresh.
        self.predictor.model.score_threshold_detection = self.prob_thresh
        self.predictor.model.new_det_thresh = max(0.65, self.prob_thresh)
        self.predictor.model.batched_grounding_batch_size = self.batch_size
        self.predictor.model.postprocess_batch_size = self.batch_size
        # Enable built-in CPU output offload on the inner VideoTrackingMultiplex tracker to prevent dense-crowd OOM.
        inner_tracker = getattr(getattr(self.predictor.model, "tracker", None), "model", None)
        if inner_tracker is not None and hasattr(inner_tracker, "offload_output_to_cpu_for_eval"):
            inner_tracker.offload_output_to_cpu_for_eval = True
        # Guard upstream video_tracking_multiplex_demo.py:2571 bug where removing one object clears all
        # cond_frame_outputs and calls _reset_tracking_results even when another surviving object remains in the bucket.
        if inner_tracker is not None and hasattr(inner_tracker, "remove_objects") and hasattr(inner_tracker, "_reset_tracking_results"):
            orig_remove_objects = inner_tracker.remove_objects
            orig_reset_tracking = inner_tracker._reset_tracking_results

            def _safe_remove_objects(inference_state, obj_ids, *a, **kw):
                surviving = set(inference_state.get("obj_ids", [])) - set(int(x) for x in obj_ids)
                if not surviving:
                    return orig_remove_objects(inference_state, obj_ids, *a, **kw)
                inner_tracker._reset_tracking_results = lambda _st: None
                try:
                    res = orig_remove_objects(inference_state, obj_ids, *a, **kw)
                finally:
                    inner_tracker._reset_tracking_results = orig_reset_tracking
                od = inference_state.get("output_dict", {})
                if inference_state.get("obj_ids") and len(od.get("cond_frame_outputs", {})) == 0:
                    nco = od.get("non_cond_frame_outputs", {})
                    if nco:
                        inp_frames = set()
                        for mdict in inference_state.get("mask_inputs_per_obj", {}).values():
                            inp_frames.update(mdict.keys())
                        for pdict in inference_state.get("point_inputs_per_obj", {}).values():
                            inp_frames.update(pdict.keys())
                        inp_nco = inp_frames & set(nco.keys())
                        f_prom = min(inp_nco) if inp_nco else min(nco.keys())
                        od["cond_frame_outputs"][f_prom] = nco.pop(f_prom)
                        if f_prom in inp_frames:
                            cfi = inference_state.get("consolidated_frame_inds", {})
                            cfi.get("non_cond_frame_outputs", set()).discard(f_prom)
                            cfi.get("cond_frame_outputs", set()).add(f_prom)
                        for o_od in inference_state.get("output_dict_per_obj", {}).values():
                            o_nco = o_od.get("non_cond_frame_outputs", {})
                            if f_prom in o_nco:
                                o_od["cond_frame_outputs"][f_prom] = o_nco.pop(f_prom)
                return res

            inner_tracker.remove_objects = _safe_remove_objects

        orig_init = self.predictor.model.init_state
        if "offload_state_to_cpu" not in inspect.signature(orig_init).parameters:
            def _compat_init_state(*a, offload_state_to_cpu=False, **kw):
                return orig_init(*a, **kw)
            self.predictor.model.init_state = _compat_init_state

        self.amodal_mlp: AmodalRefinerMLP | None = None
        if amodal_ckpt:
            ckpt = torch.load(amodal_ckpt, map_location="cpu", weights_only=True)
            mlp = AmodalRefinerMLP()
            mlp.load_state_dict(ckpt["state_dict"])
            mlp.to(device).eval()
            self.amodal_mlp = mlp

    def run_sequence(
        self,
        img_root: Path,
        det_root: Path,
        seq: str,
        text_prompt: str = "person",
        max_frames: int | None = None,
        use_rule_ctrl: bool = False,
        use_amodal_mlp: bool = False,
        save_cache_path: Path | None = None,
        offload_video_to_cpu: bool = True,
    ) -> dict:
        img_dir = Path(img_root) / seq / "img1"
        det_reader = SeqDetections(Path(det_root) / seq)
        resource_dir = img_dir
        trunc_dir: Path | None = None
        if max_frames is not None:
            imgs_sorted = sorted(
                p for p in img_dir.iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg", ".png") and not p.name.startswith("._")
            )
            if int(max_frames) < len(imgs_sorted):
                base_tmp = save_cache_path.parent if save_cache_path is not None else (RUN / "_trunc_frames")
                trunc_dir = base_tmp / f"_trunc_{seq}_{max_frames}_{uuid.uuid4().hex[:8]}"
                trunc_dir.mkdir(parents=True, exist_ok=True)
                for p in imgs_sorted[: int(max_frames)]:
                    (trunc_dir / p.name).symlink_to(p)
                resource_dir = trunc_dir

        torch.cuda.reset_peak_memory_stats(self.device)
        t_wall0 = time.perf_counter()

        raw_masks_by_frame: dict[int, dict[int, torch.Tensor]] = {}
        sam2_probs_by_frame: dict[int, dict[int, float]] = {}
        obj_ptrs_by_frame: dict[int, dict[int, np.ndarray]] = {}
        telemetry_ptr = {
            "obj_ptr_found_count": 0,
            "obj_ptr_zero_padded_count": 0,
            "obj_ptr_dim": 256,
            "num_obj_dropped_total": 0,
            "max_obj_tracked_frame": 0,
            "non_finite_events": 0,
            "prob_thresh": self.prob_thresh,
            "score_threshold_detection": float(self.predictor.model.score_threshold_detection),
            "new_det_thresh": float(self.predictor.model.new_det_thresh),
            "batch_size": self.batch_size,
            "offload_old_non_cond_cutoff": 10,
        }

        _OFFLOAD_KEYS = (
            "maskmem_features",
            "maskmem_pos_enc",
            "pred_masks",
            "pred_masks_high_res",
            "pred_masks_video_res",
            "image_features",
            "image_pos_enc",
        )

        def _offload_tree(v):
            if torch.is_tensor(v):
                return v.cpu() if v.is_cuda else v
            if isinstance(v, list):
                return [_offload_tree(x) for x in v]
            return v

        def _extract_ptrs(states_list, fidx_target: int) -> dict[int, np.ndarray]:
            ptrs_out: dict[int, np.ndarray] = {}
            for st in states_list:
                oid_to_idx = st.get("obj_id_to_idx", {})
                if not oid_to_idx:
                    continue
                mux = st.get("multiplex_state")
                out_dict = st.get("output_dict", {})
                frame_out = None
                for sk in ("cond_frame_outputs", "non_cond_frame_outputs"):
                    if fidx_target in out_dict.get(sk, {}):
                        frame_out = out_dict[sk][fidx_target]
                        break
                if frame_out is None or "obj_ptr" not in frame_out:
                    continue
                src_ptr = frame_out["obj_ptr"]
                try:
                    demux_ptr = mux.demux(src_ptr) if mux is not None else src_ptr
                except Exception:
                    demux_ptr = None
                if demux_ptr is None:
                    continue
                if demux_ptr.ndim == 3 and demux_ptr.shape[1] == 1:
                    demux_ptr = demux_ptr[:, 0, :]
                elif demux_ptr.ndim > 2:
                    demux_ptr = demux_ptr.reshape(demux_ptr.shape[0], -1)
                if demux_ptr.shape[-1] == 256:
                    ptr_np = demux_ptr.detach().to(torch.float16).cpu().numpy()
                    for oid, idx_local in oid_to_idx.items():
                        if 0 <= int(idx_local) < ptr_np.shape[0]:
                            ptrs_out[int(oid)] = ptr_np[int(idx_local)]
            return ptrs_out

        def _offload_old_frames(states_list, fidx_target: int, full_sweep: bool = False):
            cutoff = fidx_target - 10
            if cutoff <= 0:
                return
            lo = 0 if full_sweep else max(0, cutoff - 16)
            for st in states_list:
                dicts_to_trim = [st.get("output_dict", {})]
                dicts_to_trim.extend(st.get("output_dict_per_obj", {}).values())
                for d in dicts_to_trim:
                    for sk in ("non_cond_frame_outputs", "cond_frame_outputs"):
                        sub = d.get(sk, {})
                        if full_sweep:
                            keys_iter = [tf for tf in sub.keys() if int(tf) < cutoff]
                        else:
                            keys_iter = [tf for tf in range(lo, cutoff) if tf in sub]
                        for tf in keys_iter:
                            fout = sub.get(tf)
                            if isinstance(fout, dict):
                                for ok in _OFFLOAD_KEYS:
                                    if ok in fout and fout[ok] is not None:
                                        fout[ok] = _offload_tree(fout[ok])
                for mdict in st.get("mask_inputs_per_obj", {}).values():
                    if full_sweep:
                        m_iter = [tf for tf in mdict.keys() if int(tf) < cutoff]
                    else:
                        m_iter = [tf for tf in range(lo, cutoff) if tf in mdict]
                    for tf in m_iter:
                        mt = mdict.get(tf)
                        if torch.is_tensor(mt) and mt.is_cuda:
                            mdict[tf] = mt.cpu()

        pre_exec_ptrs: dict[int, dict[int, np.ndarray]] = {}
        model = self.predictor.model
        orig_run_single = model._run_single_frame_inference
        orig_exec_phase = getattr(model, "run_tracker_update_execution_phase", None)

        if orig_exec_phase is not None:
            def _observed_exec_phase(*args, **kwargs):
                fidx_ex = kwargs.get("frame_idx", args[0] if len(args) > 0 else None)
                ts_local = kwargs.get("tracker_states_local", None)
                if fidx_ex is not None and ts_local is not None:
                    pre_exec_ptrs[int(fidx_ex)] = _extract_ptrs(ts_local, int(fidx_ex))
                return orig_exec_phase(*args, **kwargs)
            model.run_tracker_update_execution_phase = _observed_exec_phase

        def _observed_run_single(inference_state, frame_idx, reverse, is_instance_processing=False):
            out = orig_run_single(
                inference_state,
                frame_idx,
                reverse,
                is_instance_processing=is_instance_processing,
            )
            fidx = int(frame_idx)
            m_items = out["obj_id_to_mask"]
            raw_masks_by_frame[fidx] = {int(oid): m[0].cpu() for oid, m in m_items.items()}

            s2_map: dict[int, float] = {}
            for oid, sc in out.get("obj_id_to_sam2_score", {}).items():
                val = float(sc.item()) if torch.is_tensor(sc) else float(sc)
                s2_map[int(oid)] = val
            sam2_probs_by_frame[fidx] = s2_map

            ptrs_f = pre_exec_ptrs.pop(fidx, {})
            states_now = inference_state.get("sam2_inference_states", [])
            ptrs_f.update(_extract_ptrs(states_now, fidx))
            obj_ptrs_by_frame[fidx] = ptrs_f

            _offload_old_frames(states_now, fidx, full_sweep=(fidx > 0 and fidx % 100 == 0))
            return out

        model._run_single_frame_inference = _observed_run_single
        session_id = None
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
        emitted_rows: list[tuple] = []
        roll_wh_by_tid: dict[int, list[float]] = {}
        img_wh_seq: tuple[int, int] | None = None
        frames_processed = 0

        try:
            start_resp = self.predictor.handle_request(
                {
                    "type": "start_session",
                    "resource_path": str(resource_dir),
                    "offload_video_to_cpu": offload_video_to_cpu,
                    "offload_state_to_cpu": False,
                }
            )
            session_id = start_resp["session_id"]
            st_meta = self.predictor._get_session(session_id)["state"]
            img_wh_seq = (int(st_meta["orig_width"]), int(st_meta["orig_height"]))

            self.predictor.handle_request(
                {
                    "type": "add_prompt",
                    "session_id": session_id,
                    "frame_index": 0,
                    "text": text_prompt,
                    "output_prob_thresh": self.prob_thresh,
                }
            )

            stream = self.predictor.handle_stream_request(
                {
                    "type": "propagate_in_video",
                    "session_id": session_id,
                    "propagation_direction": "forward",
                    "start_frame_index": 0,
                    "max_frame_num_to_track": None,
                    "output_prob_thresh": self.prob_thresh,
                    "evict_cached_frame_outputs": True,
                }
            )

            for yield_item in stream:
                if isinstance(yield_item, dict):
                    fidx = int(yield_item["frame_index"])
                    out = yield_item["outputs"]
                else:
                    fidx, out = int(yield_item[0]), yield_item[1]

                frames_processed += 1
                t_1b = fidx + 1
                f_stats = out.get("frame_stats") or {}
                if f_stats:
                    telemetry_ptr["num_obj_dropped_total"] += int(f_stats.get("num_obj_dropped", 0))
                    telemetry_ptr["max_obj_tracked_frame"] = max(
                        telemetry_ptr["max_obj_tracked_frame"], int(f_stats.get("num_obj_tracked", 0))
                    )

                out_ids = np.asarray(out["out_obj_ids"], dtype=np.int64)
                out_probs = np.asarray(out["out_probs"], dtype=np.float32)
                out_boxes_xywh = np.asarray(out["out_boxes_xywh"], dtype=np.float32)
                out_masks = np.asarray(out["out_binary_masks"], dtype=bool)

                raw_map = raw_masks_by_frame.pop(fidx, {})
                s2_map = sam2_probs_by_frame.pop(fidx, {})
                ptrs_map = obj_ptrs_by_frame.pop(fidx, {})

                K = len(out_ids)
                if K == 0:
                    continue

                if not (np.isfinite(out_probs).all() and np.isfinite(out_boxes_xywh).all()):
                    telemetry_ptr["non_finite_events"] += 1
                    raise RuntimeError(f"Non-finite SAM 3.1 output at {seq} frame {t_1b}")

                modal_boxes = _norm_xywh_to_xyxy(out_boxes_xywh, img_wh_seq)
                ex_masks_t = torch.from_numpy(out_masks).to(self.device)
                ex_areas = ex_masks_t.flatten(1).sum(dim=1).float()

                raw_tensors = [raw_map[int(oid)] for oid in out_ids if int(oid) in raw_map]
                if len(raw_tensors) == K:
                    raw_stack = torch.stack([t.to(self.device) for t in raw_tensors], dim=0)
                    raw_areas = raw_stack.flatten(1).sum(dim=1).float().clamp_min(1.0)
                    nu_arr = (ex_areas / raw_areas).clamp(0.0, 1.0).detach().cpu().numpy().astype(np.float32)
                    if K > 1:
                        flat_r = raw_stack.flatten(1).float()
                        inter_mat = flat_r @ flat_r.T
                        min_areas = torch.minimum(raw_areas[:, None], raw_areas[None, :]).clamp_min(1.0)
                        miou_mat = inter_mat / min_areas
                        miou_mat.fill_diagonal_(0.0)
                        miou_arr = miou_mat.max(dim=1).values.clamp(0.0, 1.0).detach().cpu().numpy().astype(np.float32)
                        del flat_r, inter_mat, min_areas, miou_mat
                    else:
                        miou_arr = np.zeros((1,), dtype=np.float32)
                    del raw_stack
                else:
                    nu_arr = np.ones((K,), dtype=np.float32)
                    miou_arr = np.zeros((K,), dtype=np.float32)
                del raw_tensors

                s2_probs = np.array([s2_map.get(int(oid), float(out_probs[i])) for i, oid in enumerate(out_ids)], dtype=np.float32)
                ell_arr = _logit_np(s2_probs)

                dets_all = det_reader.get(t_1b, img_wh_seq)
                det_boxes, has_det, det_conf = _match_yolox_detections(
                    modal_boxes=modal_boxes,
                    ex_masks_gpu=ex_masks_t,
                    dets_all=dets_all,
                    img_wh=img_wh_seq,
                )
                del ex_masks_t, ex_areas

                box_iou_self = _box_iou_np(modal_boxes, modal_boxes)
                if K > 0:
                    np.fill_diagonal(box_iou_self, 0.0)

                for i in range(K):
                    oid = int(out_ids[i])
                    tid = oid + 1
                    mb = modal_boxes[i]
                    mw = float(max(2.0, mb[2] - mb[0]))
                    mh = float(max(2.0, mb[3] - mb[1]))
                    if tid not in roll_wh_by_tid:
                        roll_wh_by_tid[tid] = [mw, mh]
                    elif nu_arr[i] >= 0.80 and miou_arr[i] < 0.08:
                        rw, rh = roll_wh_by_tid[tid]
                        roll_wh_by_tid[tid] = [0.85 * rw + 0.15 * mw, 0.85 * rh + 0.15 * mh]
                    rw, rh = roll_wh_by_tid[tid]

                    nbr_b = None
                    if K > 1:
                        j_best = int(np.argmax(box_iou_self[i]))
                        if box_iou_self[i, j_best] > 0.0:
                            nbr_b = modal_boxes[j_best]

                    db = det_boxes[i] if has_det[i] else None
                    dc = float(det_conf[i])
                    sc = float(out_probs[i])

                    ptr = ptrs_map.get(oid)
                    if ptr is not None and ptr.shape == (256,):
                        telemetry_ptr["obj_ptr_found_count"] += 1
                    else:
                        telemetry_ptr["obj_ptr_zero_padded_count"] += 1
                        ptr = np.zeros(256, dtype=np.float16)

                    if save_cache_path is not None:
                        cache_lists["frames"].append(t_1b)
                        cache_lists["tids"].append(tid)
                        cache_lists["modal_boxes"].append(mb.copy())
                        cache_lists["det_boxes"].append(det_boxes[i].copy())
                        cache_lists["has_det"].append(int(has_det[i]))
                        cache_lists["det_conf"].append(dc)
                        cache_lists["scores"].append(sc)
                        cache_lists["nu"].append(float(nu_arr[i]))
                        cache_lists["ell"].append(float(ell_arr[i]))
                        cache_lists["miou"].append(float(miou_arr[i]))
                        cache_lists["roll_wh"].append([float(rw), float(rh)])
                        cache_lists["nbr_boxes"].append(nbr_b.copy() if nbr_b is not None else np.zeros(4, dtype=np.float32))
                        cache_lists["has_nbr"].append(1 if nbr_b is not None else 0)
                        cache_lists["obj_ptrs"].append(ptr.astype(np.float16))

                    if use_amodal_mlp and self.amodal_mlp is not None:
                        feat = build_amodal_feature(mb, db, dc, float(nu_arr[i]), float(ell_arr[i]), float(miou_arr[i]), (rw, rh), nbr_b, img_wh_seq)
                        with torch.inference_mode():
                            delta = self.amodal_mlp(torch.from_numpy(feat).unsqueeze(0).to(self.device)).squeeze(0).detach().cpu().numpy()
                        out_box = apply_amodal_delta(mb, delta, float(nu_arr[i]), float(miou_arr[i]), img_wh_seq)
                    elif use_rule_ctrl and db is not None and dc >= 0.30 and (nu_arr[i] < 0.75 or mh < 0.85 * rh):
                        m_area = max(1.0, mw * mh)
                        dh = max(1.0, float(db[3] - db[1]))
                        d_area = float((db[2] - db[0]) * dh)
                        ix1, iy1 = max(mb[0], db[0]), max(mb[1], db[1])
                        ix2, iy2 = min(mb[2], db[2]), min(mb[3], db[3])
                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                        if d_area > 1.05 * m_area and dh <= 1.35 * max(rh, mh) and (inter / m_area >= 0.50 or _single_iou(mb, db) >= 0.35):
                            out_box = db.copy()
                        else:
                            out_box = mb
                    else:
                        out_box = mb

                    x1, y1, x2, y2 = map(float, out_box)
                    emitted_rows.append((t_1b, tid, x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1), sc))
        finally:
            model._run_single_frame_inference = orig_run_single
            if orig_exec_phase is not None:
                model.run_tracker_update_execution_phase = orig_exec_phase
            pre_exec_ptrs.clear()
            if session_id is not None:
                try:
                    self.predictor.handle_request({"type": "close_session", "session_id": session_id})
                except Exception:
                    pass
            if trunc_dir is not None and trunc_dir.exists():
                shutil.rmtree(trunc_dir, ignore_errors=True)
            raw_masks_by_frame.clear()
            sam2_probs_by_frame.clear()
            obj_ptrs_by_frame.clear()

        elapsed = time.perf_counter() - t_wall0
        peak_vram_gib = float(torch.cuda.max_memory_allocated(self.device) / (1024 ** 3))
        fps = float(frames_processed / max(elapsed, 1e-6))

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

        torch.cuda.empty_cache()
        return dict(
            frames=frames_processed,
            elapsed_seconds=elapsed,
            fps=fps,
            peak_vram_gib=peak_vram_gib,
            rows=emitted_rows,
            telemetry=telemetry_ptr,
        )
