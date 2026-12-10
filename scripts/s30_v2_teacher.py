"""Causal zero-GT SAM2 reference using only frozen S26 detections and images (S30 v2)."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from s30_v2_common import ROOT, RUN, S26, command, read, sha, worker_device, write
from s30_v2_masks import image_path, predictor


def read_detections(seq):
    folder = S26 / "detector_features/val" / seq
    receipt = read(folder / "summary.json")
    if receipt["gt_read"]:
        raise RuntimeError("Teacher detection source read GT")
    if sha(folder / "boxes.bin") != receipt["sha256"]["boxes.bin"]:
        raise RuntimeError("Teacher frozen detections changed")
    with np.load(folder / "index.npz", allow_pickle=False) as idx:
        offset = idx["offsets"]
    return np.memmap(folder / "boxes.bin", np.float32, "r", shape=(receipt["boxes"], 5)), offset


def affinity(masks, boxes):
    out = np.zeros((len(masks), len(boxes)), np.float32)
    for j, mask in enumerate(masks):
        h, w = mask.shape
        area = float(mask.sum())
        for k, box in enumerate(boxes):
            a = np.floor(box[:2]).astype(int).clip([0, 0], [w, h])
            b = np.ceil(box[2:4]).astype(int).clip(a, [w, h])
            inter = float(mask[a[1] : b[1], a[0] : b[0]].sum())
            out[j, k] = inter / max(area + float((b - a).prod()) - inter, 1.0)
    return out


def read_reply(service):
    line = service.stdout.readline()
    if not line:
        raise RuntimeError("YOLOX profile service exited")
    return json.loads(line)


def rollout(model, seq, meta, stop=None, detector_service=None):
    total = min(stop or meta["frames"], meta["frames"])
    boxes, offsets = read_detections(seq)
    active, next_id, rows, last_masks, first = {}, 1, [], {}, 1
    if stop:
        boxes = np.array(boxes[: int(offsets[total])], copy=True)
        offsets = offsets[: total + 1].copy()
    measured = []
    t0 = time.monotonic()
    propagated_frames = 0
    detector_peak = 0.0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        while first <= total:
            start = first if first == 1 else first - 1
            end = min(start + 149, total)
            with tempfile.TemporaryDirectory(prefix="teacher_frames_", dir=RUN) as temporary:
                work = Path(temporary)
                for j, f in enumerate(range(start, end + 1)):
                    (work / f"{j:06d}.jpg").symlink_to(image_path(meta, f))
                state = model.init_state(str(work), offload_video_to_cpu=True, offload_state_to_cpu=False)
                if first > 1:
                    for ident in sorted(active):
                        model.add_new_mask(state, frame_idx=0, obj_id=ident, mask=last_masks[ident])
                for frame in range(first, end + 1):
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    idx = frame - start
                    raw = np.asarray(boxes[offsets[frame - 1] : offsets[frame]])
                    if detector_service is not None:
                        detector_service.stdin.write(str(frame) + "\n")
                        detector_service.stdin.flush()
                        reply = read_reply(detector_service)
                        live = np.array(reply["boxes"], np.float32).reshape(-1, 5)
                        if live.shape != raw.shape or not np.allclose(live, raw, atol=1e-4, rtol=1e-4):
                            raise RuntimeError("Live frozen YOLOX differs from cached teacher detections")
                        detector_peak = max(detector_peak, reply["peak_vram_gib"])
                    raw = raw[raw[:, 4] >= 0.45]
                    ids, masks = [], []
                    if active:
                        _, ids, logits = next(model.propagate_in_video(state, start_frame_idx=idx, max_frame_num_to_track=0))
                        if not torch.isfinite(logits).all():
                            raise RuntimeError("Nonfinite teacher propagation")
                        masks = (logits[:, 0] > 0).cpu().numpy()
                        propagated_frames += 1
                    sim = affinity(masks, raw[:, :4])
                    pairs = []
                    if sim.size:
                        ii, jj = linear_sum_assignment(np.where(sim >= 0.30, -sim, 100.0))
                        pairs = [(i, j) for i, j in zip(ii, jj) if sim[i, j] >= 0.30]
                    claimed, emitted = set(), []
                    for i, j in pairs:
                        ident = ids[i]
                        active[ident]["last"] = frame
                        claimed.add(j)
                        emitted.append((ident, raw[j]))
                    for j, box in enumerate(raw):
                        if j in claimed or box[4] < 0.60:
                            continue
                        if len(masks) and float(sim[:, j].max()) >= 0.30:
                            continue
                        ident = next_id
                        next_id += 1
                        model.add_new_points_or_box(state, frame_idx=idx, obj_id=ident, box=box[:4])
                        active[ident] = dict(last=frame)
                        emitted.append((ident, box))
                    for ident in list(active):
                        if frame - active[ident]["last"] > 30:
                            model.remove_object(state, obj_id=ident, strict=True, need_output=False)
                            del active[ident]
                    for ident, b in emitted:
                        x1, y1, x2, y2 = map(float, b[:4])
                        rows.append(f"{frame},{ident},{x1},{y1},{x2-x1},{y2-y1},1,-1,-1,-1\n")
                    if frame == end and active:
                        _, carry_ids, carry = next(model.propagate_in_video(state, start_frame_idx=idx, max_frame_num_to_track=0))
                        last_masks = {ident: (carry[j, 0] > 0).cpu().numpy() for j, ident in enumerate(carry_ids) if ident in active}
                    torch.cuda.synchronize()
                    if frame > 20:
                        measured.append(time.perf_counter() - begin)
                del state
            first = end + 1
            gc.collect()
            torch.cuda.empty_cache()
    return rows, dict(
        frames=total,
        elapsed_seconds=time.monotonic() - t0,
        measured_frames=len(measured),
        online_ms_per_frame=1000 * sum(measured) / len(measured) if measured else None,
        decode_and_chunk_state_inclusive_fps=total / (time.monotonic() - t0),
        warmup_frames=20,
        propagated_frames=propagated_frames,
        gt_read=False,
        live_detector=detector_service is not None,
        detector_peak_vram_gib=detector_peak,
        causal="current/earlier detection prompts only; one-frame causal carry at 150-frame chunks",
        emission="matched detections and newborn high-score detections only; no propagated-box emission",
    )


def run(names, physical, profile=False):
    worker_device(physical)
    pre = read(RUN / "preflight.json")
    model = predictor()
    dest = RUN / ("teacher_profile" if profile else "teacher_trackers")
    dest.mkdir(parents=True, exist_ok=True)
    for seq in names:
        meta = pre["sequences"]["dance_val"][seq]
        torch.cuda.reset_peak_memory_stats()
        service = None
        if profile:
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT / "scripts") + ":" + str(S26 / "python_deps")
            err = (dest / f"{seq}_detector_service.log").open("xb")
            service = subprocess.Popen(
                command("s30_v2_detector_service", "--sequence", seq, "--physical", physical),
                cwd=ROOT,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err,
                text=True,
            )
            if read_reply(service)["status"] != "READY":
                raise RuntimeError("YOLOX service not ready")
        try:
            rows, rec = rollout(model, seq, meta, detector_service=service)
        finally:
            if service is not None:
                service.stdin.write("STOP\n")
                service.stdin.flush()
                service.wait(timeout=30)
                err.close()
                if service.returncode:
                    raise RuntimeError("YOLOX service failed")
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
        path = dest / f"{seq}.txt"
        path.write_text("".join(rows))
        if seq == min(pre["sequences"]["dance_val"]):
            short, _ = rollout(model, seq, dict(meta, frames=200), stop=200)
            if short != [r for r in rows if int(r.split(",")[0]) <= 200]:
                raise RuntimeError("Teacher physical 200-frame prefix mismatch")
            rec["physical_prefix"] = dict(status="PASS", frames=200, sha256=hashlib.sha256("".join(short).encode()).hexdigest())
        rec.update(
            status="COMPLETED",
            sequence=seq,
            rows=len(rows),
            sha256=sha(path),
            physical_gpu=physical,
            sam2_peak_vram_gib=peak,
            peak_vram_gib=peak + rec["detector_peak_vram_gib"],
            profile_definition=(
                "actual sequential MOT-env YOLOX decode/preprocess/forward over IPC then SAM2 propagation/assignment; total wall FPS includes SAM2 chunk IO and initialization, excludes model weight loading"
                if profile
                else "cached detector trajectory evaluation"
            ),
        )
        write(dest / f"{seq}.json", rec)
        print("TEACHER_DONE", seq, round(rec["elapsed_seconds"], 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sequences", required=True)
    p.add_argument("--physical", required=True, type=int)
    p.add_argument("--profile", action="store_true")
    a = p.parse_args()
    if a.profile and a.physical != 1:
        raise RuntimeError("Teacher profiles only physical GPU1")
    run(a.sequences.split(","), a.physical, a.profile)
