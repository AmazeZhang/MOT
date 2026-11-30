#!/usr/bin/env python3
"""S14: frozen-trajectory online identity recovery after two-person crossings."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
import zipfile
from collections import defaultdict, deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from hydra.utils import instantiate
from omegaconf import OmegaConf
from scipy.optimize import linear_sum_assignment
from tracklab.datastruct import TrackerState
from tracklab.pipeline import Pipeline
from tracklab.utils import wandb as tl_wandb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_s09_camel as s09  # noqa: E402
from cameltrack.cameltrack import Tracklet  # noqa: E402


REPO_ROOT = Path("/home/imc/yzy/MOT")
DATA_ROOT = Path("/media/imc/data/mot-data")
PROTOCOL_PATH = REPO_ROOT / "manifests/protocols/s14_online_id_recovery_v1.yaml"
REPORT_DIR = REPO_ROOT / "reports/feasibility/s14_online_id_recovery_v1"
RUNS_ROOT = DATA_ROOT / "runs/s14_online_id_recovery_v1"
PARENT_DIR = DATA_ROOT / "runs/s11_camel_onset_and_conflict_gate_20261127/b_t2_th040_v1"
CKPT = DATA_ROOT / "runs/s09_camel_calibration_and_attribution_20261126/c2_twostage_joint_seed13_e20_v1/CAMEL/last.ckpt"
DEV_STATE = s09.S08_STATES_DIR / "states_dev8_gt_free.pklz"
TRAIN_STATE = s09.S08_STATES_DIR / "states_train32.pklz"
GRID = (0.0, 0.05, 0.10)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat()


def json_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, aw, ah = [float(x) for x in a]
    bx1, by1, bw, bh = [float(x) for x in b]
    ax2, ay2, bx2, by2 = ax1 + aw, ay1 + ah, bx1 + bw, by1 + bh
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0.0 else 0.0


def unit_appearance(embeddings: Any, visibility: Any) -> np.ndarray | None:
    """Visibility-weighted part mean, followed by one global L2 normalization."""
    emb = np.asarray(embeddings, dtype=np.float64)
    vis = np.maximum(np.asarray(visibility, dtype=np.float64).reshape(-1), 0.0)
    if emb.ndim != 2 or len(vis) != emb.shape[0] or not np.isfinite(emb).all() or not np.isfinite(vis).all():
        return None
    denom = float(vis.sum())
    if denom <= 0.0:
        return None
    vec = (emb * vis[:, None]).sum(axis=0) / denom
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= 0.0:
        return None
    return vec / norm


def normalized_mean(vectors: list[np.ndarray]) -> np.ndarray | None:
    if not vectors:
        return None
    vec = np.mean(np.stack(vectors, axis=0), axis=0)
    norm = float(np.linalg.norm(vec))
    return vec / norm if np.isfinite(norm) and norm > 0.0 else None


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def read_mot_dir(mot_dir: Path, sequences: list[str]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for seq in sequences:
        rows = []
        with (mot_dir / f"{seq}.txt").open() as f:
            for line_no, line in enumerate(f, start=1):
                tokens = line.rstrip("\n").split(",")
                if len(tokens) < 7:
                    raise ValueError(f"Malformed MOT row {seq}:{line_no}")
                rows.append({
                    "tokens": tokens,
                    "frame": int(float(tokens[0])),
                    "base_id": int(float(tokens[1])),
                    "bbox": np.asarray([float(x) for x in tokens[2:6]], dtype=np.float64),
                    "line_no": line_no,
                })
        out[seq] = rows
    return out


def state_sequence_tables(state_file: Path, sequences: list[str]) -> dict[str, pd.DataFrame]:
    wanted = set(sequences)
    found: dict[str, pd.DataFrame] = {}
    with zipfile.ZipFile(state_file, "r") as zf:
        for name in zf.namelist():
            if not name.endswith("_image.pkl"):
                continue
            vid = name.removesuffix("_image.pkl")
            images = pickle.load(zf.open(name))
            if images.empty:
                continue
            seq = Path(str(images.iloc[0]["file_path"])).parts[-3]
            if seq not in wanted:
                continue
            dets = pickle.load(zf.open(f"{vid}.pkl")).copy()
            image_to_frame = {int(i): int(r["frame"]) + 1 for i, r in images.iterrows()}
            dets["s14_frame"] = dets["image_id"].map(image_to_frame)
            dets["s14_det_index"] = dets.index.astype(int)
            found[seq] = dets
    missing = wanted - set(found)
    if missing:
        raise RuntimeError(f"State file missing sequences: {sorted(missing)}")
    return found


def join_mot_to_state(
    mot_rows: dict[str, list[dict[str, Any]]], state_tables: dict[str, pd.DataFrame]
) -> dict[str, list[dict[str, Any]]]:
    """Join on exact frame + LTWH; every output must have one cached detection."""
    joined: dict[str, list[dict[str, Any]]] = {}
    for seq, rows in mot_rows.items():
        table = state_tables[seq]
        lookup: dict[tuple[int, tuple[float, ...]], list[pd.Series]] = defaultdict(list)
        for _, det in table.iterrows():
            key = (int(det["s14_frame"]), tuple(float(x) for x in det["bbox_ltwh"]))
            lookup[key].append(det)
        seq_rows = []
        for row in rows:
            key = (row["frame"], tuple(float(x) for x in row["bbox"]))
            candidates = lookup.get(key, [])
            if len(candidates) != 1:
                raise RuntimeError(f"Non-unique MOT/state join at {seq}:{row['line_no']}: {len(candidates)}")
            det = candidates[0]
            rec = dict(row)
            rec["det_index"] = int(det["s14_det_index"])
            rec["appearance"] = unit_appearance(det["embeddings"], det["visibility_scores"])
            rec["image_id"] = int(det["image_id"])
            seq_rows.append(rec)
        joined[seq] = seq_rows
    return joined


def connected_components(rows: list[dict[str, Any]], threshold: float = 0.30) -> tuple[list[list[int]], dict[int, set[int]]]:
    ids = [int(r["base_id"]) for r in rows]
    adjacency = {tid: set() for tid in ids}
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if box_iou(rows[i]["bbox"], rows[j]["bbox"]) >= threshold:
                a, b = ids[i], ids[j]
                adjacency[a].add(b)
                adjacency[b].add(a)
    comps, seen = [], set()
    for tid in sorted(ids):
        if tid in seen or not adjacency[tid]:
            continue
        stack, comp = [tid], []
        seen.add(tid)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in sorted(adjacency[cur]):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        comps.append(sorted(comp))
    return comps, adjacency


def _history_ready(history: deque[tuple[int, np.ndarray]], frame: int) -> bool:
    return len(history) == 4 and [x[0] for x in history] == list(range(frame - 4, frame))


def recover_sequence(rows: list[dict[str, Any]], method: str, threshold: float) -> tuple[list[int], dict[str, Any]]:
    """Causal identity-only postprocessor over one frozen sequence."""
    if method not in {"DISABLED", "SINGLE", "ACCUM4"}:
        raise ValueError(method)
    frames: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        frames[int(row["frame"])].append(row)
    histories: dict[int, deque[tuple[int, np.ndarray]]] = defaultdict(lambda: deque(maxlen=4))
    label_map: dict[int, int] = {}
    active: dict[tuple[int, int], dict[str, Any]] = {}
    blocked_until_clean: set[int] = set()
    previous_overlap_pairs: set[tuple[int, int]] = set()
    output_ids: dict[int, int] = {}
    events: list[dict[str, Any]] = []
    stats = defaultdict(int)

    for frame in sorted(frames):
        current = sorted(frames[frame], key=lambda r: (r["base_id"], r["line_no"]))
        by_id = {int(r["base_id"]): r for r in current}
        if len(by_id) != len(current):
            raise RuntimeError(f"Duplicate physical track ID in frame {frame}")
        for tid in by_id:
            label_map.setdefault(tid, tid)

        comps, adjacency = connected_components(current, 0.30)
        overlap_pairs = {tuple(comp) for comp in comps if len(comp) == 2}
        stats["frames"] += 1
        stats["observations"] += len(current)
        stats["two_member_components"] += len(overlap_pairs)
        stats["multi_member_components"] += sum(1 for comp in comps if len(comp) > 2)

        # Advance or terminate already-open episodes before assigning this frame's external IDs.
        for pair, ep in list(active.items()):
            a, b = pair
            reason = None
            if a not in by_id or b not in by_id:
                reason = "participant_missing"
            elif adjacency[a] - {b} or adjacency[b] - {a}:
                reason = "third_party_overlap"
            elif frame - int(ep["start_frame"]) >= 30:
                reason = "timeout"
            if reason is not None:
                ep["status"] = reason
                ep["end_frame"] = frame
                stats[f"terminated_{reason}"] += 1
                blocked_until_clean.update(pair)
                histories[a].clear(); histories[b].clear()
                del active[pair]
                continue

            ra, rb = by_id[a], by_id[b]
            va, vb = ra["appearance"], rb["appearance"]
            separated = box_iou(ra["bbox"], rb["bbox"]) < 0.10
            if separated and va is not None and vb is not None:
                keep = cosine(ep["proto_a"], va) + cosine(ep["proto_b"], vb)
                swap = cosine(ep["proto_a"], vb) + cosine(ep["proto_b"], va)
                ep["separated_scores"].append((frame, (swap - keep) / 2.0))
            else:
                ep["separated_scores"].clear()
                stats["separation_resets"] += 1
            if len(ep["separated_scores"]) == 4:
                scores = [float(x[1]) for x in ep["separated_scores"]]
                decision_score = scores[-1] if method == "SINGLE" else float(np.mean(scores))
                do_swap = method != "DISABLED" and decision_score > threshold
                if do_swap:
                    label_map[a], label_map[b] = label_map[b], label_map[a]
                    stats["swap_decisions"] += 1
                else:
                    stats["keep_decisions"] += 1
                ep.update({
                    "status": "decided", "decision_frame": frame, "end_frame": frame,
                    "separated_scores_values": scores, "decision_score": decision_score,
                    "threshold": float(threshold), "action": "swap" if do_swap else "keep",
                    "decision_labels": {str(a): label_map[a], str(b): label_map[b]},
                })
                stats["decided_events"] += 1
                blocked_until_clean.update(pair)
                histories[a].clear(); histories[b].clear()
                del active[pair]

        active_ids = {tid for pair in active for tid in pair}
        # Start only on a new crossing edge and only with four clean consecutive observations.
        for pair in sorted(overlap_pairs - previous_overlap_pairs):
            a, b = pair
            if a in active_ids or b in active_ids:
                stats["rejected_busy"] += 1
                continue
            if by_id[a]["appearance"] is None or by_id[b]["appearance"] is None:
                stats["rejected_invalid_embedding"] += 1
                continue
            if not (_history_ready(histories[a], frame) and _history_ready(histories[b], frame)):
                stats["rejected_history"] += 1
                continue
            proto_a = normalized_mean([x[1] for x in histories[a]])
            proto_b = normalized_mean([x[1] for x in histories[b]])
            if proto_a is None or proto_b is None:
                stats["rejected_invalid_history"] += 1
                continue
            ep = {
                "event_index": len(events), "pair": [a, b], "start_frame": frame,
                "start_labels": {str(a): label_map[a], str(b): label_map[b]},
                "pre_frames_a": [x[0] for x in histories[a]], "pre_frames_b": [x[0] for x in histories[b]],
                "proto_a": proto_a, "proto_b": proto_b, "separated_scores": [], "status": "open",
            }
            events.append(ep); active[pair] = ep; active_ids.update(pair)
            stats["candidate_events"] += 1

        # Current frame receives decisions made above; no previous frame is rewritten.
        for row in current:
            output_ids[id(row)] = int(label_map[int(row["base_id"])])

        # Clean history excludes any >=.30 overlap and never includes an active episode frame.
        active_ids = {tid for pair in active for tid in pair}
        for tid, row in by_id.items():
            clean = not adjacency[tid] and row["appearance"] is not None and tid not in active_ids
            if clean:
                histories[tid].append((frame, row["appearance"]))
                if _history_ready(histories[tid], frame + 1):
                    blocked_until_clean.discard(tid)
            else:
                histories[tid].clear()
        previous_overlap_pairs = overlap_pairs

    for pair, ep in active.items():
        ep["status"] = "sequence_end"
        ep["end_frame"] = max(frames)
        stats["terminated_sequence_end"] += 1
    serial_events = []
    for ep in events:
        serial_events.append({k: v for k, v in ep.items() if k not in {"proto_a", "proto_b", "separated_scores"}})
    return [output_ids[id(r)] for r in rows], {"stats": dict(stats), "events": serial_events}


def write_condition(
    joined: dict[str, list[dict[str, Any]]], out_dir: Path, method: str, threshold: float
) -> dict[str, Any]:
    if out_dir.exists():
        raise RuntimeError(f"Immutable output already exists: {out_dir}")
    out_dir.mkdir(parents=True)
    diag = {"method": method, "threshold": threshold, "sequences": {}}
    for seq, rows in joined.items():
        ids, seq_diag = recover_sequence(rows, method, threshold)
        lines = []
        for row, out_id in zip(rows, ids):
            tokens = list(row["tokens"])
            tokens[1] = str(int(out_id))
            lines.append(",".join(tokens))
        (out_dir / f"{seq}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        seq_diag["mot_sha256"] = sha256_file(out_dir / f"{seq}.txt")
        diag["sequences"][seq] = seq_diag
    json_dump(out_dir.parent / f"{out_dir.name}_diagnostics.json", diag)
    return diag


def compose_scope_config(run_dir: Path, scope: str) -> Any:
    train32, dev8 = s09.load_split_lists()
    if scope == "train32":
        return s09.compose_s09_infer_config(run_dir, train32, train32, TRAIN_STATE, CKPT, 0.40)
    if scope == "dev8":
        return s09.compose_s09_infer_config(run_dir, train32, dev8, DEV_STATE, CKPT, 0.40)
    raise ValueError(scope)


def metric_rows(detailed_csv: Path) -> dict[str, dict[str, str]]:
    with detailed_csv.open(newline="") as f:
        return {r["seq"]: r for r in csv.DictReader(f)}


def metric_preview(row: dict[str, str]) -> dict[str, float | int]:
    return {
        "HOTA": float(row["HOTA___AUC"]) * 100.0,
        "DetA": float(row["DetA___AUC"]) * 100.0,
        "AssA": float(row["AssA___AUC"]) * 100.0,
        "IDF1": float(row["IDF1"]) * 100.0,
        "MOTA": float(row["MOTA"]) * 100.0,
        "IDSW": int(float(row["IDSW"])), "FP": int(float(row["CLR_FP"])),
        "FN": int(float(row["CLR_FN"])), "Frag": int(float(row["Frag"])),
    }


def load_scope_state(scope: str, cfg: Any) -> tuple[Any, SimpleNamespace]:
    """CPU-load cached detections and attach GT metadata for TrackEval."""
    dataset = instantiate(cfg.dataset)
    tracking_set = dataset.sets[cfg.dataset.eval_set]
    pipeline = Pipeline(models=[])
    state = TrackerState(tracking_set, pipeline=pipeline, **cfg.state)
    with state:
        for video_id in state.video_metadatas.index:
            state(video_id)
            state.load()
    holder = SimpleNamespace(
        detections_pred=state.detections_pred,
        detections_gt=state.detections_gt,
        image_metadatas=state.image_metadatas,
        video_metadatas=state.video_metadatas,
    )
    return dataset, holder


def dataframe_from_mot(holder: SimpleNamespace, mot_dir: Path, sequences: list[str]) -> pd.DataFrame:
    """Join a MOT condition back to cached rows for TrackLab's official exporter/evaluator."""
    image_info = holder.image_metadatas[["video_id", "frame", "file_path"]].copy()
    image_info["s14_frame"] = image_info["frame"].astype(int) + 1
    image_info["s14_seq"] = image_info["file_path"].map(lambda p: Path(str(p)).parts[-3])
    dets = holder.detections_pred.copy()
    dets["s14_index"] = dets.index
    dets = dets.merge(image_info[["s14_frame", "s14_seq"]], left_on="image_id", right_index=True, how="left")
    lookup: dict[tuple[str, int, tuple[float, ...]], list[int]] = defaultdict(list)
    for idx, r in dets.iterrows():
        lookup[(str(r["s14_seq"]), int(r["s14_frame"]), tuple(float(x) for x in r["bbox_ltwh"]))].append(idx)
    selected, track_ids = [], []
    for seq, rows in read_mot_dir(mot_dir, sequences).items():
        for row in rows:
            key = (seq, row["frame"], tuple(float(x) for x in row["bbox"]))
            candidates = lookup.get(key, [])
            if len(candidates) != 1:
                raise RuntimeError(f"Evaluator join failure {key}: {len(candidates)}")
            selected.append(candidates[0]); track_ids.append(int(row["base_id"]))
    pred = dets.loc[selected].copy()
    pred["track_id"] = track_ids
    return pred.drop(columns=["s14_index", "s14_frame", "s14_seq"])


def evaluate_condition(scope: str, condition_dir: Path, eval_run_dir: Path) -> dict[str, Any]:
    if eval_run_dir.exists():
        raise RuntimeError(f"Immutable eval dir already exists: {eval_run_dir}")
    eval_run_dir.mkdir(parents=True)
    cfg = compose_scope_config(eval_run_dir, scope)
    sequences = s09.load_split_lists()[0 if scope == "train32" else 1]
    old_cwd = Path.cwd()
    try:
        os.chdir(eval_run_dir)
        # TrackLab's DanceTrack result hook calls tl_wandb.log even when use_wandb=false;
        # initialize the offline shim so its module-level flag exists (no metric semantics change).
        s09.setup_offline_wandb(eval_run_dir)
        tl_wandb.init(cfg)
        dataset, holder = load_scope_state(scope, cfg)
        holder.detections_pred = dataframe_from_mot(holder, condition_dir, sequences)
        evaluator = instantiate(cfg.eval, tracking_dataset=dataset)
        evaluator.run(holder)
    finally:
        os.chdir(old_cwd)
    detailed = eval_run_dir / "eval/results/tracklab/pedestrian_detailed.csv"
    rows = metric_rows(detailed)
    if set(rows) != set(sequences) | {"COMBINED"}:
        raise RuntimeError("TrackEval sequence coverage mismatch")
    summary = {
        "scope": scope, "condition_dir": str(condition_dir), "evaluated_at": now_iso(),
        "detailed_csv": str(detailed), "combined": metric_preview(rows["COMBINED"]),
        "per_sequence": {s: metric_preview(rows[s]) for s in sequences},
    }
    json_dump(eval_run_dir / "evaluation_summary.json", summary)
    return summary


def cmd_stage_a_lock(_args: argparse.Namespace) -> None:
    s09.apply_s09_runtime_compat_patches()
    gpu_probe = s09.enforce_gpu_safety(require_gpu=False)
    if REPORT_DIR.exists():
        raise RuntimeError(f"Report directory already exists: {REPORT_DIR}")
    REPORT_DIR.mkdir(parents=True)
    (REPORT_DIR / "resolved_configs").mkdir()
    protocol = yaml.safe_load(PROTOCOL_PATH.read_text())
    shutil.copy2(PROTOCOL_PATH, REPORT_DIR / "protocol_snapshot.yaml")
    for scope in ("train32", "dev8"):
        cfg = compose_scope_config(RUNS_ROOT / f"_resolved_{scope}", scope)
        (REPORT_DIR / "resolved_configs" / f"t2_{scope}.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--short"], cwd=REPO_ROOT, text=True)
    assets = {}
    for name, path in {
        "protocol": PROTOCOL_PATH, "split": s09.SPLIT_PATH, "checkpoint": CKPT,
        "dev_state": DEV_STATE, "train_state": TRAIN_STATE,
        "parent_dev_summary": PARENT_DIR / "stage_eval_summary.json",
    }.items():
        assets[name] = {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
    source_snapshot = REPORT_DIR / "source_snapshot"
    source_snapshot.mkdir()
    shutil.copy2(__file__, source_snapshot / Path(__file__).name)
    shutil.copy2(REPO_ROOT / "scripts/run_s09_camel.py", source_snapshot / "run_s09_camel.py")
    runtime_lock = {
        "schema_version": "s14-runtime-lock-v1", "locked_at": now_iso(),
        "protocol_status_at_lock": protocol["status"], "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "git_head": head, "git_status_short_at_lock": dirty, "python": sys.executable,
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda, "cpu_probe": gpu_probe,
        "assets": assets,
        "source_sha256": {p.name: sha256_file(p) for p in source_snapshot.iterdir()},
        "scientific_results_seen_before_lock": ["S11 T2 dev8 baseline only; no S14 outputs existed"],
    }
    json_dump(REPORT_DIR / "runtime_lock.json", runtime_lock)
    commands = f"""#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1
export WANDB_MODE=offline
PY=/media/imc/data/mot-data/envs/s08-camel/bin/python
S14=/home/imc/yzy/MOT/scripts/run_s14_recovery.py

# Lock/tests/CPU reconstruction
CUDA_VISIBLE_DEVICES='' "$PY" "$S14" stage-a-lock
CUDA_VISIBLE_DEVICES='' "$PY" -m pytest /home/imc/yzy/MOT/tests/test_s14_recovery.py -v
CUDA_VISIBLE_DEVICES='' "$PY" "$S14" prepare-dev

# Exactly one T2@0.40 train32 trajectory replay; select a free physical GPU 1-7 after nvidia-smi.
CUDA_VISIBLE_DEVICES=<PHYSICAL_GPU_1_TO_7> "$PY" "$S14" replay-train --run-id train32_t2_th040_v1

# CPU-only calibration, one-time dev8 evaluation, diagnostics, and report export.
CUDA_VISIBLE_DEVICES='' "$PY" "$S14" calibrate
CUDA_VISIBLE_DEVICES='' "$PY" "$S14" evaluate-dev
CUDA_VISIBLE_DEVICES='' "$PY" "$S14" export-report
"""
    (REPORT_DIR / "commands.sh").write_text(commands)
    (REPORT_DIR / "commands.sh").chmod(0o755)
    json_dump(REPORT_DIR / "run_manifest.json", {
        "schema_version": "report-bundle-v1", "experiment_id": protocol["id"], "status": "RUNNING",
        "decision": "INCONCLUSIVE", "protocol": str(PROTOCOL_PATH), "runtime_lock": "runtime_lock.json",
        "planned_conditions": ["T2", "SINGLE", "ACCUM4"], "planned_scopes": ["train32", "dev8"],
        "attempts": [], "omissions": [],
    })
    print(json.dumps({"status": "LOCKED", "report_dir": str(REPORT_DIR)}, indent=2))


def cmd_prepare_dev(_args: argparse.Namespace) -> None:
    train32, dev8 = s09.load_split_lists()
    del train32
    joined = join_mot_to_state(read_mot_dir(PARENT_DIR / "mot_pred", dev8), state_sequence_tables(DEV_STATE, dev8))
    out_root = RUNS_ROOT / "dev8_parent_reconstruction_v1"
    if out_root.exists():
        raise RuntimeError(f"Attempt exists: {out_root}")
    t2_dir = out_root / "T2/mot_pred"
    write_condition(joined, t2_dir, "DISABLED", 0.0)
    mismatches = []
    for seq in dev8:
        if (t2_dir / f"{seq}.txt").read_bytes() != (PARENT_DIR / "mot_pred" / f"{seq}.txt").read_bytes():
            mismatches.append(seq)
    if mismatches:
        raise RuntimeError(f"Disabled adapter is not byte-equivalent: {mismatches}")
    summary = {
        "status": "COMPLETED", "scope": "dev8", "rows": sum(len(v) for v in joined.values()),
        "join_missing": 0, "join_ambiguous": 0, "byte_equivalent": True,
        "parent_mot_hashes": {s: sha256_file(PARENT_DIR / "mot_pred" / f"{s}.txt") for s in dev8},
        "reconstructed_mot_hashes": {s: sha256_file(t2_dir / f"{s}.txt") for s in dev8},
    }
    json_dump(out_root / "prepare_summary.json", summary)
    print(json.dumps(summary, indent=2))


def cmd_replay_train(args: argparse.Namespace) -> None:
    s09.apply_s09_runtime_compat_patches()
    gpu_info = s09.enforce_gpu_safety(require_gpu=True)
    run_dir = RUNS_ROOT / args.run_id
    if run_dir.exists():
        raise RuntimeError(f"Attempt exists: {run_dir}")
    run_dir.mkdir(parents=True)
    s09.setup_offline_wandb(run_dir)
    old_cwd = Path.cwd(); os.chdir(run_dir)
    try:
        train32, _ = s09.load_split_lists()
        cfg = compose_scope_config(run_dir, "train32")
        tl_wandb.init(cfg)
        dataset = instantiate(cfg.dataset)
        tracking_set = dataset.sets[cfg.dataset.eval_set]
        mod = instantiate(cfg.modules.track, device="cuda", tracking_dataset=dataset)
        override = OmegaConf.to_container(cfg.modules.track.override_camel_cfg, resolve=True) or {}
        override["sim_threshold"] = 0.40; override["use_computed_sim_threshold"] = False
        mod.CAMEL = type(mod.CAMEL).load_from_checkpoint(CKPT, map_location=mod.device, **override)
        if abs(float(mod.CAMEL.sim_threshold) - 0.40) > 1e-12 or bool(mod.CAMEL.use_computed_sim_threshold):
            raise RuntimeError("Resolved threshold is not the locked fixed 0.40")
        Tracklet.count = 1
        pipeline = Pipeline(models=[mod])
        state = TrackerState(tracking_set, pipeline=pipeline, **cfg.state)
        engine = instantiate(cfg.engine, modules=pipeline, tracker_state=state)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        engine.track_dataset()
        torch.cuda.synchronize(); elapsed = time.perf_counter() - t0
        peak = float(torch.cuda.max_memory_allocated(0) / (1024 ** 2))
        mot_dir = run_dir / "mot_pred"
        dataset.save_for_eval(state.detections_pred, state.image_metadatas, state.video_metadatas, str(mot_dir), "bbox_ltwh", False, is_ground_truth=False)
        evaluator = instantiate(cfg.eval, tracking_dataset=dataset)
        evaluator.run(state)
        rows = metric_rows(run_dir / "eval/results/tracklab/pedestrian_detailed.csv")
        if set(rows) != set(train32) | {"COMBINED"}:
            raise RuntimeError("train32 output coverage mismatch")
        summary = {
            "status": "COMPLETED", "run_id": args.run_id, "scope": "train32", "condition": "T2",
            "seed": 13, "sim_threshold": 0.40, "gpu": gpu_info, "tracking_seconds": elapsed,
            "gross_gpu_hours": elapsed / 3600.0, "peak_vram_mib": peak,
            "checkpoint": str(CKPT), "checkpoint_sha256": sha256_file(CKPT),
            "state": str(TRAIN_STATE), "state_sha256": sha256_file(TRAIN_STATE),
            "mot_hashes": {s: sha256_file(mot_dir / f"{s}.txt") for s in train32},
            "combined": metric_preview(rows["COMBINED"]),
        }
        json_dump(run_dir / "replay_summary.json", summary)
        print(json.dumps(summary, indent=2))
    finally:
        os.chdir(old_cwd)


def _selected_train_run() -> Path:
    candidates = sorted(RUNS_ROOT.glob("train32_t2_th040_v*/replay_summary.json"))
    complete = [p.parent for p in candidates if json.loads(p.read_text()).get("status") == "COMPLETED"]
    if len(complete) != 1:
        raise RuntimeError(f"Expected exactly one completed train replay, found {complete}")
    return complete[0]


def cmd_calibrate(_args: argparse.Namespace) -> None:
    train32, _ = s09.load_split_lists()
    parent = _selected_train_run()
    joined = join_mot_to_state(read_mot_dir(parent / "mot_pred", train32), state_sequence_tables(TRAIN_STATE, train32))
    root = RUNS_ROOT / "train32_calibration_v2"
    if root.exists():
        raise RuntimeError(f"Attempt exists: {root}")
    results = []
    # Preserve/evaluate T2 once in the calibration bundle.
    t2_dir = root / "T2/mot_pred"
    write_condition(joined, t2_dir, "DISABLED", 0.0)
    results.append({"condition": "T2", "threshold": None, **evaluate_condition("train32", t2_dir, root / "T2/eval_run")})
    for method in ("SINGLE", "ACCUM4"):
        for threshold in GRID:
            label = f"{method}_TH{int(round(threshold * 100)):03d}"
            mot_dir = root / label / "mot_pred"
            write_condition(joined, mot_dir, method, threshold)
            results.append({"condition": method, "threshold": threshold, **evaluate_condition("train32", mot_dir, root / label / "eval_run")})
    selected = {}
    for method in ("SINGLE", "ACCUM4"):
        candidates = [r for r in results if r["condition"] == method]
        winner = max(candidates, key=lambda r: (r["combined"]["AssA"], r["combined"]["HOTA"], r["threshold"]))
        selected[method] = winner["threshold"]
    json_dump(root / "calibration_summary.json", {
        "status": "COMPLETED", "selection_rule": "COMBINED AssA, then HOTA, then larger threshold",
        "results": results, "selected_thresholds": selected,
    })
    print(json.dumps({"selected_thresholds": selected}, indent=2))


def cmd_evaluate_dev(_args: argparse.Namespace) -> None:
    _, dev8 = s09.load_split_lists()
    prep = RUNS_ROOT / "dev8_parent_reconstruction_v1/T2/mot_pred"
    joined = join_mot_to_state(read_mot_dir(prep, dev8), state_sequence_tables(DEV_STATE, dev8))
    cal = json.loads((RUNS_ROOT / "train32_calibration_v2/calibration_summary.json").read_text())
    root = RUNS_ROOT / "dev8_evaluation_v1"
    if root.exists():
        raise RuntimeError(f"Attempt exists: {root}")
    results = []
    for method in ("T2", "SINGLE", "ACCUM4"):
        threshold = 0.0 if method == "T2" else float(cal["selected_thresholds"][method])
        mot_dir = root / method / "mot_pred"
        write_condition(joined, mot_dir, "DISABLED" if method == "T2" else method, threshold)
        summary = evaluate_condition("dev8", mot_dir, root / method / "eval_run")
        results.append({"condition": method, "threshold": None if method == "T2" else threshold, **summary})
    # Exact T2 reuse check against the authoritative parent.
    exact = all((root / "T2/mot_pred" / f"{s}.txt").read_bytes() == (PARENT_DIR / "mot_pred" / f"{s}.txt").read_bytes() for s in dev8)
    if not exact:
        raise RuntimeError("Final T2 condition differs from authoritative parent")
    by = {r["condition"]: r for r in results}
    acc = by["ACCUM4"]; single = by["SINGLE"]; t2 = by["T2"]
    wins_t2 = sum(acc["per_sequence"][s]["HOTA"] - t2["per_sequence"][s]["HOTA"] > 1e-8 for s in dev8)
    wins_single = sum(acc["per_sequence"][s]["HOTA"] - single["per_sequence"][s]["HOTA"] > 1e-8 for s in dev8)
    gates = {
        "HOTA_at_least_59_1": acc["combined"]["HOTA"] >= 59.1,
        "AssA_at_least_42_85": acc["combined"]["AssA"] >= 42.85,
        "HOTA_above_both": acc["combined"]["HOTA"] > max(t2["combined"]["HOTA"], single["combined"]["HOTA"]),
        "AssA_above_both": acc["combined"]["AssA"] > max(t2["combined"]["AssA"], single["combined"]["AssA"]),
        "IDF1_above_both": acc["combined"]["IDF1"] > max(t2["combined"]["IDF1"], single["combined"]["IDF1"]),
        "HOTA_video_wins_vs_T2_at_least_5": wins_t2 >= 5,
        "HOTA_video_wins_vs_SINGLE_at_least_5": wins_single >= 5,
        "paired_wrong_identity_less_than_SINGLE": None,
    }
    json_dump(root / "dev_evaluation_summary.json", {
        "status": "COMPLETED", "t2_byte_equivalent": exact, "results": results,
        "video_wins": {"vs_T2": wins_t2, "vs_SINGLE": wins_single}, "pre_diagnostic_gates": gates,
    })
    print(json.dumps({"combined": {k: v["combined"] for k, v in by.items()}, "gates": gates}, indent=2))


def cmd_export_report(_args: argparse.Namespace) -> None:
    raise RuntimeError("Report export is enabled only after the Stage D diagnostic command is implemented and run.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stage-a-lock").set_defaults(func=cmd_stage_a_lock)
    sub.add_parser("prepare-dev").set_defaults(func=cmd_prepare_dev)
    r = sub.add_parser("replay-train"); r.add_argument("--run-id", required=True); r.set_defaults(func=cmd_replay_train)
    sub.add_parser("calibrate").set_defaults(func=cmd_calibrate)
    sub.add_parser("evaluate-dev").set_defaults(func=cmd_evaluate_dev)
    sub.add_parser("export-report").set_defaults(func=cmd_export_report)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
