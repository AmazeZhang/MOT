#!/usr/bin/env python3
"""Exact MK3 replay carrying immutable source keys (seq, frame, S0_tid) and byte-preserving col-2 ID rewriting."""

from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

from s36_st_idc import (
    _compute_pair_bridge,
    _endpoint_kinematics,
    _is_candidate_plausible,
)
from s42_decoders import build_mix_tracklets_from_cache
from s43_common import (
    MK3_LOOKAHEAD,
    MK3_THRESH,
    S36_CACHE_DIR,
    S42_004_MK3_DIR,
    S42_004_R2_LOCK,
    read_json,
    sha256_file,
    sha256_text,
)


def replay_mk3_with_source_keys(seq: str, alpha: float) -> dict:
    """Replay S42 MK3 (kinematic 0.35, W=60) and retain immutable source keys (seq, frame, S0_tid) per emitted row."""
    cnpz = S36_CACHE_DIR / f"{seq}.npz"
    trs_raw, img_wh = build_mix_tracklets_from_cache(cnpz, alpha=alpha)
    if not trs_raw:
        return {
            "seq": seq,
            "img_wh": img_wh,
            "frames": np.zeros(0, dtype=np.int32),
            "mk3_ids": np.zeros(0, dtype=np.int32),
            "boxes_xywh": np.zeros((0, 4), dtype=np.float64),
            "scores": np.zeros(0, dtype=np.float64),
            "s0_tids": np.zeros(0, dtype=np.int32),
            "raw_lines": [],
            "text": "",
            "sha256": sha256_text(""),
        }

    trs = sorted(trs_raw, key=lambda x: (x.t_start, x.tid))
    max_frame_all = max(tr.t_end for tr in trs)

    used_tails: set[int] = set()
    used_heads: set[int] = set()
    parent_of: dict[int, int] = {}

    tails_by_end: dict[int, list[int]] = {}
    heads_by_start: dict[int, list[int]] = {}
    for idx, tr in enumerate(trs):
        tails_by_end.setdefault(tr.t_end, []).append(idx)
        heads_by_start.setdefault(tr.t_start, []).append(idx)

    def resolve_root(idx: int) -> int:
        while idx in parent_of:
            idx = parent_of[idx]
        return idx

    obs_by_frame: dict[int, list[tuple[int, np.ndarray, float]]] = {}
    for idx, tr in enumerate(trs):
        for k, fr in enumerate(tr.frames):
            obs_by_frame.setdefault(int(fr), []).append((idx, tr.boxes[k], float(tr.scores[k])))

    tail_kin_cache: dict[int, tuple] = {}
    emitted_with_key: list[tuple[int, int, float, float, float, float, float, int]] = []

    for cur_t in range(1, max_frame_all + MK3_LOOKAHEAD + 1):
        t_emit = cur_t - MK3_LOOKAHEAD
        expiring_tails = [idx for idx in tails_by_end.get(t_emit, []) if idx not in used_tails] if t_emit >= 1 else []
        expiring_heads = [idx for idx in heads_by_start.get(t_emit, []) if idx not in used_heads] if t_emit >= 1 else []

        if expiring_tails or expiring_heads:
            win_tails = [
                idx for idx, tr in enumerate(trs)
                if idx not in used_tails and t_emit <= tr.t_end < cur_t and tr.t_end <= max_frame_all
            ]
            win_heads = [
                idx for idx, tr in enumerate(trs)
                if idx not in used_heads and (t_emit - 3) <= tr.t_start <= cur_t
            ]
            if win_tails and win_heads:
                ends_map = {}
                for idx in win_tails:
                    if idx not in tail_kin_cache:
                        tail_kin_cache[idx] = _endpoint_kinematics(trs[idx], True)
                    ends_map[idx] = tail_kin_cache[idx]

                heads_map = {}
                h_obs_len = {}
                for idx in win_heads:
                    tr_h = trs[idx]
                    end_pos = int(np.searchsorted(tr_h.frames, cur_t, side="right"))
                    heads_map[idx] = _endpoint_kinematics(tr_h, False, end_idx=end_pos)
                    h_obs_len[idx] = end_pos

                edges_raw = []
                kin_scores = []
                for ii in win_tails:
                    for jj in win_heads:
                        if ii == jj:
                            continue
                        if not _is_candidate_plausible(trs[ii], ends_map[ii], trs[jj], heads_map[jj]):
                            continue
                        if resolve_root(ii) == resolve_root(jj):
                            continue
                        feat17, kin_sc, avg_err = _compute_pair_bridge(trs[ii], ends_map[ii], trs[jj], heads_map[jj], h_obs_len[jj])
                        edges_raw.append((ii, jj))
                        kin_scores.append(kin_sc)

                if edges_raw:
                    t_idx_pos = {ii: r for r, ii in enumerate(win_tails)}
                    h_idx_pos = {jj: c for c, jj in enumerate(win_heads)}
                    cost = np.full((len(win_tails), len(win_heads)), 1e6, dtype=np.float64)
                    for k, (ii, jj) in enumerate(edges_raw):
                        p_k = float(kin_scores[k])
                        r, c = t_idx_pos[ii], h_idx_pos[jj]
                        if p_k >= MK3_THRESH:
                            cost[r, c] = 1.0 - p_k
                    ri, ci = linear_sum_assignment(cost)
                    exp_t_set = set(expiring_tails)
                    exp_h_set = set(expiring_heads)
                    for r, c in zip(ri, ci):
                        if cost[r, c] >= 1e5:
                            continue
                        ii, jj = win_tails[r], win_heads[c]
                        if (ii in exp_t_set) or (jj in exp_h_set):
                            parent_of[jj] = ii
                            used_tails.add(ii)
                            used_heads.add(jj)

        if t_emit >= 1:
            seen_ids_frame: set[int] = set()
            for tr_idx, box, sc in obs_by_frame.get(t_emit, []):
                root_idx = resolve_root(tr_idx)
                out_tid = trs[root_idx].tid
                if out_tid in seen_ids_frame:
                    continue
                seen_ids_frame.add(out_tid)
                x1, y1, x2, y2 = map(float, box)
                w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
                s0_tid = int(trs[tr_idx].tid)
                emitted_with_key.append((t_emit, out_tid, x1, y1, w, h, sc, s0_tid))

    # Sort identically to s36_st_idc.link_tracklets_bounded: (frame, out_tid)
    emitted_with_key.sort(key=lambda r: (r[0], r[1]))

    raw_lines = [
        f"{int(fr)},{int(tid)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{sc:.4f},-1,-1,-1\n"
        for (fr, tid, x, y, w, h, sc, _s0) in emitted_with_key
    ]
    text = "".join(raw_lines)
    # Parse back exact printed xywh floats so downstream box overlap / rendering uses exact MK3 text values!
    parsed_boxes = np.empty((len(raw_lines), 4), dtype=np.float64)
    parsed_scores = np.empty(len(raw_lines), dtype=np.float64)
    for k, ln in enumerate(raw_lines):
        parts = ln.split(",")
        parsed_boxes[k] = [float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])]
        parsed_scores[k] = float(parts[6])

    return {
        "seq": seq,
        "img_wh": img_wh,
        "frames": np.array([r[0] for r in emitted_with_key], dtype=np.int32),
        "mk3_ids": np.array([r[1] for r in emitted_with_key], dtype=np.int32),
        "boxes_xywh": parsed_boxes,
        "scores": parsed_scores,
        "s0_tids": np.array([r[7] for r in emitted_with_key], dtype=np.int32),
        "raw_lines": raw_lines,
        "text": text,
        "sha256": sha256_text(text),
    }


def verify_dev8_locked_mk3_exact(dev8: list[str], alpha: float) -> dict:
    """Verify byte-for-byte MK3 replay vs S42 004 locked MK3 predictions (78,531 rows)."""
    r2_lock = read_json(S42_004_R2_LOCK)["hashes"]["MK3"]
    total_rows = 0
    per_seq = {}
    mk3_data = {}
    for seq in dev8:
        rep = replay_mk3_with_source_keys(seq, alpha)
        locked_p = S42_004_MK3_DIR / f"{seq}.txt"
        locked_text = locked_p.read_text()
        locked_sha = sha256_file(locked_p)
        assert locked_sha == r2_lock[seq]["sha256"], f"S42 004 MK3 R2 lock SHA mismatch on {seq}"
        assert rep["text"] == locked_text, f"MK3 byte-for-byte replay mismatch on {seq}"
        assert rep["sha256"] == locked_sha
        # Confirm direct reuse of locked raw lines preserves byte equivalence
        total_rows += len(rep["raw_lines"])
        per_seq[seq] = {"rows": len(rep["raw_lines"]), "sha256": locked_sha, "byte_identical": True}
        mk3_data[seq] = rep
    assert total_rows == 78531, f"Expected 78531 MK3 dev8 rows, got {total_rows}"
    return {"total_rows": total_rows, "per_sequence": per_seq, "mk3_data": mk3_data}


def write_relabelled_mk3(raw_lines: list[str], new_ids: np.ndarray, out_txt: Path) -> str:
    """Emit relabelled MK3 txt replacing ONLY column 2 (integer ID) without re-sorting or altering other columns."""
    assert len(raw_lines) == len(new_ids)
    out_lines = []
    seen_keys: set[tuple[int, int]] = set()
    for ln, nid in zip(raw_lines, new_ids):
        parts = ln.rstrip("\n").split(",")
        fr_i = int(parts[0])
        nid_i = int(nid)
        assert (fr_i, nid_i) not in seen_keys, f"Duplicate (frame={fr_i}, id={nid_i}) after bijection!"
        seen_keys.add((fr_i, nid_i))
        parts[1] = str(nid_i)
        out_lines.append(",".join(parts) + "\n")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(out_lines)
    out_txt.write_text(text)
    return sha256_text(text)
