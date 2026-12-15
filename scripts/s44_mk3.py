#!/usr/bin/env python3
"""CPU-only MK3 forward & reverse decoder (separated from GPU worker because s42_common clears CUDA)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

from s36_st_idc import (
    _compute_pair_bridge,
    _endpoint_kinematics,
    _is_candidate_plausible,
)
from s42_decoders import build_mix_tracklets_from_cache
from s44_common import MK3_LOOKAHEAD, MK3_THRESH, sha256_text


def replay_mk3_from_npz(
    seq: str,
    cache_npz: Path,
    alpha: float,
    reverse_f_end: int | None = None,
) -> dict:
    """Run MK3 (0.35, W=60) in cache time; if reverse_f_end is set, map internal t back to phys = f_end + 1 - t and sort by (frame, id)."""
    trs_raw, img_wh = build_mix_tracklets_from_cache(cache_npz, alpha=alpha)
    if not trs_raw:
        return {
            "seq": seq,
            "img_wh": img_wh,
            "rows": 0,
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
    emitted: list[tuple[int, int, float, float, float, float, float]] = []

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
                        _feat17, kin_sc, _avg_err = _compute_pair_bridge(trs[ii], ends_map[ii], trs[jj], heads_map[jj], h_obs_len[jj])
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
                out_tid = int(trs[root_idx].tid)
                if out_tid in seen_ids_frame:
                    continue
                seen_ids_frame.add(out_tid)
                x1, y1, x2, y2 = map(float, box)
                w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
                out_fr = (int(reverse_f_end) + 1 - int(t_emit)) if reverse_f_end is not None else int(t_emit)
                emitted.append((out_fr, out_tid, x1, y1, w, h, sc))

    emitted.sort(key=lambda r: (r[0], r[1]))
    seen_out_keys: set[tuple[int, int]] = set()
    for r in emitted:
        key = (r[0], r[1])
        assert key not in seen_out_keys, f"Duplicate emitted key {key} in {seq}"
        assert all(np.isfinite([r[2], r[3], r[4], r[5], r[6]])), f"Non-finite emitted row in {seq}"
        seen_out_keys.add(key)

    raw_lines = [
        f"{int(fr)},{int(tid)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{sc:.4f},-1,-1,-1\n"
        for (fr, tid, x, y, w, h, sc) in emitted
    ]
    text = "".join(raw_lines)
    return {
        "seq": seq,
        "img_wh": img_wh,
        "rows": len(raw_lines),
        "raw_lines": raw_lines,
        "text": text,
        "sha256": sha256_text(text),
    }


def write_text_file(text: str, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return sha256_text(text)
