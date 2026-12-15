#!/usr/bin/env python3
"""S44 bidirectional anchor-packet graph, port-switch decomposition, output path tracer, SMOOTH, and 74-dim features."""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from s44_common import ANCHOR_IOU_THRESH, sha256_text


def box_iou_matrix_xywh_f64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Half-open box IoU matrix in float64 for [x, y, w, h] continuous boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    ax1 = a[:, 0:1]
    ay1 = a[:, 1:2]
    aw = np.maximum(a[:, 2:3], 0.0)
    ah = np.maximum(a[:, 3:4], 0.0)
    ax2 = ax1 + aw
    ay2 = ay1 + ah

    bx1 = b[None, :, 0]
    by1 = b[None, :, 1]
    bw = np.maximum(b[None, :, 2], 0.0)
    bh = np.maximum(b[None, :, 3], 0.0)
    bx2 = bx1 + bw
    by2 = by1 + bh

    iw = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    ih = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter = iw * ih
    union = (aw * ah) + (bw * bh) - inter
    out = np.zeros_like(inter, dtype=np.float64)
    valid = union > 0.0
    out[valid] = inter[valid] / union[valid]
    return out


def parse_mot_txt(txt_path: Path) -> dict:
    """Parse printed MOTChallenge txt rows preserving exact printed continuous xywh/scores and raw lines."""
    raw_lines = txt_path.read_text(encoding="utf-8").splitlines(keepends=True)
    n = len(raw_lines)
    frames = np.empty(n, dtype=np.int32)
    pids = np.empty(n, dtype=np.int32)
    boxes = np.empty((n, 4), dtype=np.float64)
    scores = np.empty(n, dtype=np.float64)
    seen_keys: set[tuple[int, int]] = set()
    for k, ln in enumerate(raw_lines):
        parts = ln.rstrip("\r\n").split(",")
        fr = int(parts[0])
        pid = int(parts[1])
        assert (fr, pid) not in seen_keys, f"Duplicate (frame={fr}, id={pid}) in {txt_path}"
        seen_keys.add((fr, pid))
        frames[k] = fr
        pids[k] = pid
        boxes[k] = [float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])]
        scores[k] = float(parts[6])
    text = "".join(raw_lines)
    return {
        "path": str(txt_path),
        "raw_lines": raw_lines,
        "text": text,
        "sha256": sha256_text(text),
        "frames": frames,
        "pids": pids,
        "boxes_xywh": boxes,
        "scores": scores,
    }


def _match_anchors(f_data: dict, r_data: dict) -> dict:
    """Per physical frame, sort by increasing F/R ID, Hungarian -IoU, retain IoU >= 0.50."""
    f_fr = f_data["frames"]
    f_id = f_data["pids"]
    f_bx = f_data["boxes_xywh"]
    r_fr = r_data["frames"]
    r_id = r_data["pids"]
    r_bx = r_data["boxes_xywh"]

    f_by_fr: dict[int, list[int]] = {}
    for i, fr in enumerate(f_fr):
        f_by_fr.setdefault(int(fr), []).append(i)
    r_by_fr: dict[int, list[int]] = {}
    for j, fr in enumerate(r_fr):
        r_by_fr.setdefault(int(fr), []).append(j)

    anchor_r_idx: dict[int, int] = {}
    anchor_iou: dict[int, float] = {}
    pairs_total = 0
    tie_frames = 0

    for fr in sorted(f_by_fr.keys() & r_by_fr.keys()):
        fi = sorted(f_by_fr[fr], key=lambda idx: int(f_id[idx]))
        ri = sorted(r_by_fr[fr], key=lambda idx: int(r_id[idx]))
        iou = box_iou_matrix_xywh_f64(f_bx[fi], r_bx[ri])
        row_ind, col_ind = linear_sum_assignment(-iou)
        for a, b in zip(row_ind, col_ind):
            v = float(iou[a, b])
            if v >= ANCHOR_IOU_THRESH:
                anchor_r_idx[fi[a]] = ri[b]
                anchor_iou[fi[a]] = v
                pairs_total += 1
        ge = iou[iou >= ANCHOR_IOU_THRESH]
        if len(ge) > 1 and len(np.unique(np.round(ge, 12))) < len(ge):
            tie_frames += 1

    return {
        "anchor_r_idx": anchor_r_idx,
        "anchor_iou": anchor_iou,
        "anchors": pairs_total,
        "unmatched_f": len(f_fr) - pairs_total,
        "unmatched_r": len(r_fr) - pairs_total,
        "tie_frames_ge050": tie_frames,
    }


def _chain_members_and_totals(n_pkts: int, directed_edges: list[tuple[int, int]], pkt_row_counts: list[int]) -> tuple[dict[int, int], dict[int, int], dict[int, list[int]], dict[int, int]]:
    """Build prev/next pointers and total row counts along maximal directed chains."""
    nxt = {u: v for (u, v) in directed_edges}
    prv = {v: u for (u, v) in directed_edges}
    chain_of_pkt: dict[int, list[int]] = {}
    chain_rows: dict[int, int] = {}
    for p in range(n_pkts):
        if p in prv:
            continue
        seq_pkts = [p]
        cur = p
        while cur in nxt:
            cur = nxt[cur]
            seq_pkts.append(cur)
        tot = sum(pkt_row_counts[x] for x in seq_pkts)
        for x in seq_pkts:
            chain_of_pkt[x] = seq_pkts
            chain_rows[x] = tot
    return nxt, prv, chain_of_pkt, chain_rows


def build_sequence_exchange_graph(seq: str, f_data: dict, r_data: dict) -> dict:
    """Build anchor packets, F/B links, port-separated switches, and union weak components."""
    f_fr = f_data["frames"]
    f_id = f_data["pids"]
    n_f = len(f_fr)
    r_id = r_data["pids"]

    m_res = _match_anchors(f_data, r_data)
    anchor_r_idx = m_res["anchor_r_idx"]
    anchor_iou = m_res["anchor_iou"]

    # Group F rows by fid sorted by physical frame
    by_fid: dict[int, list[int]] = {}
    for i in range(n_f):
        by_fid.setdefault(int(f_id[i]), []).append(i)
    for fid in by_fid:
        by_fid[fid].sort(key=lambda idx: int(f_fr[idx]))

    raw_packets: list[dict] = []
    private_packets = 0
    anchored_packets = 0
    max_f_id = int(np.max(f_id)) if n_f > 0 else 0

    for fid in sorted(by_fid):
        rows_fid = by_fid[fid]
        orig_first_row = rows_fid[0]
        anch_rows = [ri for ri in rows_fid if ri in anchor_r_idx]
        if not anch_rows:
            private_packets += 1
            raw_packets.append(
                {
                    "key": int(min(rows_fid)),
                    "fid": fid,
                    "row_indices": list(rows_fid),
                    "first_frame": int(f_fr[rows_fid[0]]),
                    "last_frame": int(f_fr[rows_fid[-1]]),
                    "is_private": True,
                    "r_id": None,
                    "anchor_f_idx": None,
                    "anchor_r_idx": None,
                    "anchor_frame": None,
                    "anchor_iou": 0.0,
                    "f_orig_start": True,
                }
            )
            continue

        grouped: dict[int, list[int]] = {a: [] for a in anch_rows}
        for ri in rows_fid:
            fr_r = int(f_fr[ri])
            # Attach to nearest anchor by abs frame distance; earlier wins on tie (anch_rows already sorted by frame)
            best_a = min(anch_rows, key=lambda a: (abs(fr_r - int(f_fr[a])), int(f_fr[a])))
            grouped[best_a].append(ri)

        for a in anch_rows:
            prows = sorted(grouped[a], key=lambda idx: int(f_fr[idx]))
            r_row = anchor_r_idx[a]
            anchored_packets += 1
            raw_packets.append(
                {
                    "key": int(min(prows)),
                    "fid": fid,
                    "row_indices": prows,
                    "first_frame": int(f_fr[prows[0]]),
                    "last_frame": int(f_fr[prows[-1]]),
                    "is_private": False,
                    "r_id": int(r_id[r_row]),
                    "anchor_f_idx": int(a),
                    "anchor_r_idx": int(r_row),
                    "anchor_frame": int(f_fr[a]),
                    "anchor_iou": float(anchor_iou[a]),
                    "f_orig_start": (prows[0] == orig_first_row),
                }
            )

    # Sort packets strictly by ascending packet key (min F file row index)
    raw_packets.sort(key=lambda p: p["key"])
    for idx, p in enumerate(raw_packets):
        p["pkt_idx"] = idx
    n_pkts = len(raw_packets)

    # Build F edges: consecutive packets on each F ID
    pkts_by_fid: dict[int, list[int]] = {}
    pkts_by_rid: dict[int, list[int]] = {}
    for idx, p in enumerate(raw_packets):
        pkts_by_fid.setdefault(p["fid"], []).append(idx)
        if not p["is_private"]:
            pkts_by_rid.setdefault(p["r_id"], []).append(idx)

    f_edges: list[tuple[int, int]] = []
    for fid, pidxs in pkts_by_fid.items():
        pidxs.sort(key=lambda x: raw_packets[x]["first_frame"])
        for a, b in zip(pidxs[:-1], pidxs[1:]):
            assert raw_packets[a]["last_frame"] < raw_packets[b]["first_frame"], f"{seq}: overlapping F packets {a}->{b}"
            f_edges.append((a, b))

    # Build B edges: consecutive anchored packets per R ID ordered by anchor_frame iff last_frame < first_frame
    b_edges: list[tuple[int, int]] = []
    dropped_overlap_b = 0
    for rid, pidxs in pkts_by_rid.items():
        pidxs.sort(key=lambda x: raw_packets[x]["anchor_frame"])
        for a, b in zip(pidxs[:-1], pidxs[1:]):
            if raw_packets[a]["last_frame"] < raw_packets[b]["first_frame"]:
                b_edges.append((a, b))
            else:
                dropped_overlap_b += 1

    f_set = set(f_edges)
    b_set = set(b_edges)
    common_edges = sorted(f_set & b_set)
    f_only = sorted(f_set - b_set)
    b_only = sorted(b_set - f_set)
    f_only_set = set(f_only)
    b_only_set = set(b_only)

    # Connected components of symmetric difference on PORTS: ('out', u) <-> ('in', v)
    port_adj: dict[tuple[str, int], list[tuple[str, int]]] = {}
    edge_lookup: dict[tuple[tuple[str, int], tuple[str, int]], tuple[int, int]] = {}
    for (u, v) in f_only + b_only:
        pu = ("out", u)
        pv = ("in", v)
        port_adj.setdefault(pu, []).append(pv)
        port_adj.setdefault(pv, []).append(pu)
        edge_lookup[(pu, pv)] = (u, v)

    visited_ports: set[tuple[str, int]] = set()
    raw_switches: list[dict] = []
    for port in sorted(port_adj.keys()):
        if port in visited_ports:
            continue
        q = deque([port])
        visited_ports.add(port)
        comp_ports = []
        while q:
            cur = q.popleft()
            comp_ports.append(cur)
            for nb in port_adj[cur]:
                if nb not in visited_ports:
                    visited_ports.add(nb)
                    q.append(nb)
        comp_set = set(comp_ports)
        comp_edges = sorted(
            (u, v) for (pu, pv), (u, v) in edge_lookup.items() if pu in comp_set and pv in comp_set
        )
        f_c = [e for e in comp_edges if e in f_only_set]
        b_c = [e for e in comp_edges if e in b_only_set]
        if f_c and b_c:
            sw_type = "replace"
        elif b_c:
            sw_type = "add_only"
        else:
            sw_type = "del_only"
        min_edge = min((raw_packets[u]["key"], raw_packets[v]["key"]) for (u, v) in comp_edges)
        max_dt = max(raw_packets[v]["first_frame"] - raw_packets[u]["last_frame"] for (u, v) in comp_edges)
        has_gap_b = any((raw_packets[v]["first_frame"] - raw_packets[u]["last_frame"]) >= 2 for (u, v) in b_c)
        raw_switches.append(
            {
                "min_edge_key": [int(min_edge[0]), int(min_edge[1])],
                "edges_all": comp_edges,
                "f_only": f_c,
                "b_only": b_c,
                "n_f": len(f_c),
                "n_b": len(b_c),
                "stratum": [len(f_c), len(b_c)],
                "type": sw_type,
                "max_dt": int(max_dt),
                "has_true_gap_b_candidate": bool(has_gap_b),
                "ports": [[pt[0], int(pt[1])] for pt in sorted(comp_ports)],
            }
        )

    raw_switches.sort(key=lambda s: (s["min_edge_key"][0], s["min_edge_key"][1]))
    for i, sw in enumerate(raw_switches):
        sw["switch_idx"] = i

    # Weak connected components of union graph F U B on PACKETS
    pkt_adj: dict[int, list[int]] = {i: [] for i in range(n_pkts)}
    for (u, v) in sorted(f_set | b_set):
        pkt_adj[u].append(v)
        pkt_adj[v].append(u)
    pkt_to_sws: dict[int, list[int]] = {}
    for sw in raw_switches:
        for (u, v) in sw["edges_all"]:
            pkt_to_sws.setdefault(u, []).append(sw["switch_idx"])
            pkt_to_sws.setdefault(v, []).append(sw["switch_idx"])

    vis_pkts = [False] * n_pkts
    weak_components: list[dict] = []
    for p0 in range(n_pkts):
        if vis_pkts[p0]:
            continue
        q = deque([p0])
        vis_pkts[p0] = True
        w_pkts = []
        while q:
            cur = q.popleft()
            w_pkts.append(cur)
            for nb in pkt_adj[cur]:
                if not vis_pkts[nb]:
                    vis_pkts[nb] = True
                    q.append(nb)
        w_pkts.sort()
        w_sws = sorted({si for pk in w_pkts for si in pkt_to_sws.get(pk, [])})
        if w_sws:
            w_min_key = int(min(raw_packets[pk]["key"] for pk in w_pkts))
            weak_components.append(
                {
                    "w_key": w_min_key,
                    "packet_indices": w_pkts,
                    "switch_indices": w_sws,
                    "m": len(w_sws),
                }
            )

    weak_components.sort(key=lambda w: w["w_key"])
    for wi, wc in enumerate(weak_components):
        wc["weak_idx"] = wi
        for j, sw_i in enumerate(wc["switch_indices"]):
            raw_switches[sw_i]["weak_idx"] = wi
            raw_switches[sw_i]["w_key"] = wc["w_key"]
            raw_switches[sw_i]["within_weak_rank"] = j

    # Diagnose open chains vs even cycles inside port components
    open_port_comps = 0
    cycle_port_comps = 0
    for sw in raw_switches:
        deg = {}
        for (u, v) in sw["edges_all"]:
            pu = ("out", u)
            pv = ("in", v)
            deg[pu] = deg.get(pu, 0) + 1
            deg[pv] = deg.get(pv, 0) + 1
        if all(d == 2 for d in deg.values()):
            cycle_port_comps += 1
        else:
            open_port_comps += 1

    return {
        "seq": seq,
        "n_f_rows": n_f,
        "n_r_rows": len(r_id),
        "max_f_id": max_f_id,
        "anchors": m_res["anchors"],
        "unmatched_f": m_res["unmatched_f"],
        "unmatched_r": m_res["unmatched_r"],
        "tie_frames_ge050": m_res["tie_frames_ge050"],
        "packets": raw_packets,
        "private_packets": private_packets,
        "anchored_packets": anchored_packets,
        "f_edges": f_edges,
        "b_edges": b_edges,
        "dropped_overlap_b_edges": dropped_overlap_b,
        "common_edges": common_edges,
        "f_only_edges": f_only,
        "b_only_edges": b_only,
        "switches": raw_switches,
        "weak_components": weak_components,
        "open_port_components": open_port_comps,
        "cycle_port_components": cycle_port_comps,
    }


def extract_switch_features_and_smooth(graph: dict, f_data: dict, r_data: dict) -> dict:
    """Compute immutable 74-dim float64 features and SMOOTH margin per switch (ZERO GT)."""
    packets = graph["packets"]
    n_pkts = len(packets)
    pkt_row_counts = [len(p["row_indices"]) for p in packets]

    c_next, c_prev, _c_chains, c_rows = _chain_members_and_totals(n_pkts, graph["common_edges"], pkt_row_counts)
    _fn, _fp, _fc, f_rows_total = _chain_members_and_totals(n_pkts, graph["f_edges"], pkt_row_counts)
    _bn, _bp, _bc, b_rows_total = _chain_members_and_totals(n_pkts, graph["b_edges"], pkt_row_counts)

    f_fr = f_data["frames"]
    f_bx = f_data["boxes_xywh"]
    f_sc = f_data["scores"]
    r_bx = r_data["boxes_xywh"]
    r_sc = r_data["scores"]

    # Map frame -> all F row indices for neighbor overlap computation
    f_by_frame: dict[int, np.ndarray] = {}
    tmp_fr: dict[int, list[int]] = {}
    for i, fr in enumerate(f_fr):
        tmp_fr.setdefault(int(fr), []).append(i)
    for fr, lst in tmp_fr.items():
        f_by_frame[fr] = np.asarray(lst, dtype=np.int64)

    def _neighbor_max_iou(row_idx: int) -> float:
        fr = int(f_fr[row_idx])
        others = f_by_frame[fr]
        others = others[others != row_idx]
        if len(others) == 0:
            return 0.0
        ious = box_iou_matrix_xywh_f64(f_bx[row_idx : row_idx + 1], f_bx[others])[0]
        return float(np.max(ious))

    def _sample_u_ending_at_x(u_idx: int) -> np.ndarray:
        pkts_u = [u_idx]
        cur = u_idx
        rows_acc = pkt_row_counts[cur]
        while rows_acc < 5 and cur in c_prev:
            cur = c_prev[cur]
            pkts_u.append(cur)
            rows_acc += pkt_row_counts[cur]
        pkts_u.reverse()
        rlist = [r for pk in pkts_u for r in packets[pk]["row_indices"]]
        return np.asarray(rlist[-5:], dtype=np.int64)

    def _sample_v_starting_at_y(v_idx: int) -> np.ndarray:
        rlist = list(packets[v_idx]["row_indices"])
        cur = v_idx
        while len(rlist) < 5 and cur in c_next:
            cur = c_next[cur]
            rlist.extend(packets[cur]["row_indices"])
        return np.asarray(rlist[:5], dtype=np.int64)

    def _velocity(row_idxs: np.ndarray) -> tuple[float, float]:
        if len(row_idxs) <= 1:
            return 0.0, 0.0
        r0 = int(row_idxs[0])
        r1 = int(row_idxs[-1])
        dt_s = float(int(f_fr[r1]) - int(f_fr[r0]))
        if dt_s <= 0.0:
            return 0.0, 0.0
        cx0 = f_bx[r0, 0] + 0.5 * max(1.0, f_bx[r0, 2])
        cy0 = f_bx[r0, 1] + 0.5 * max(1.0, f_bx[r0, 3])
        cx1 = f_bx[r1, 0] + 0.5 * max(1.0, f_bx[r1, 2])
        cy1 = f_bx[r1, 1] + 0.5 * max(1.0, f_bx[r1, 3])
        return float((cx1 - cx0) / dt_s), float((cy1 - cy0) / dt_s)

    def _edge_18_and_reward(u_idx: int, v_idx: int) -> tuple[np.ndarray, float]:
        pu = packets[u_idx]
        pv = packets[v_idx]
        x = int(pu["row_indices"][-1])
        y = int(pv["row_indices"][0])
        tx = int(f_fr[x])
        ty = int(f_fr[y])
        dt = float(ty - tx)
        bx_x = f_bx[x]
        bx_y = f_bx[y]
        wx = max(1.0, float(bx_x[2]))
        hx = max(1.0, float(bx_x[3]))
        wy = max(1.0, float(bx_y[2]))
        hy = max(1.0, float(bx_y[3]))
        h = 0.5 * (hx + hy)

        cx_x = float(bx_x[0]) + 0.5 * wx
        cy_x = float(bx_x[1]) + 0.5 * hx
        cx_y = float(bx_y[0]) + 0.5 * wy
        cy_y = float(bx_y[1]) + 0.5 * hy
        dx = cx_y - cx_x
        dy = cy_y - cy_x

        su = _sample_u_ending_at_x(u_idx)
        sv = _sample_v_starting_at_y(v_idx)
        vx_x, vy_x = _velocity(su)
        vx_y, vy_y = _velocity(sv)

        norm_d = math.hypot(dx, dy)
        norm_vx_err = math.hypot(dx - dt * vx_x, dy - dt * vy_x)
        norm_vy_err = math.hypot(dx - dt * vx_y, dy - dt * vy_y)
        norm_dv = math.hypot(vx_x - vx_y, vy_x - vy_y)
        iou_xy = float(box_iou_matrix_xywh_f64(bx_x[None, :], bx_y[None, :])[0, 0])
        abs_log_w = abs(math.log(wy / wx))
        abs_log_h = abs(math.log(hy / hx))

        ax_f = int(pu["anchor_f_idx"])
        ay_f = int(pv["anchor_f_idx"])
        ax_r = int(pu["anchor_r_idx"])
        ay_r = int(pv["anchor_r_idx"])
        t_ax = int(pu["anchor_frame"])
        t_ay = int(pv["anchor_frame"])
        iou_ax = float(box_iou_matrix_xywh_f64(f_bx[ax_f : ax_f + 1], r_bx[ax_r : ax_r + 1])[0, 0])
        iou_ay = float(box_iou_matrix_xywh_f64(f_bx[ay_f : ay_f + 1], r_bx[ay_r : ay_r + 1])[0, 0])

        vec = np.array(
            [
                math.log1p(dt),
                iou_xy,
                norm_d / h,
                norm_vx_err / h,
                norm_vy_err / h,
                norm_dv / h,
                abs_log_w,
                abs_log_h,
                min(float(f_sc[x]), float(f_sc[y])),
                max(_neighbor_max_iou(x), _neighbor_max_iou(y)),
                math.log1p(float(c_rows[u_idx])),
                math.log1p(float(c_rows[v_idx])),
                iou_ax,
                iou_ay,
                min(float(r_sc[ax_r]), float(r_sc[ay_r])),
                math.log1p(float(abs(tx - t_ax) + abs(ty - t_ay))),
                math.log1p(float(f_rows_total[u_idx])),
                math.log1p(float(b_rows_total[v_idx])),
            ],
            dtype=np.float64,
        )
        smooth_rew = 1.0 - (norm_vx_err + norm_vy_err) / (2.0 * h) - abs_log_h
        return vec, float(smooth_rew)

    n_sw = len(graph["switches"])
    feats = np.zeros((n_sw, 74), dtype=np.float64)
    smooth_margins = np.zeros(n_sw, dtype=np.float64)

    for sw in graph["switches"]:
        si = sw["switch_idx"]
        f_vecs = []
        f_rews = []
        for (u_i, v_i) in sw["f_only"]:
            v18, rw = _edge_18_and_reward(u_i, v_i)
            f_vecs.append(v18)
            f_rews.append(rw)
        b_vecs = []
        b_rews = []
        for (u_i, v_i) in sw["b_only"]:
            v18, rw = _edge_18_and_reward(u_i, v_i)
            b_vecs.append(v18)
            b_rews.append(rw)

        def _agg(vecs: list[np.ndarray]) -> np.ndarray:
            if not vecs:
                return np.zeros(37, dtype=np.float64)
            arr = np.vstack(vecs)
            return np.concatenate(
                [
                    np.array([float(len(vecs))], dtype=np.float64),
                    np.mean(arr, axis=0),
                    np.max(arr, axis=0),
                ]
            )

        row74 = np.concatenate([_agg(f_vecs), _agg(b_vecs)])
        assert np.isfinite(row74).all(), f"Non-finite feature in {graph['seq']} sw={si}"
        feats[si] = row74
        smooth_margins[si] = float(sum(b_rews) - sum(f_rews))

    return {"features_74": feats, "smooth_margins": smooth_margins}


def trace_output_ids(graph: dict, bits: list[int] | np.ndarray, f_raw_lines: list[str] | None = None) -> dict:
    """Trace paths for a 0/1 bitmask over switches, assign output IDs, and optionally render col-2 txt."""
    switches = graph["switches"]
    packets = graph["packets"]
    n_pkts = len(packets)
    n_rows = graph["n_f_rows"]

    active_edges = list(graph["common_edges"])
    for sw, bit in zip(switches, bits):
        active_edges.extend(sw["b_only"] if int(bit) == 1 else sw["f_only"])

    nxt = {}
    has_in = [False] * n_pkts
    for (u, v) in active_edges:
        assert u not in nxt, f"Out-degree > 1 on packet {u}"
        assert not has_in[v], f"In-degree > 1 on packet {v}"
        nxt[u] = v
        has_in[v] = True

    out_ids = np.empty(n_rows, dtype=np.int32)
    next_fresh = int(graph["max_f_id"]) + 1
    n_paths = 0
    n_reused_fid = 0
    n_fresh_id = 0

    # Packets are already indexed in strictly ascending packet key
    for p0 in range(n_pkts):
        if has_in[p0]:
            continue
        n_paths += 1
        pkt0 = packets[p0]
        if pkt0["f_orig_start"]:
            oid = int(pkt0["fid"])
            n_reused_fid += 1
        else:
            oid = next_fresh
            next_fresh += 1
            n_fresh_id += 1
        cur = p0
        while True:
            for r_i in packets[cur]["row_indices"]:
                out_ids[r_i] = oid
            if cur not in nxt:
                break
            cur = nxt[cur]

    text = None
    if f_raw_lines is not None:
        assert len(f_raw_lines) == n_rows
        out_lines = []
        for ln, nid in zip(f_raw_lines, out_ids):
            parts = ln.rstrip("\r\n").split(",")
            parts[1] = str(int(nid))
            out_lines.append(",".join(parts) + "\n")
        text = "".join(out_lines)

    return {
        "out_ids": out_ids,
        "text": text,
        "sha256": sha256_text(text) if text is not None else None,
        "n_paths": n_paths,
        "n_reused_fid": n_reused_fid,
        "n_fresh_id": n_fresh_id,
    }
