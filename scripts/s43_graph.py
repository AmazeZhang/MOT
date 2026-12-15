#!/usr/bin/env python3
"""S43 candidate cycle graphs (15f cuts, >=3 row vertices, IoU>=0.10, |V|<=8, k=2/3/4 cycles) & bijective propagation."""

from collections import deque
import numpy as np

from s43_common import (
    BLOCK_SIZE,
    CYCLE_LENGTHS,
    EDGE_IOU_THRESH,
    MAX_COMP_VERTICES,
    MIN_NODE_ROWS,
)


def block_ranges(seq_len: int, block_size: int = BLOCK_SIZE) -> list[tuple[int, int]]:
    out = []
    start = 1
    while start <= seq_len:
        out.append((start, min(seq_len, start + block_size - 1)))
        start += block_size
    return out


def box_iou_half_open(a: np.ndarray, b: np.ndarray) -> float:
    """Half-open box IoU without +1 epsilon: a, b are [x, y, w, h] in float64."""
    ax1, ay1, aw, ah = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx1, by1, bw, bh = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return 0.0
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax1 + aw, bx1 + bw)
    iy2 = min(ay1 + ah, by1 + bh)
    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0.0 else 0.0


def _enumerate_cycles_in_component(verts: list[int], adj: dict[int, set[int]]) -> list[tuple[int, ...]]:
    """Enumerate all canonical simple directed cycles of length 2, 3, 4 (smallest ID first; k=3,4 include both orientations)."""
    v_sorted = sorted(verts)
    cycles: set[tuple[int, ...]] = set()
    for start in v_sorted:
        # 2-cycles {start, v} with v > start -> one canonical cycle (start, v)
        for v in sorted(adj[start]):
            if v > start:
                cycles.add((start, v))

        # 3-cycles and 4-cycles starting at `start`, visiting only vertices > start
        for v1 in sorted(adj[start]):
            if v1 <= start:
                continue
            for v2 in sorted(adj[v1]):
                if v2 <= start or v2 == v1:
                    continue
                if start in adj[v2]:
                    cycles.add((start, v1, v2))
                for v3 in sorted(adj[v2]):
                    if v3 <= start or v3 == v1 or v3 == v2:
                        continue
                    if start in adj[v3]:
                        cycles.add((start, v1, v2, v3))
    return sorted(cycles)


def build_sequence_candidate_graph(mk3_seq: dict, seq_len: int) -> dict:
    """Build blind 15f block graph, components, candidate cycles (k=2,3,4), and participating node sample indices."""
    seq = mk3_seq["seq"]
    frames = mk3_seq["frames"]
    mk3_ids = mk3_seq["mk3_ids"]
    boxes = mk3_seq["boxes_xywh"]
    s0_tids = mk3_seq["s0_tids"]

    brs = block_ranges(seq_len)
    n_blocks = len(brs)

    # Group rows per block by mk3_id
    block_row_indices: list[list[int]] = [[] for _ in range(n_blocks)]
    block_by_id: list[dict[int, list[int]]] = [{} for _ in range(n_blocks)]
    # Quick block lookup: block_idx = (frame - 1) // BLOCK_SIZE
    for row_i, (fr, mid) in enumerate(zip(frames, mk3_ids)):
        b_idx = (int(fr) - 1) // BLOCK_SIZE
        assert 0 <= b_idx < n_blocks, f"Frame {fr} outside 1..{seq_len} in {seq}"
        block_row_indices[b_idx].append(row_i)
        block_by_id[b_idx].setdefault(int(mid), []).append(row_i)

    # Map frame -> {mk3_id: row_idx} per block for fast common-frame overlap checks
    block_id_fr_map: list[dict[int, dict[int, int]]] = [{} for _ in range(n_blocks)]
    for b_idx in range(n_blocks):
        for mid, rlist in block_by_id[b_idx].items():
            # Verify sorted by frame (MK3 rows are sorted by (frame, tid))
            for k in range(len(rlist) - 1):
                assert frames[rlist[k]] < frames[rlist[k + 1]], f"Duplicate/unsorted frame in {seq} mid={mid}"
            block_id_fr_map[b_idx][mid] = {int(frames[r]): r for r in rlist}

    cuts = []
    participating_nodes: dict[tuple[int, int], dict] = {}
    stats = {
        "seq": seq,
        "seq_len": seq_len,
        "total_blocks": n_blocks,
        "total_cuts": max(0, n_blocks - 1),
        "cuts_with_candidates": 0,
        "eligible_components_le8": 0,
        "skipped_components_gt8": 0,
        "skipped_vertices_gt8": 0,
        "cycles_by_k": {"2": 0, "3": 0, "4": 0},
    }

    for cut_idx in range(1, n_blocks):
        left_b = cut_idx - 1
        right_b = cut_idx
        b_start, b_end = brs[right_b]
        left_map = block_by_id[left_b]
        right_map = block_by_id[right_b]

        eligible = sorted(
            mid
            for mid in (set(left_map.keys()) & set(right_map.keys()))
            if len(left_map[mid]) >= MIN_NODE_ROWS and len(right_map[mid]) >= MIN_NODE_ROWS
        )

        adj: dict[int, set[int]] = {u: set() for u in eligible}
        for i in range(len(eligible)):
            u = eligible[i]
            u_l = block_id_fr_map[left_b][u]
            u_r = block_id_fr_map[right_b][u]
            for j in range(i + 1, len(eligible)):
                v = eligible[j]
                v_l = block_id_fr_map[left_b][v]
                v_r = block_id_fr_map[right_b][v]
                connected = False
                for fr in u_l.keys() & v_l.keys():
                    if box_iou_half_open(boxes[u_l[fr]], boxes[v_l[fr]]) >= EDGE_IOU_THRESH:
                        connected = True
                        break
                if not connected:
                    for fr in u_r.keys() & v_r.keys():
                        if box_iou_half_open(boxes[u_r[fr]], boxes[v_r[fr]]) >= EDGE_IOU_THRESH:
                            connected = True
                            break
                if connected:
                    adj[u].add(v)
                    adj[v].add(u)

        # Connected components
        visited: set[int] = set()
        components_ok = []
        components_skipped = []
        for u in eligible:
            if u in visited:
                continue
            comp = []
            q = deque([u])
            visited.add(u)
            while q:
                cur = q.popleft()
                comp.append(cur)
                for nb in sorted(adj[cur]):
                    if nb not in visited:
                        visited.add(nb)
                        q.append(nb)
            comp.sort()
            if len(comp) < 2:
                continue
            if len(comp) > MAX_COMP_VERTICES:
                components_skipped.append(comp)
                stats["skipped_components_gt8"] += 1
                stats["skipped_vertices_gt8"] += len(comp)
            else:
                cyc_list = _enumerate_cycles_in_component(comp, adj)
                if cyc_list:
                    stats["eligible_components_le8"] += 1
                    for c in cyc_list:
                        stats["cycles_by_k"][str(len(c))] += 1
                    comp_verts_in_cycles = sorted({v for c in cyc_list for v in c})
                    for b_i in (left_b, right_b):
                        for v in comp_verts_in_cycles:
                            key = (b_i, v)
                            if key not in participating_nodes:
                                rlist = block_by_id[b_i][v]
                                n_rows = len(rlist)
                                s_pos = [0, (n_rows - 1) // 2, n_rows - 1]
                                sample_rows = [rlist[p] for p in s_pos]
                                participating_nodes[key] = {
                                    "seq": seq,
                                    "block_idx": b_i,
                                    "mk3_id": v,
                                    "n_rows": n_rows,
                                    "all_row_indices": list(rlist),
                                    "sample_row_indices": sample_rows,
                                    "sample_frames": [int(frames[ri]) for ri in sample_rows],
                                    "sample_s0_tids": [int(s0_tids[ri]) for ri in sample_rows],
                                    "sample_boxes_xywh": [boxes[ri].tolist() for ri in sample_rows],
                                }
                    edges_comp = sorted((a, b) for a in comp for b in adj[a] if a < b)
                    components_ok.append(
                        {
                            "vertices": comp,
                            "edges": edges_comp,
                            "cycles": cyc_list,
                        }
                    )

        if components_ok:
            stats["cuts_with_candidates"] += 1

        cuts.append(
            {
                "cut_idx": cut_idx,
                "left_block": left_b,
                "right_block": right_b,
                "right_block_range": [b_start, b_end],
                "eligible_ids": eligible,
                "components": components_ok,
                "skipped_components_gt8": components_skipped,
            }
        )

    return {
        "seq": seq,
        "seq_len": seq_len,
        "block_ranges": brs,
        "block_row_indices": block_row_indices,
        "block_by_id": block_by_id,
        "cuts": cuts,
        "participating_nodes": participating_nodes,
        "stats": stats,
    }


def propagate_ids_from_cut_cycles(mk3_seq: dict, graph: dict, chosen_cycles_by_cut: dict[int, list[tuple[int, ...]]]) -> dict:
    """Propagate bijective ID mapping sequentially across blocks starting from block 0 identity."""
    n_rows = len(mk3_seq["frames"])
    mk3_ids = mk3_seq["mk3_ids"]
    out_ids = np.empty(n_rows, dtype=np.int32)

    # Block 0 always identity
    p_map: dict[int, int] = {}
    for r_i in graph["block_row_indices"][0]:
        out_ids[r_i] = int(mk3_ids[r_i])

    # Cuts t = 1 .. n_blocks - 1 decide block t output IDs using P_prev(pi^-1(j))
    p_history = {0: dict(p_map)}
    for cut in graph["cuts"]:
        c_idx = cut["cut_idx"]
        b_idx = cut["right_block"]
        cycles = chosen_cycles_by_cut.get(c_idx, [])
        # Simultaneous update from previous P mapping
        p_next = dict(p_map)
        for cyc in cycles:
            k = len(cyc)
            for i in range(k):
                src_i = cyc[i]
                dst_j = cyc[(i + 1) % k]
                p_next[dst_j] = p_map.get(src_i, src_i)
        p_map = p_next
        p_history[c_idx] = dict(p_map)
        for r_i in graph["block_row_indices"][b_idx]:
            orig_id = int(mk3_ids[r_i])
            out_ids[r_i] = p_map.get(orig_id, orig_id)

    return {"out_ids": out_ids, "p_history": p_history}
