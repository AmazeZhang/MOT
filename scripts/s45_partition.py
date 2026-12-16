#!/usr/bin/env python3
"""S45 anchor-cell partitioning, per-parent block decomposition, mixed rendering, overlap census, and anchor-only diagnostic."""

from __future__ import annotations

from collections import defaultdict
import numpy as np

from s44_common import sha256_text
from s44_graph import _match_anchors, box_iou_matrix_xywh_f64, parse_mot_txt  # noqa: E402


def build_s45_partition(seq: str, f_data: dict, r_data: dict, seq_len: int) -> dict:
    """Partition F and R rows into ordered (fid, rid) anchor cells + optional last extra cell of fully unpaired tracks."""
    m_res = _match_anchors(f_data, r_data)
    anchor_r_idx: dict[int, int] = m_res["anchor_r_idx"]
    anchor_iou: dict[int, float] = m_res["anchor_iou"]
    # Inverse lookup r_row -> f_row
    anchor_f_idx: dict[int, int] = {r_i: f_i for f_i, r_i in anchor_r_idx.items()}

    f_fr = f_data["frames"]
    f_id = f_data["pids"]
    r_fr = r_data["frames"]
    r_id = r_data["pids"]
    n_f = len(f_fr)
    n_r = len(r_fr)
    r_offset = 1 + int(max([0] + (f_id.tolist() if n_f > 0 else [])))

    # Group rows per parent track sorted strictly by physical frame
    f_by_pid: dict[int, list[int]] = defaultdict(list)
    for i in range(n_f):
        f_by_pid[int(f_id[i])].append(i)
    for pid in f_by_pid:
        f_by_pid[pid].sort(key=lambda idx: int(f_fr[idx]))

    r_by_pid: dict[int, list[int]] = defaultdict(list)
    for j in range(n_r):
        r_by_pid[int(r_id[j])].append(j)
    for pid in r_by_pid:
        r_by_pid[pid].sort(key=lambda idx: int(r_fr[idx]))

    # Assign every anchor to its (fid, rid) cell key
    cell_keys_set: set[tuple[int, int]] = set()
    for f_i, r_i in anchor_r_idx.items():
        cell_keys_set.add((int(f_id[f_i]), int(r_id[r_i])))
    sorted_cell_keys = sorted(cell_keys_set)
    cell_key_to_idx: dict[tuple[int, int], int] = {ck: i for i, ck in enumerate(sorted_cell_keys)}

    # Partition F parent tracks across cells
    f_blocks_by_parent: dict[int, list[dict]] = {}
    extra_f_tracks: list[tuple[int, list[int]]] = []
    for fid in sorted(f_by_pid):
        rows = f_by_pid[fid]
        anchs = [ri for ri in rows if ri in anchor_r_idx]
        if not anchs:
            extra_f_tracks.append((fid, rows))
            continue
        by_cell: dict[int, list[int]] = defaultdict(list)
        anchs_in_cell: dict[int, list[int]] = defaultdict(list)
        ious_in_cell: dict[int, list[float]] = defaultdict(list)
        for a in anchs:
            c_idx = cell_key_to_idx[(fid, int(r_id[anchor_r_idx[a]]))]
            anchs_in_cell[c_idx].append(a)
            ious_in_cell[c_idx].append(anchor_iou[a])
        for ri in rows:
            fr_r = int(f_fr[ri])
            best_a = min(anchs, key=lambda a: (abs(fr_r - int(f_fr[a])), int(f_fr[a])))
            c_idx = cell_key_to_idx[(fid, int(r_id[anchor_r_idx[best_a]]))]
            by_cell[c_idx].append(ri)
        f_blocks_by_parent[fid] = [
            {
                "side": "F",
                "parent_id": fid,
                "cell_idx": c_idx,
                "row_indices": sorted(by_cell[c_idx], key=lambda idx: int(f_fr[idx])),
                "anchor_rows": anchs_in_cell[c_idx],
                "anchor_ious": ious_in_cell[c_idx],
            }
            for c_idx in sorted(by_cell)
        ]

    # Partition R parent tracks across cells
    r_blocks_by_parent: dict[int, list[dict]] = {}
    extra_r_tracks: list[tuple[int, list[int]]] = []
    for rid in sorted(r_by_pid):
        rows = r_by_pid[rid]
        anchs = [rj for rj in rows if rj in anchor_f_idx]
        if not anchs:
            extra_r_tracks.append((rid, rows))
            continue
        by_cell = defaultdict(list)
        anchs_in_cell = defaultdict(list)
        ious_in_cell = defaultdict(list)
        for a in anchs:
            f_i = anchor_f_idx[a]
            c_idx = cell_key_to_idx[(int(f_id[f_i]), rid)]
            anchs_in_cell[c_idx].append(a)
            ious_in_cell[c_idx].append(anchor_iou[f_i])
        for rj in rows:
            fr_r = int(r_fr[rj])
            best_a = min(anchs, key=lambda a: (abs(fr_r - int(r_fr[a])), int(r_fr[a])))
            c_idx = cell_key_to_idx[(int(f_id[anchor_f_idx[best_a]]), rid)]
            by_cell[c_idx].append(rj)
        r_blocks_by_parent[rid] = [
            {
                "side": "R",
                "parent_id": rid,
                "cell_idx": c_idx,
                "row_indices": sorted(by_cell[c_idx], key=lambda idx: int(r_fr[idx])),
                "anchor_rows": anchs_in_cell[c_idx],
                "anchor_ious": ious_in_cell[c_idx],
            }
            for c_idx in sorted(by_cell)
        ]

    # Append ONE extra cell last iff any fully unpaired track exists on either F or R
    cells: list[dict] = [
        {"cell_idx": i, "is_extra": False, "fid": ck[0], "rid": ck[1], "f_blocks": [], "r_blocks": []}
        for i, ck in enumerate(sorted_cell_keys)
    ]
    has_extra = bool(extra_f_tracks or extra_r_tracks)
    if has_extra:
        ex_idx = len(cells)
        cells.append({"cell_idx": ex_idx, "is_extra": True, "fid": None, "rid": None, "f_blocks": [], "r_blocks": []})
        for fid, rows in extra_f_tracks:
            f_blocks_by_parent[fid] = [
                {
                    "side": "F",
                    "parent_id": fid,
                    "cell_idx": ex_idx,
                    "row_indices": rows,
                    "anchor_rows": [],
                    "anchor_ious": [],
                }
            ]
        for rid, rows in extra_r_tracks:
            r_blocks_by_parent[rid] = [
                {
                    "side": "R",
                    "parent_id": rid,
                    "cell_idx": ex_idx,
                    "row_indices": rows,
                    "anchor_rows": [],
                    "anchor_ious": [],
                }
            ]

    for pid in sorted(f_blocks_by_parent):
        for blk in f_blocks_by_parent[pid]:
            cells[blk["cell_idx"]]["f_blocks"].append(blk)
    for pid in sorted(r_blocks_by_parent):
        for blk in r_blocks_by_parent[pid]:
            cells[blk["cell_idx"]]["r_blocks"].append(blk)

    # Exact row-partition checks (every F row once, every R row once, non-zero block lengths)
    seen_f = []
    seen_r = []
    for c in cells:
        for b in c["f_blocks"]:
            assert len(b["row_indices"]) > 0
            seen_f.extend(b["row_indices"])
        for b in c["r_blocks"]:
            assert len(b["row_indices"]) > 0
            seen_r.extend(b["row_indices"])
    assert len(seen_f) == n_f and set(seen_f) == set(range(n_f)), f"{seq}: F partition mismatch"
    assert len(seen_r) == n_r and set(seen_r) == set(range(n_r)), f"{seq}: R partition mismatch"

    # Build transitive connected groups of cells sharing ANY parent track (F or R) for GROUP decoder
    n_cells = len(cells)
    adj_c: dict[int, set[int]] = {i: set() for i in range(n_cells)}
    for p_map in (f_blocks_by_parent, r_blocks_by_parent):
        for pid, blks in p_map.items():
            cidxs = [b["cell_idx"] for b in blks]
            for c1 in cidxs[1:]:
                adj_c[cidxs[0]].add(c1)
                adj_c[c1].add(cidxs[0])
    vis = [False] * n_cells
    cell_groups: list[list[int]] = []
    for c0 in range(n_cells):
        if vis[c0]:
            continue
        grp = []
        st = [c0]
        vis[c0] = True
        while st:
            cur = st.pop()
            grp.append(cur)
            for nb in adj_c[cur]:
                if not vis[nb]:
                    vis[nb] = True
                    st.append(nb)
        cell_groups.append(sorted(grp))

    # Anchor rows in original F file order for anchor_only diagnostic
    anchor_f_rows_ordered = sorted(anchor_r_idx.keys())
    anchor_row_cell_idx = [cell_key_to_idx[(int(f_id[fi]), int(r_id[anchor_r_idx[fi]]))] for fi in anchor_f_rows_ordered]
    anchor_pairs = [
        (int(fi), int(anchor_r_idx[fi]), int(f_fr[fi]), int(f_id[fi]), int(r_id[anchor_r_idx[fi]]))
        for fi in anchor_f_rows_ordered
    ]

    return {
        "seq": seq,
        "seq_len": int(seq_len),
        "n_f_rows": n_f,
        "n_r_rows": n_r,
        "n_anchors": len(anchor_f_rows_ordered),
        "r_offset": r_offset,
        "has_extra_cell": has_extra,
        "n_anchored_cells": len(sorted_cell_keys),
        "n_cells": n_cells,
        "extra_f_tracks": len(extra_f_tracks),
        "extra_r_tracks": len(extra_r_tracks),
        "cells": cells,
        "f_blocks_by_parent": f_blocks_by_parent,
        "r_blocks_by_parent": r_blocks_by_parent,
        "cell_groups": cell_groups,
        "anchor_f_rows_ordered": anchor_f_rows_ordered,
        "anchor_row_cell_idx": anchor_row_cell_idx,
        "anchor_pairs": anchor_pairs,
        "unmatched_f_rows": [i for i in range(n_f) if i not in anchor_r_idx],
        "unmatched_r_rows": [j for j in range(n_r) if j not in anchor_f_idx],
    }


def render_partition_output(part: dict, f_data: dict, r_data: dict, cell_bits: list[int] | np.ndarray) -> dict:
    """Render native selected rows (exact uniform bytes when all 0 or all 1; mixed sorted (frame, new_ID) with overlap diag)."""
    n_cells = part["n_cells"]
    bits = [int(b) for b in cell_bits]
    assert len(bits) == n_cells

    if n_cells == 0 or all(b == 0 for b in bits):
        # Exact original F bytes
        text = f_data["text"]
        overlap_diag = _count_same_frame_high_overlap_parsed(
            f_data["frames"], f_data["pids"], f_data["boxes_xywh"], set(), set()
        )
        return {
            "text": text,
            "sha256": f_data["sha256"],
            "rows": len(f_data["frames"]),
            "f_rows_kept": len(f_data["frames"]),
            "r_rows_kept": 0,
            "changed_rows_vs_f": 0,
            "is_uniform": True,
            "uniform_side": "F",
            **overlap_diag,
        }

    if all(b == 1 for b in bits):
        # Exact original R bytes
        text = r_data["text"]
        overlap_diag = _count_same_frame_high_overlap_parsed(
            r_data["frames"], r_data["pids"], r_data["boxes_xywh"], set(), set()
        )
        return {
            "text": text,
            "sha256": r_data["sha256"],
            "rows": len(r_data["frames"]),
            "f_rows_kept": 0,
            "r_rows_kept": len(r_data["frames"]),
            "changed_rows_vs_f": len(r_data["frames"]),
            "is_uniform": True,
            "uniform_side": "R",
            **overlap_diag,
        }

    # Mixed selection: retain chosen blocks without interpolation, re-sort by (frame, new_ID)
    r_offset = int(part["r_offset"])
    f_raw = f_data["raw_lines"]
    r_raw = r_data["raw_lines"]
    f_fr = f_data["frames"]
    f_id = f_data["pids"]
    f_bx = f_data["boxes_xywh"]
    r_fr = r_data["frames"]
    r_id = r_data["pids"]
    r_bx = r_data["boxes_xywh"]

    entries: list[tuple[int, int, str, np.ndarray, int]] = []  # (frame, new_id, raw_line, xywh, side_flag)
    f_kept = 0
    r_kept = 0
    f_id_set: set[int] = set()
    r_new_id_set: set[int] = set()

    for c, bit in zip(part["cells"], bits):
        if bit == 0:
            for blk in c["f_blocks"]:
                for ri in blk["row_indices"]:
                    fr_i = int(f_fr[ri])
                    nid = int(f_id[ri])
                    f_id_set.add(nid)
                    entries.append((fr_i, nid, f_raw[ri], f_bx[ri], 0))
                    f_kept += 1
        else:
            for blk in c["r_blocks"]:
                for rj in blk["row_indices"]:
                    fr_j = int(r_fr[rj])
                    nid = int(r_id[rj]) + r_offset
                    r_new_id_set.add(nid)
                    parts = r_raw[rj].rstrip("\r\n").split(",")
                    parts[1] = str(nid)
                    ln = ",".join(parts) + "\n"
                    entries.append((fr_j, nid, ln, r_bx[rj], 1))
                    r_kept += 1

    entries.sort(key=lambda e: (e[0], e[1]))
    seen_keys: set[tuple[int, int]] = set()
    out_lines = []
    out_frames = np.empty(len(entries), dtype=np.int32)
    out_ids = np.empty(len(entries), dtype=np.int32)
    out_boxes = np.empty((len(entries), 4), dtype=np.float64)
    for k, (fr_i, nid, ln, bx, _sf) in enumerate(entries):
        key = (fr_i, nid)
        assert key not in seen_keys, f"{part['seq']}: duplicate (frame={fr_i}, new_id={nid}) after render"
        seen_keys.add(key)
        out_lines.append(ln)
        out_frames[k] = fr_i
        out_ids[k] = nid
        out_boxes[k] = bx

    text = "".join(out_lines)
    overlap_diag = _count_same_frame_high_overlap_parsed(out_frames, out_ids, out_boxes, f_id_set, r_new_id_set)
    # Count changed rows relative to F: F rows dropped + R rows added (symmetric row diff or max)
    return {
        "text": text,
        "sha256": sha256_text(text),
        "rows": len(entries),
        "f_rows_kept": f_kept,
        "r_rows_kept": r_kept,
        "changed_rows_vs_f": (part["n_f_rows"] - f_kept) + r_kept,
        "is_uniform": False,
        "uniform_side": "MIXED",
        **overlap_diag,
    }


def _count_same_frame_high_overlap_parsed(
    frames: np.ndarray,
    pids: np.ndarray,
    boxes_xywh: np.ndarray,
    f_id_set: set[int],
    r_id_set: set[int],
    iou_thresh: float = 0.80,
) -> dict:
    """Count unordered distinct-ID pairs per frame with box IoU >= 0.80, plus cross-direction (F vs R) pairs."""
    by_fr: dict[int, list[int]] = defaultdict(list)
    for i, fr in enumerate(frames):
        by_fr[int(fr)].append(i)
    total_pairs = 0
    cross_pairs = 0
    for fr, idxs in by_fr.items():
        if len(idxs) < 2:
            continue
        sub = boxes_xywh[idxs]
        mat = box_iou_matrix_xywh_f64(sub, sub)
        m = len(idxs)
        for a in range(m):
            for b in range(a + 1, m):
                if mat[a, b] >= iou_thresh:
                    total_pairs += 1
                    ia, ib = int(pids[idxs[a]]), int(pids[idxs[b]])
                    if (ia in f_id_set and ib in r_id_set) or (ia in r_id_set and ib in f_id_set):
                        cross_pairs += 1
    return {
        "same_frame_iou_ge080_pairs": total_pairs,
        "same_frame_cross_dir_iou_ge080_pairs": cross_pairs,
    }


def render_anchor_only_output(part: dict, f_data: dict, r_data: dict, cell_bits: list[int] | np.ndarray) -> dict:
    """Diagnostic anchor_only: F text geometry/score in F order, IDs from chosen native side with R offset even when uniform."""
    f_raw = f_data["raw_lines"]
    f_id = f_data["pids"]
    f_fr = f_data["frames"]
    r_id = r_data["pids"]
    r_offset = int(part["r_offset"])
    bits = [int(b) for b in cell_bits]
    assert len(bits) == part["n_cells"]

    out_lines = []
    seen_keys: set[tuple[int, int]] = set()
    for (fi, ri, fr_i, fid, rid), c_idx in zip(part["anchor_pairs"], part["anchor_row_cell_idx"]):
        nid = fid if bits[c_idx] == 0 else (rid + r_offset)
        assert (fr_i, nid) not in seen_keys, f"{part['seq']}: duplicate anchor key ({fr_i}, {nid})"
        seen_keys.add((fr_i, nid))
        parts = f_raw[fi].rstrip("\r\n").split(",")
        parts[1] = str(nid)
        out_lines.append(",".join(parts) + "\n")

    text = "".join(out_lines)
    return {"text": text, "sha256": sha256_text(text), "rows": len(out_lines)}
