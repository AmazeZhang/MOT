#!/usr/bin/env python3
"""S45 10-dim block vectors, 23-dim pair vectors, fixed-match GT labeling, and mass/LB proxy construction."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import numpy as np

from s44_graph import box_iou_matrix_xywh_f64
from s44_utility import compute_path_q, match_f_rows_to_gt


def _side_max_other_iou(frames: np.ndarray, boxes_xywh: np.ndarray) -> np.ndarray:
    """For each row on a single native side, compute max IoU with any other row of that side in the same frame."""
    n = len(frames)
    out = np.zeros(n, dtype=np.float64)
    by_fr: dict[int, list[int]] = defaultdict(list)
    for i, fr in enumerate(frames):
        by_fr[int(fr)].append(i)
    for idxs in by_fr.values():
        if len(idxs) < 2:
            continue
        mat = box_iou_matrix_xywh_f64(boxes_xywh[idxs], boxes_xywh[idxs])
        np.fill_diagonal(mat, 0.0)
        mx = np.max(mat, axis=1)
        for pos, ri in enumerate(idxs):
            out[ri] = float(mx[pos])
    return out


def _min_abs_frame_dist(frs_a: list[int], frs_b: list[int]) -> int:
    ia, ib = 0, 0
    best = abs(frs_a[0] - frs_b[0])
    na, nb = len(frs_a), len(frs_b)
    while ia < na and ib < nb:
        va, vb = frs_a[ia], frs_b[ib]
        d = abs(va - vb)
        if d < best:
            best = d
            if best == 0:
                return 0
        if va < vb:
            ia += 1
        else:
            ib += 1
    return best


def extract_pair_features_and_terms(part: dict, f_data: dict, r_data: dict) -> dict:
    """Extract all unordered block pair terms (i<=j) on F and R with exact 23-dim features & masses (ZERO GT)."""
    seq_len = int(part["seq_len"])
    f_max_other = _side_max_other_iou(f_data["frames"], f_data["boxes_xywh"])
    r_max_other = _side_max_other_iou(r_data["frames"], r_data["boxes_xywh"])

    terms: list[dict] = []
    feats_list: list[np.ndarray] = []

    for side_name, blocks_by_p, side_data, max_other in (
        ("F", part["f_blocks_by_parent"], f_data, f_max_other),
        ("R", part["r_blocks_by_parent"], r_data, r_max_other),
    ):
        s_fr = side_data["frames"]
        s_sc = side_data["scores"]

        for pid in sorted(blocks_by_p):
            blks = blocks_by_p[pid]
            assert len(blks) >= 1
            all_rows = sorted((r for b in blks for r in b["row_indices"]), key=lambda idx: int(s_fr[idx]))
            L = len(all_rows)
            all_frs = [int(s_fr[r]) for r in all_rows]
            first_T, last_T = all_frs[0], all_frs[-1]
            n_blks = len(blks)
            n_gaps_gt1 = sum(1 for a, b in zip(all_frs[:-1], all_frs[1:]) if (b - a) > 1)

            b_vecs: list[np.ndarray] = []
            b_frs: list[list[int]] = []
            b_mean_fr: list[float] = []
            b_lens: list[int] = []
            b_cells: list[int] = []

            for b in blks:
                rlist = b["row_indices"]
                bi = len(rlist)
                assert bi > 0
                frs = [int(s_fr[r]) for r in rlist]
                first_i, last_i = frs[0], frs[-1]
                n_anch = len(b["anchor_rows"])
                m_anch_iou = float(sum(b["anchor_ious"]) / n_anch) if n_anch > 0 else 0.0
                m_score = float(np.mean(s_sc[rlist]))
                m_other = float(np.mean(max_other[rlist]))

                bv = np.array(
                    [
                        math.log1p(L),
                        float(bi) / float(L),
                        float(L) / float(last_T - first_T + 1),
                        float(bi) / float(last_i - first_i + 1),
                        float(n_anch) / float(bi),
                        m_anch_iou,
                        m_score,
                        m_other,
                        math.log1p(n_blks),
                        math.log1p(n_gaps_gt1),
                    ],
                    dtype=np.float64,
                )
                assert bv.shape == (10,) and np.isfinite(bv).all()
                b_vecs.append(bv)
                b_frs.append(frs)
                b_mean_fr.append(float(sum(frs)) / float(bi))
                b_lens.append(bi)
                b_cells.append(int(b["cell_idx"]))

            mass_sum_T = 0.0
            for i in range(n_blks):
                for j in range(i, n_blks):
                    mult = 1.0 if i == j else 2.0
                    mass = mult * float(b_lens[i] * b_lens[j]) / float(L)
                    mass_sum_T += mass
                    min_dist = 0.0 if i == j else (float(_min_abs_frame_dist(b_frs[i], b_frs[j])) / float(seq_len))
                    mean_diff = 0.0 if i == j else (abs(b_mean_fr[i] - b_mean_fr[j]) / float(seq_len))
                    mean_bv = 0.5 * (b_vecs[i] + b_vecs[j])
                    diff_bv = np.abs(b_vecs[i] - b_vecs[j])
                    ind = 1.0 if i == j else 0.0
                    v23 = np.concatenate(
                        [mean_bv, diff_bv, np.array([ind, min_dist, mean_diff], dtype=np.float64)]
                    )
                    assert v23.shape == (23,) and np.isfinite(v23).all()
                    c_tup = (b_cells[i],) if i == j else (min(b_cells[i], b_cells[j]), max(b_cells[i], b_cells[j]))
                    terms.append(
                        {
                            "term_idx": len(terms),
                            "side": side_name,
                            "parent_id": pid,
                            "track_L": L,
                            "block_pos_i": i,
                            "block_pos_j": j,
                            "cells": c_tup,
                            "mult": int(mult),
                            "mass": float(mass),
                        }
                    )
                    feats_list.append(v23)

            assert abs(mass_sum_T - float(L)) <= 1e-9, f"Track mass conservation failed: {mass_sum_T} != {L}"

    feats_23 = np.vstack(feats_list) if feats_list else np.zeros((0, 23), dtype=np.float64)
    return {"terms": terms, "features_23": feats_23}


def label_common_positions_and_terms(
    part: dict,
    terms: list[dict],
    f_data: dict,
    r_data: dict,
    gt_frames: np.ndarray,
    gt_ids: np.ndarray,
    gt_boxes_xyxy: np.ndarray,
) -> dict:
    """Match frozen per-frame tokens (mean-xywh anchors, unmatched F, unmatched R) once against train GT and compute exact r, y, LB, Q."""
    seq_len = int(part["seq_len"])
    f_fr = f_data["frames"]
    f_id = f_data["pids"]
    f_bx = f_data["boxes_xywh"]
    r_fr = r_data["frames"]
    r_id = r_data["pids"]
    r_bx = r_data["boxes_xywh"]

    anch_by_fr: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    for fi, ri, fr_i, fid, rid in part["anchor_pairs"]:
        anch_by_fr[fr_i].append((fid, rid, fi, ri))

    unm_f_by_fr: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for fi in part["unmatched_f_rows"]:
        unm_f_by_fr[int(f_fr[fi])].append((int(f_id[fi]), fi))

    unm_r_by_fr: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for rj in part["unmatched_r_rows"]:
        unm_r_by_fr[int(r_fr[rj])].append((int(r_id[rj]), rj))

    tok_frames: list[int] = []
    tok_pids: list[int] = []
    tok_boxes: list[np.ndarray] = []
    tok_links: list[tuple[int | None, int | None]] = []

    all_frames = sorted(anch_by_fr.keys() | unm_f_by_fr.keys() | unm_r_by_fr.keys())
    for fr in all_frames:
        rank = 1
        for fid, _rid, fi, ri in sorted(anch_by_fr.get(fr, []), key=lambda x: x[0]):
            tok_frames.append(fr)
            tok_pids.append(rank)
            tok_boxes.append(0.5 * (f_bx[fi] + r_bx[ri]))
            tok_links.append((fi, ri))
            rank += 1
        for _fid, fi in sorted(unm_f_by_fr.get(fr, []), key=lambda x: x[0]):
            tok_frames.append(fr)
            tok_pids.append(rank)
            tok_boxes.append(f_bx[fi])
            tok_links.append((fi, None))
            rank += 1
        for _rid, rj in sorted(unm_r_by_fr.get(fr, []), key=lambda x: x[0]):
            tok_frames.append(fr)
            tok_pids.append(rank)
            tok_boxes.append(r_bx[rj])
            tok_links.append((None, rj))
            rank += 1

    tok_dict = {
        "frames": np.asarray(tok_frames, dtype=np.int32),
        "pids": np.asarray(tok_pids, dtype=np.int32),
        "boxes_xywh": np.vstack(tok_boxes).astype(np.float64) if tok_boxes else np.zeros((0, 4), dtype=np.float64),
    }
    tok_mgt, g_counts = match_f_rows_to_gt(tok_dict, gt_frames, gt_ids, gt_boxes_xyxy, seq_len)

    f_matched_gt = np.full(len(f_fr), -1, dtype=np.int32)
    r_matched_gt = np.full(len(r_fr), -1, dtype=np.int32)
    for (fi, rj), gi in zip(tok_links, tok_mgt):
        g = int(gi)
        if fi is not None:
            f_matched_gt[fi] = g
        if rj is not None:
            r_matched_gt[rj] = g

    # Compute n_{i,g} per block and exact term reward r and target y = r / M in [0, 1]
    blk_gt_cnts: dict[tuple[str, int, int], Counter[int]] = {}
    blk_lengths: dict[tuple[str, int, int], int] = {}
    track_tot_cnts: dict[tuple[str, int], Counter[int]] = {}
    track_lengths: dict[tuple[str, int], int] = {}

    for side_name, blocks_by_p, mgt in (
        ("F", part["f_blocks_by_parent"], f_matched_gt),
        ("R", part["r_blocks_by_parent"], r_matched_gt),
    ):
        for pid, blks in blocks_by_p.items():
            t_cnt: Counter[int] = Counter()
            t_len = 0
            for bpos, blk in enumerate(blks):
                bc: Counter[int] = Counter()
                for idx in blk["row_indices"]:
                    g = int(mgt[idx])
                    if g >= 0:
                        bc[g] += 1
                        t_cnt[g] += 1
                blk_gt_cnts[(side_name, pid, bpos)] = bc
                blk_lengths[(side_name, pid, bpos)] = len(blk["row_indices"])
                t_len += len(blk["row_indices"])
            track_tot_cnts[(side_name, pid)] = t_cnt
            track_lengths[(side_name, pid)] = t_len

    n_terms = len(terms)
    rewards = np.zeros(n_terms, dtype=np.float64)
    targets_y = np.zeros(n_terms, dtype=np.float64)
    masses = np.zeros(n_terms, dtype=np.float64)

    for k, term in enumerate(terms):
        side = term["side"]
        pid = term["parent_id"]
        L = track_lengths[(side, pid)]
        ci = blk_gt_cnts[(side, pid, term["block_pos_i"])]
        cj = blk_gt_cnts[(side, pid, term["block_pos_j"])]
        tc = track_tot_cnts[(side, pid)]
        mult = float(term["mult"])
        mass = float(term["mass"])
        r_val = 0.0
        for g in ci.keys() & cj.keys():
            ng = tc[g]
            Gg = g_counts[g]
            r_val += float(ci[g] * cj[g]) / float(L + Gg - ng)
        r_val *= mult
        y_val = r_val / mass if mass > 0.0 else 0.0
        assert -1e-12 <= y_val <= 1.0 + 1e-12, f"{part['seq']} term {k} y={y_val} outside [0,1]"
        y_val = float(min(1.0, max(0.0, y_val)))
        rewards[k] = float(r_val)
        targets_y[k] = y_val
        masses[k] = mass

    return {
        "g_counts": g_counts,
        "f_matched_gt": f_matched_gt,
        "r_matched_gt": r_matched_gt,
        "blk_gt_cnts": blk_gt_cnts,
        "blk_lengths": blk_lengths,
        "track_tot_cnts": track_tot_cnts,
        "track_lengths": track_lengths,
        "rewards_r": rewards,
        "targets_y": targets_y,
        "masses_M": masses,
    }


def eval_partition_lb_and_q(part: dict, label_info: dict, cell_bits: list[int] | np.ndarray) -> tuple[float, float]:
    """Evaluate exact fixed-match lower bound LB and exact fixed-match Q for any cell bit vector."""
    bits = [int(b) for b in cell_bits]
    g_counts = label_info["g_counts"]
    blk_cnts = label_info["blk_gt_cnts"]
    blk_lens = label_info["blk_lengths"]
    t_cnts = label_info["track_tot_cnts"]
    t_lens = label_info["track_lengths"]

    lb_tot = 0.0
    q_tot = 0.0
    for side_name, blocks_by_p, side_bit in (
        ("F", part["f_blocks_by_parent"], 0),
        ("R", part["r_blocks_by_parent"], 1),
    ):
        for pid, blks in blocks_by_p.items():
            L = t_lens[(side_name, pid)]
            tc = t_cnts[(side_name, pid)]
            a_cnt: Counter[int] = Counter()
            l_sub = 0
            for bpos, blk in enumerate(blks):
                if bits[blk["cell_idx"]] == side_bit:
                    l_sub += blk_lens[(side_name, pid, bpos)]
                    for g, c in blk_cnts[(side_name, pid, bpos)].items():
                        a_cnt[g] += c
            if not a_cnt:
                continue
            q_tot += compute_path_q(l_sub, a_cnt, g_counts)
            for g, a_g in a_cnt.items():
                if a_g > 0:
                    lb_tot += float(a_g * a_g) / float(L + g_counts[g] - tc[g])
    return float(lb_tot), float(q_tot)
