#!/usr/bin/env python3
"""S46 Stage A blind event extraction, 57-col control G computation, and deterministic unit fixtures."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from s46_common import (
    G_COLS,
    box_iou_matrix_f64,
    box_iou_pair_f64,
)


def retain_detections(raw_arr: np.ndarray) -> list[dict[str, Any]]:
    """Apply score >= 0.50 and area >= 400.0 after assigning stable 0-based det_id before filters."""
    kept: list[dict[str, Any]] = []
    if raw_arr is None or len(raw_arr) == 0:
        return kept
    arr = np.asarray(raw_arr, dtype=np.float64)
    for det_id in range(len(arr)):
        x1, y1, x2, y2, conf = map(float, arr[det_id])
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if conf >= 0.50 and area >= 400.0:
            kept.append(
                {
                    "det_id": int(det_id),
                    "box": np.array([x1, y1, x2, y2], dtype=np.float64),
                    "conf": float(conf),
                    "cx": 0.5 * (x1 + x2),
                    "cy": 0.5 * (y1 + y2),
                    "w": x2 - x1,
                    "h": y2 - y1,
                }
            )
    return kept


def link_retained_to_s36(
    retained: list[dict[str, Any]],
    cached_tids: np.ndarray,
    cached_boxes: np.ndarray,
    cached_ptrs: np.ndarray | None = None,
) -> dict[int, dict[str, Any]]:
    """Framewise 1-to-1 Hungarian link (-IoU) sorting rows by det_id and cols by tid; keep IoU >= 0.50 only."""
    if not retained or len(cached_tids) == 0:
        return {}
    tids = np.asarray(cached_tids, dtype=np.int64)
    boxes = np.asarray(cached_boxes, dtype=np.float64).reshape(-1, 4)
    col_ord = np.argsort(tids, kind="mergesort")
    tids_s = tids[col_ord]
    boxes_s = boxes[col_ord]
    ptrs_s = np.asarray(cached_ptrs, dtype=np.float64)[col_ord] if cached_ptrs is not None else None

    ret_sorted = sorted(retained, key=lambda d: d["det_id"])
    det_boxes = np.stack([d["box"] for d in ret_sorted], axis=0)
    iou = box_iou_matrix_f64(det_boxes, boxes_s)
    ri, ci = linear_sum_assignment(-iou)
    linked: dict[int, dict[str, Any]] = {}
    for r, c in zip(ri, ci):
        sc = float(iou[r, c])
        if sc >= 0.50:
            det_id = int(ret_sorted[r]["det_id"])
            ptr = ptrs_s[c] if ptrs_s is not None else np.zeros(256, dtype=np.float64)
            linked[det_id] = {"tid": int(tids_s[c]), "iou": sc, "ptr": ptr}
    return linked


def _cos_sim_f64(u: np.ndarray, v: np.ndarray) -> float:
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu == 0.0 or nv == 0.0:
        return 0.0
    val = float(np.dot(u, v) / (nu * nv))
    if not math.isfinite(val):
        return 0.0
    return float(max(-1.0, min(1.0, val)))


def nearest_two(candidates: list[dict[str, Any]], query_det: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sort retained candidates by squared center distance to query_det then stable det_id."""
    qcx, qcy = query_det["cx"], query_det["cy"]
    ordered = sorted(
        candidates,
        key=lambda c: ((c["cx"] - qcx) ** 2 + (c["cy"] - qcy) ** 2, c["det_id"]),
    )
    return ordered[0], ordered[1]


def max_iou_pair(ret_t: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any], float] | None:
    """Return pair of distinct detections at t with largest continuous IoU (lexicographically smallest sorted id pair on tie)."""
    if len(ret_t) < 2:
        return None
    ordered = sorted(ret_t, key=lambda d: d["det_id"])
    best_iou = -1.0
    best_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
    for i in range(len(ordered)):
        di = ordered[i]
        for j in range(i + 1, len(ordered)):
            dj = ordered[j]
            val = box_iou_pair_f64(di["box"], dj["box"])
            if val > best_iou:
                best_iou = val
                best_pair = (di, dj)
    assert best_pair is not None
    return best_pair[0], best_pair[1], float(best_iou)


def compute_g_features(
    query_d: dict[str, Any],
    a1: dict[str, Any],
    a2: dict[str, Any],
    b1: dict[str, Any],
    b2: dict[str, Any],
    link_d: dict[str, Any] | None,
    link_a1: dict[str, Any] | None,
    link_a2: dict[str, Any] | None,
    link_b1: dict[str, Any] | None,
    link_b2: dict[str, Any] | None,
    img_wh: tuple[int, int],
) -> np.ndarray:
    """Compute exact 57-col control vector G for one query d."""
    W, H = float(img_wh[0]), float(img_wh[1])
    boxes = [query_d, a1, a2, b1, b2]
    vals: list[float] = []
    for bx in boxes:
        vals.extend([float(bx["conf"]), float(bx["w"] / W), float(bx["h"] / H)])
    for i in range(5):
        bi = boxes[i]
        for j in range(i + 1, 5):
            bj = boxes[j]
            vals.extend(
                [
                    box_iou_pair_f64(bi["box"], bj["box"]),
                    float((bi["cx"] - bj["cx"]) / W),
                    float((bi["cy"] - bj["cy"]) / H),
                ]
            )
    for lk_e in (link_a1, link_a2, link_b1, link_b2):
        both = (link_d is not None) and (lk_e is not None)
        if not both:
            vals.extend([0.0, 0.0, 0.0])
        else:
            same_tid = 1.0 if int(link_d["tid"]) == int(lk_e["tid"]) else 0.0
            cos = _cos_sim_f64(link_d["ptr"], lk_e["ptr"])
            vals.extend([1.0, same_tid, cos])
    arr = np.asarray(vals, dtype=np.float64)
    assert arr.shape == (len(G_COLS),) and np.all(np.isfinite(arr))
    return arr


def extract_sequence_blind_events(
    seq: str,
    seq_idx: int,
    seq_len: int,
    img_wh: tuple[int, int],
    det_reader: Any,
    s36_cache: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Enumerate blind events t=31,36,41,...<=seq_len and build query feature records without touching GT."""
    fold = int(seq_idx % 4)
    c_frames = s36_cache["frames"]
    c_tids = s36_cache["tids"]
    c_modals = s36_cache["modal_boxes"]
    c_ptrs = s36_cache["obj_ptrs"]

    # Cache retained detections and S36 links only for frames touched by events (s=t-30, r=t-1, t)
    needed_frames: set[int] = set()
    for t in range(31, seq_len + 1, 5):
        needed_frames.add(t - 30)
        needed_frames.add(t - 1)
        needed_frames.add(t)

    ret_by_f: dict[int, list[dict[str, Any]]] = {}
    link_by_f: dict[int, dict[int, dict[str, Any]]] = {}
    for f in sorted(needed_frames):
        raw = det_reader.get(f, img_wh)
        ret = retain_detections(raw)
        ret_by_f[f] = ret
        m = c_frames == f
        if np.any(m):
            link_by_f[f] = link_retained_to_s36(ret, c_tids[m], c_modals[m], c_ptrs[m])
        else:
            link_by_f[f] = {}

    events: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    stats = {
        "candidate_t_count": 0,
        "filtered_lt2_at_s": 0,
        "filtered_lt2_at_r": 0,
        "filtered_lt2_at_t": 0,
        "filtered_iou_lt_010": 0,
        "accepted_events": 0,
        "accepted_queries": 0,
    }

    for t in range(31, seq_len + 1, 5):
        stats["candidate_t_count"] += 1
        s = t - 30
        r = t - 1
        ret_s = ret_by_f[s]
        ret_r = ret_by_f[r]
        ret_t = ret_by_f[t]
        if len(ret_s) < 2:
            stats["filtered_lt2_at_s"] += 1
            continue
        if len(ret_r) < 2:
            stats["filtered_lt2_at_r"] += 1
            continue
        if len(ret_t) < 2:
            stats["filtered_lt2_at_t"] += 1
            continue
        pair = max_iou_pair(ret_t)
        assert pair is not None
        d_left, d_right, pair_iou = pair
        if pair_iou < 0.10:
            stats["filtered_iou_lt_010"] += 1
            continue

        stats["accepted_events"] += 1
        ls, lr, lt = link_by_f[s], link_by_f[r], link_by_f[t]
        ev_queries: list[dict[str, Any]] = []
        for q_slot, q_d in enumerate((d_left, d_right)):
            a1, a2 = nearest_two(ret_s, q_d)
            b1, b2 = nearest_two(ret_r, q_d)
            g_vec = compute_g_features(
                q_d,
                a1,
                a2,
                b1,
                b2,
                lt.get(q_d["det_id"]),
                ls.get(a1["det_id"]),
                ls.get(a2["det_id"]),
                lr.get(b1["det_id"]),
                lr.get(b2["det_id"]),
                img_wh,
            )
            stats["accepted_queries"] += 1
            q_rec = {
                "seq": seq,
                "seq_idx": int(seq_idx),
                "fold": fold,
                "t": int(t),
                "s": int(s),
                "r": int(r),
                "img_wh": [int(img_wh[0]), int(img_wh[1])],
                "q_slot": int(q_slot),
                "d_index": int(q_d["det_id"]),
                "d_box": q_d["box"].tolist(),
                "d_conf": float(q_d["conf"]),
                "other_d_index": int(d_right["det_id"] if q_slot == 0 else d_left["det_id"]),
                "pair_iou": float(pair_iou),
                "a1_index": int(a1["det_id"]),
                "a1_box": a1["box"].tolist(),
                "a2_index": int(a2["det_id"]),
                "a2_box": a2["box"].tolist(),
                "b1_index": int(b1["det_id"]),
                "b1_box": b1["box"].tolist(),
                "b2_index": int(b2["det_id"]),
                "b2_box": b2["box"].tolist(),
                "s36_d_tid": int(lt[q_d["det_id"]]["tid"]) if q_d["det_id"] in lt else -1,
                "s36_a1_tid": int(ls[a1["det_id"]]["tid"]) if a1["det_id"] in ls else -1,
                "s36_a2_tid": int(ls[a2["det_id"]]["tid"]) if a2["det_id"] in ls else -1,
                "s36_b1_tid": int(lr[b1["det_id"]]["tid"]) if b1["det_id"] in lr else -1,
                "s36_b2_tid": int(lr[b2["det_id"]]["tid"]) if b2["det_id"] in lr else -1,
                "g_features": g_vec.tolist(),
                "ret_t_indices": [int(x["det_id"]) for x in ret_t],
                "ret_t_boxes": [x["box"].tolist() for x in ret_t],
                "ret_s_indices": [int(x["det_id"]) for x in ret_s],
                "ret_s_boxes": [x["box"].tolist() for x in ret_s],
            }
            ev_queries.append(q_rec)
            queries.append(q_rec)

        events.append(
            {
                "seq": seq,
                "seq_idx": int(seq_idx),
                "fold": fold,
                "t": int(t),
                "s": int(s),
                "r": int(r),
                "pair_iou": float(pair_iou),
                "d0_index": int(d_left["det_id"]),
                "d1_index": int(d_right["det_id"]),
                "diff_candidates": (
                    (ev_queries[0]["a1_index"], ev_queries[0]["a2_index"], ev_queries[0]["b1_index"], ev_queries[0]["b2_index"])
                    != (ev_queries[1]["a1_index"], ev_queries[1]["a2_index"], ev_queries[1]["b1_index"], ev_queries[1]["b2_index"])
                ),
            }
        )
    return events, queries, stats


def run_stage_a_fixtures() -> dict[str, Any]:
    """Run all required Stage A unit tests for geometry, filtering, tie-breaking, Hungarian threshold, and G."""
    # 1. Continuous IoU without +1
    b1 = np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float64)
    b2 = np.array([5.0, 0.0, 15.0, 10.0], dtype=np.float64)
    iou_expected = 50.0 / 150.0
    assert abs(box_iou_pair_f64(b1, b2) - iou_expected) <= 1e-15

    # 2. Empty frame & small/low-conf filtering preserving stable 0-based det_id BEFORE filtering
    assert retain_detections(np.zeros((0, 5), dtype=np.float64)) == []
    raw_mix = np.array(
        [
            [0.0, 0.0, 5.0, 5.0, 0.99],     # idx 0: area=25 < 400 -> dropped
            [10.0, 10.0, 30.0, 30.0, 0.49], # idx 1: conf=0.49 < 0.50 -> dropped
            [0.0, 0.0, 20.0, 20.0, 0.50],   # idx 2: kept (area=400, conf=0.50)
            [20.0, 0.0, 40.0, 20.0, 0.80],  # idx 3: kept
            [10.0, 0.0, 30.0, 20.0, 0.85],  # idx 4: kept
        ],
        dtype=np.float64,
    )
    ret = retain_detections(raw_mix)
    assert [x["det_id"] for x in ret] == [2, 3, 4]

    # 3. Tie-breaking on max_iou_pair: pairs (0,1), (0,2), (1,2) have identical IoU -> picks lexicographically smallest (0, 1)
    # Wait: verify lexicographic tie on identical overlapping rectangles: det 0, det 1, det 2
    tie_raw = np.array(
        [
            [0.0, 0.0, 20.0, 20.0, 0.90],
            [5.0, 0.0, 25.0, 20.0, 0.90],
            [5.0, 0.0, 25.0, 20.0, 0.80],
            [100.0, 0.0, 120.0, 20.0, 0.90],
        ],
        dtype=np.float64,
    )
    ret_tie = retain_detections(tie_raw)
    # Pair (1, 2) has IoU 1.0 (unique max); add det 5 identical to (0,0,20,20) to force IoU 1.0 tie between (0,3? no index)
    tie2 = retain_detections(
        np.array(
            [
                [0.0, 0.0, 20.0, 20.0, 0.95],  # 0
                [0.0, 0.0, 20.0, 20.0, 0.90],  # 1 -> IoU(0,1)=1.0
                [0.0, 0.0, 20.0, 20.0, 0.85],  # 2 -> IoU(0,2)=1.0, IoU(1,2)=1.0
            ],
            dtype=np.float64,
        )
    )
    p0, p1, piou = max_iou_pair(tie2)
    assert (p0["det_id"], p1["det_id"]) == (0, 1) and abs(piou - 1.0) <= 1e-15

    # 4. Equidistant tie-breaking on nearest_two -> picks smaller det_id
    eq_cands = retain_detections(
        np.array(
            [
                [90.0, 0.0, 110.0, 20.0, 0.9],   # id 0: cx=100, cy=10 -> dist2 to (50,10) = 2500
                [20.0, 0.0, 40.0, 20.0, 0.9],    # id 1: cx=30 -> dist2=400
                [60.0, 0.0, 80.0, 20.0, 0.9],    # id 2: cx=70 -> dist2=400 (tie with id 1)
                [20.0, 0.0, 40.0, 20.0, 0.8],    # id 3: cx=30 -> dist2=400 (tie, larger idx)
            ],
            dtype=np.float64,
        )
    )
    q_center = {"cx": 50.0, "cy": 10.0}
    n1, n2 = nearest_two(eq_cands, q_center)
    assert (n1["det_id"], n2["det_id"]) == (1, 2)

    # 5. Hungarian FIRST, then filter IoU < 0.50, and NEVER rematch!
    # Construct two dets D0, D1 and two S36 tracks T10, T20 such that:
    # IoU(D0, T10) = 0.45 (<0.50), IoU(D0, T20) = 0.00
    # IoU(D1, T10) = 0.60 (>=0.50), IoU(D1, T20) = 0.55 (>=0.50)
    # Wait: total optimal assignment is D0->T10 (0.45) + D1->T20 (0.55) = 1.00 > 0.60 + 0.00!
    # After solve, D0->T10 (0.45) is discarded, leaving ONLY D1->T20 (must NOT rematch D1->T10!).
    hung_ret = retain_detections(
        np.array(
            [
                [0.0, 0.0, 20.0, 20.0, 0.9],
                [10.0, 10.0, 30.0, 30.0, 0.9],
            ],
            dtype=np.float64,
        )
    )
    # Wait calculate exact boxes yielding ~0.45 and 0.60: let's build exact coordinates:
    # Box size 20x20 (area 400): IoU >= 0.45 requires inter/(800-inter)=0.45 -> inter ~ 248 (say dx=7.6, inter=12.4*20=248 -> 248/552=0.44927)
    # Better: use 1D overlap widths on height 20:
    # A0=[0,0,20,20], T10=[7.5,0,27.5,20] -> inter=12.5*20=250 -> IoU=250/550=0.4545... (<0.50)
    # For D1 and T10 to get 0.60, put D1=[10,0,30,20]? inter(D1,T10)=17.5*20=350 -> 350/450=0.777!
    # Let's place D1=[12,0,32,20]: inter(D1,T10)=15.5*20=310 -> 310/490=0.6326! And IoU(D0,T20): put T20=[20,0,40,20] -> IoU(D0,T20)=0!
    # Wait: IoU(D1,T20) = 12*20/(800-240)=240/560=0.428 < 0.50, let's adjust T20=[16,0,36,20]:
    # IoU(D0,T20) = 4*20/720=0.111. Total: 0.4545 + 0.6667 = 1.1212 vs 0.111 + 0.6326 = 0.743!
    # Yes! With D0=[0,0,20,20], D1=[12,0,32,20], T10=[7.5,0,27.5,20], T20=[16,0,36,20]:
    # IoU(D0,T10)=0.4545, IoU(D1,T20)=0.6667 (sum=1.1212), vs IoU(D0,T20)=0.1111, IoU(D1,T10)=0.6327 (sum=0.7438).
    # Wait: Wait! Put D0=[0,0,20,20], D1=[5.5,0,25.5,20], T10=[7.5,0,27.5,20], T20=[100,0,120,20]? No, need sum(D0->T10 + D1->T20) > sum(D0->T20 + D1->T10)!
    #Wait: D0->T10 = 0.4545, D1->T20 = 0.52 (if D1=[14,0,34,20], T20=[10,0,30,20]: IoU(D1,T20)=16*20/480=0.6667).
    # Then check: IoU(D0,T20)=10*20/600=0.3333, IoU(D1,T10)=13.5*20/530=0.5094 -> alt sum = 0.8428 < 1.1212!
    # And T10 matched D0 (0.4545 < 0.50 -> DROPPED), D1 matched T20 (0.6667 >= 0.50 -> KEPT), D1 must NOT rematch T10!
    hung_ret2 = retain_detections(np.array([[0, 0, 20, 20, 0.9], [14, 0, 34, 20, 0.9]], dtype=np.float64))
    lk_test = link_retained_to_s36(
        hung_ret2,
        np.array([20, 10], dtype=np.int64),  # intentionally reversed col order to test sorting!
        np.array([[10, 0, 30, 20], [7.5, 0, 27.5, 20]], dtype=np.float64),
        np.array([np.ones(256), np.ones(256) * 2.0], dtype=np.float64),
    )
    assert list(lk_test.keys()) == [1] and lk_test[1]["tid"] == 20

    # 6. Empty S36 cache & zero-norm obj_ptr edge case + G dim=57 check
    assert link_retained_to_s36(hung_ret2, np.zeros(0, dtype=np.int64), np.zeros((0, 4), dtype=np.float64)) == {}
    g_zero = compute_g_features(
        hung_ret2[0],
        hung_ret2[0],
        hung_ret2[1],
        hung_ret2[0],
        hung_ret2[1],
        {"tid": 5, "ptr": np.zeros(256, dtype=np.float64)},
        {"tid": 5, "ptr": np.ones(256, dtype=np.float64)},
        None,
        {"tid": 5, "ptr": np.ones(256, dtype=np.float64)},
        None,
        (100, 100),
    )
    assert g_zero.shape == (57,)
    # a1 both_linked=1, same_tid=1, cos=0.0 (since ptr of d is zero norm)
    idx_a1 = 45  # 15 + 30
    assert g_zero[idx_a1 : idx_a1 + 3].tolist() == [1.0, 1.0, 0.0]
    assert g_zero[idx_a1 + 3 : idx_a1 + 6].tolist() == [0.0, 0.0, 0.0]

    return {
        "passed": True,
        "checks": [
            "continuous_xyxy_iou_no_plus1",
            "stable_id_before_filter_and_empty_frame",
            "max_iou_lexicographic_tie_break",
            "equidistant_nearest_two_tie_break",
            "hungarian_before_threshold_no_rematch",
            "empty_s36_cache_zero_ptr_norm_and_g57",
        ],
    }
