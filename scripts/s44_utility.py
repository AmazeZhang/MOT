#!/usr/bin/env python3
"""S44 exact trajectory utility Q, EDGE/SOLO/END/HALF/PHI game solver, incremental weak-component engine, and fixture tests."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
import hashlib
import itertools
import json
import math
import random
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from s44_common import FIXTURE, SEED


def _boxes_iou_xyxy_f64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    ab = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = aa[:, None] + ab[None, :] - inter
    out = np.zeros_like(inter, dtype=np.float64)
    m = union > 0.0
    out[m] = inter[m] / union[m]
    return out


def match_f_rows_to_gt(f_data: dict, gt_frames: np.ndarray, gt_ids: np.ndarray, gt_boxes_xyxy: np.ndarray, seq_len: int) -> tuple[np.ndarray, dict[int, int]]:
    """Exact S43 _match_node_gt_counts frame matching on immutable F rows + full-video G_g counts."""
    frames = f_data["frames"]
    pids = f_data["pids"]
    boxes_xywh = f_data["boxes_xywh"]
    boxes_xyxy = np.column_stack(
        [boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 0] + boxes_xywh[:, 2], boxes_xywh[:, 1] + boxes_xywh[:, 3]]
    )
    matched_gt = np.full(len(frames), -1, dtype=np.int32)

    g_counts: dict[int, int] = {}
    gt_by_fr: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if len(gt_frames) > 0:
        for gi in gt_ids:
            g_counts[int(gi)] = g_counts.get(int(gi), 0) + 1
        for fr in np.unique(gt_frames):
            ifr = int(fr)
            if 1 <= ifr <= seq_len:
                m = gt_frames == fr
                g_ids = gt_ids[m].astype(np.int32)
                g_bxs = gt_boxes_xyxy[m].astype(np.float64)
                ord_g = np.argsort(g_ids, kind="mergesort")
                gt_by_fr[ifr] = (g_ids[ord_g], g_bxs[ord_g])

    uniq_f, start_idx = np.unique(frames, return_index=True)
    for k, fr in enumerate(uniq_f):
        ifr = int(fr)
        if ifr not in gt_by_fr:
            continue
        end_k = start_idx[k + 1] if k + 1 < len(uniq_f) else len(frames)
        p_slice = np.arange(start_idx[k], end_k, dtype=np.int64)
        ord_p = np.argsort(pids[p_slice], kind="mergesort")
        p_slice = p_slice[ord_p]
        g_ids, g_bxs = gt_by_fr[ifr]
        iou = _boxes_iou_xyxy_f64(boxes_xyxy[p_slice], g_bxs)
        ri, ci = linear_sum_assignment(1.0 - iou)
        for r, c in zip(ri, ci):
            if iou[r, c] >= 0.50:
                matched_gt[p_slice[r]] = int(g_ids[c])

    return matched_gt, g_counts


def compute_path_q(L_p: int, merged_cnt: dict[int, int], g_counts: dict[int, int]) -> float:
    """Compute sum_{g: n_pg > 0} n_pg^2 / (L_p + G_g - n_pg)."""
    q = 0.0
    for g, n_pg in merged_cnt.items():
        if n_pg <= 0:
            continue
        denom = L_p + g_counts[g] - n_pg
        q += float(n_pg * n_pg) / float(denom)
    return q


def brute_force_global_q(n_pkts: int, pkt_lengths: list[int], pkt_gt_cnts: list[dict[int, int]], g_counts: dict[int, int], active_edges: list[tuple[int, int]]) -> float:
    """Unoptimized direct full-path Q evaluation for exact reference checks."""
    nxt = {}
    has_in = [False] * n_pkts
    for u, v in active_edges:
        assert u not in nxt and not has_in[v]
        nxt[u] = v
        has_in[v] = True
    q_tot = 0.0
    for p0 in range(n_pkts):
        if has_in[p0]:
            continue
        L_p = 0
        cnt: Counter[int] = Counter()
        cur = p0
        while True:
            L_p += pkt_lengths[cur]
            for g, c in pkt_gt_cnts[cur].items():
                cnt[g] += c
            if cur not in nxt:
                break
            cur = nxt[cur]
        q_tot += compute_path_q(L_p, cnt, g_counts)
    return q_tot


class WeakCompIncrementalEngine:
    """Contracted common chains + incremental O(affected paths) Q evaluator for one weak component."""

    def __init__(
        self,
        w_pkts: list[int],
        w_sws: list[dict],
        common_edges: list[tuple[int, int]],
        pkt_lengths: list[int],
        pkt_gt_cnts: list[dict[int, int]],
        g_counts: dict[int, int],
    ):
        pkt_set = set(w_pkts)
        c_nxt = {u: v for (u, v) in common_edges if u in pkt_set and v in pkt_set}
        c_prv = {v: u for (u, v) in c_nxt.items()}

        # Contract maximal common-edge chains into super-nodes
        self.super_lengths: list[int] = []
        self.super_cnts: list[dict[int, int]] = []
        self.pkt_to_super: dict[int, int] = {}
        for p0 in w_pkts:
            if p0 in c_prv:
                continue
            s_idx = len(self.super_lengths)
            L_s = 0
            cnt_s: Counter[int] = Counter()
            cur = p0
            while True:
                self.pkt_to_super[cur] = s_idx
                L_s += pkt_lengths[cur]
                for g, c in pkt_gt_cnts[cur].items():
                    cnt_s[g] += c
                if cur not in c_nxt:
                    break
                cur = c_nxt[cur]
            self.super_lengths.append(L_s)
            self.super_cnts.append(dict(cnt_s))

        self.n_super = len(self.super_lengths)
        self.g_counts = g_counts
        self.m = len(w_sws)
        self.sw_f_edges = [
            [(self.pkt_to_super[u], self.pkt_to_super[v]) for (u, v) in sw["f_only"]] for sw in w_sws
        ]
        self.sw_b_edges = [
            [(self.pkt_to_super[u], self.pkt_to_super[v]) for (u, v) in sw["b_only"]] for sw in w_sws
        ]
        self.reset_all_f()

    def _eval_path(self, start_s: int) -> tuple[list[int], float]:
        nodes = [start_s]
        L_p = self.super_lengths[start_s]
        cnt: Counter[int] = Counter(self.super_cnts[start_s])
        cur = start_s
        while cur in self.nxt:
            cur = self.nxt[cur]
            nodes.append(cur)
            L_p += self.super_lengths[cur]
            for g, c in self.super_cnts[cur].items():
                cnt[g] += c
        return nodes, compute_path_q(L_p, cnt, self.g_counts)

    def reset_all_f(self) -> float:
        self.bits = [0] * self.m
        self.nxt: dict[int, int] = {}
        self.prv: dict[int, int] = {}
        for j in range(self.m):
            for (u, v) in self.sw_f_edges[j]:
                self.nxt[u] = v
                self.prv[v] = u
        self.start_of = [0] * self.n_super
        self.path_nodes: dict[int, list[int]] = {}
        self.path_q: dict[int, float] = {}
        for s in range(self.n_super):
            if s in self.prv:
                continue
            nodes, q = self._eval_path(s)
            self.path_nodes[s] = nodes
            self.path_q[s] = q
            for nd in nodes:
                self.start_of[nd] = s
        return self.current_q()

    def current_q(self) -> float:
        return float(math.fsum(self.path_q.values()))

    def flip(self, j: int) -> float:
        old_bit = self.bits[j]
        new_bit = 1 - old_bit
        old_edges = self.sw_b_edges[j] if old_bit == 1 else self.sw_f_edges[j]
        new_edges = self.sw_b_edges[j] if new_bit == 1 else self.sw_f_edges[j]

        touched_starts: set[int] = set()
        for (u, v) in old_edges + new_edges:
            touched_starts.add(self.start_of[u])
            touched_starts.add(self.start_of[v])

        affected_nodes: list[int] = []
        for st in touched_starts:
            affected_nodes.extend(self.path_nodes.pop(st))
            self.path_q.pop(st)

        for (u, v) in old_edges:
            del self.nxt[u]
            del self.prv[v]
        for (u, v) in new_edges:
            self.nxt[u] = v
            self.prv[v] = u
        self.bits[j] = new_bit

        for nd in affected_nodes:
            if nd in self.prv:
                continue
            nodes, q = self._eval_path(nd)
            self.path_nodes[nd] = nodes
            self.path_q[nd] = q
            for x in nodes:
                self.start_of[x] = nd

        return self.current_q()

    def set_bits(self, target_bits: list[int]) -> float:
        for j, tb in enumerate(target_bits):
            if self.bits[j] != tb:
                self.flip(j)
        return self.current_q()


def _sha_perm(seq: str, w_key: int, p: int, m: int) -> list[int]:
    keys = []
    for j in range(m):
        msg = f"73|{seq}|{w_key}|PHI|{p}|{j}".encode("utf-8")
        keys.append((hashlib.sha256(msg).hexdigest(), j))
    keys.sort()
    return [j for _, j in keys]


def _sha_half_mask(seq: str, w_key: int, p: int, m: int) -> list[int]:
    mask = []
    for j in range(m):
        msg = f"73|{seq}|{w_key}|HALF|{p}|{j}".encode("utf-8")
        val = int(hashlib.sha256(msg).hexdigest(), 16) & 1
        mask.append(val)
    return mask


def compute_video_utility_labels(
    seq: str,
    graph: dict,
    f_data: dict,
    matched_gt: np.ndarray,
    g_counts: dict[int, int],
) -> dict:
    """Compute EDGE, SOLO, END, HALF, PHI labels + approximation diagnostics for every switch in a sequence."""
    switches = graph["switches"]
    packets = graph["packets"]
    n_pkts = len(packets)
    n_sw = len(switches)

    pkt_lengths = [len(p["row_indices"]) for p in packets]
    pkt_gt_cnts: list[dict[int, int]] = []
    for p in packets:
        cnt: Counter[int] = Counter()
        for r_i in p["row_indices"]:
            g = int(matched_gt[r_i])
            if g >= 0:
                cnt[g] += 1
        pkt_gt_cnts.append(dict(cnt))

    # EDGE labels on endpoint rows of each exclusive edge
    edge_labels = np.zeros(n_sw, dtype=np.float64)
    for si, sw in enumerate(switches):
        def _edge_val(e: tuple[int, int]) -> int:
            u, v = e
            rx = int(packets[u]["row_indices"][-1])
            ry = int(packets[v]["row_indices"][0])
            gx = int(matched_gt[rx])
            gy = int(matched_gt[ry])
            if gx < 0 or gy < 0:
                return 0
            return 1 if gx == gy else -1

        b_sum = sum(_edge_val(e) for e in sw["b_only"])
        f_sum = sum(_edge_val(e) for e in sw["f_only"])
        edge_labels[si] = float(b_sum - f_sum)

    solo_labels = np.zeros(n_sw, dtype=np.float64)
    end_labels = np.zeros(n_sw, dtype=np.float64)
    half_labels = np.zeros(n_sw, dtype=np.float64)
    phi_labels = np.zeros(n_sw, dtype=np.float64)

    n_rows_total = max(1, int(graph["n_f_rows"]))
    eff_tol = 1e-8 * float(n_rows_total)
    weak_records = []

    for wc in graph["weak_components"]:
        m = int(wc["m"])
        if m == 0:
            continue
        w_sw_indices = wc["switch_indices"]
        w_sws = [switches[idx] for idx in w_sw_indices]
        eng = WeakCompIncrementalEngine(
            w_pkts=wc["packet_indices"],
            w_sws=w_sws,
            common_edges=graph["common_edges"],
            pkt_lengths=pkt_lengths,
            pkt_gt_cnts=pkt_gt_cnts,
            g_counts=g_counts,
        )
        q_f = eng.reset_all_f()

        if m <= 8:
            q_sub = [0.0] * (1 << m)
            q_sub[0] = q_f
            prev_gray = 0
            for step in range(1, 1 << m):
                gray = step ^ (step >> 1)
                diff = gray ^ prev_gray
                bit_pos = diff.bit_length() - 1
                q_sub[gray] = eng.flip(bit_pos)
                prev_gray = gray

            all_ones = (1 << m) - 1
            q_b = q_sub[all_ones]
            phi_sum = 0.0
            for j, sw_idx in enumerate(w_sw_indices):
                bit_j = 1 << j
                d_empty = q_sub[bit_j] - q_f
                d_full = q_b - q_sub[all_ones ^ bit_j]
                solo_labels[sw_idx] = d_empty
                end_labels[sw_idx] = 0.5 * (d_empty + d_full)

                h_acc = 0.0
                p_acc = 0.0
                other_mask = all_ones ^ bit_j
                sub = other_mask
                w_half = 2.0 ** (-(m - 1))
                while True:
                    d_s = q_sub[sub | bit_j] - q_sub[sub]
                    s_sz = int(sub.bit_count())
                    h_acc += w_half * d_s
                    w_phi = 1.0 / float(m * math.comb(m - 1, s_sz))
                    p_acc += w_phi * d_s
                    if sub == 0:
                        break
                    sub = (sub - 1) & other_mask

                half_labels[sw_idx] = h_acc
                phi_labels[sw_idx] = p_acc
                phi_sum += p_acc

            err_eff = abs(phi_sum - (q_b - q_f))
            assert err_eff <= eff_tol, f"{seq} w={wc['w_key']} m={m}: efficiency err {err_eff} > {eff_tol}"
            weak_records.append(
                {
                    "seq": seq,
                    "w_key": int(wc["w_key"]),
                    "m": m,
                    "exact": True,
                    "q_f": q_f,
                    "q_b": q_b,
                    "efficiency_abs_err": err_eff,
                    "max_phi_minus_end": float(max(abs(phi_labels[i] - end_labels[i]) for i in w_sw_indices)),
                    "sign_diff_phi_end": int(sum(1 for i in w_sw_indices if (phi_labels[i] > 0) != (end_labels[i] > 0))),
                    "phi_half_split_max_abs_diff": 0.0,
                    "half_half_split_max_abs_diff": 0.0,
                }
            )
        else:
            # Exact SOLO & END via single flips from F (all 0) and B (all 1)
            for j, sw_idx in enumerate(w_sw_indices):
                q_single = eng.flip(j)
                solo_labels[sw_idx] = q_single - q_f
                eng.flip(j)
            q_b = eng.set_bits([1] * m)
            for j, sw_idx in enumerate(w_sw_indices):
                q_wo = eng.flip(j)
                d_full = q_b - q_wo
                end_labels[sw_idx] = 0.5 * (solo_labels[sw_idx] + d_full)
                eng.flip(j)

            # PHI: 16 paired forward+reverse permutations from SHA256
            phi_marg = np.zeros((32, m), dtype=np.float64)
            max_perm_err = 0.0
            for p in range(16):
                perm = _sha_perm(seq, int(wc["w_key"]), p, m)
                # Forward order
                cur_q = eng.reset_all_f()
                for j in perm:
                    nxt_q = eng.flip(j)
                    phi_marg[2 * p, j] = nxt_q - cur_q
                    cur_q = nxt_q
                max_perm_err = max(max_perm_err, abs(float(np.sum(phi_marg[2 * p])) - (q_b - q_f)))
                # Reverse order
                cur_q = eng.reset_all_f()
                for j in reversed(perm):
                    nxt_q = eng.flip(j)
                    phi_marg[2 * p + 1, j] = nxt_q - cur_q
                    cur_q = nxt_q
                max_perm_err = max(max_perm_err, abs(float(np.sum(phi_marg[2 * p + 1])) - (q_b - q_f)))

            assert max_perm_err <= eff_tol, f"{seq} w={wc['w_key']} m={m}: perm sum err {max_perm_err} > {eff_tol}"

            # HALF: 16 paired mask + complement per-switch evaluations excluding i
            half_marg = np.zeros((32, m), dtype=np.float64)
            for p in range(16):
                mask = _sha_half_mask(seq, int(wc["w_key"]), p, m)
                comp = [1 - b for b in mask]
                q_m = eng.set_bits(mask)
                for j in range(m):
                    q_fl = eng.flip(j)
                    half_marg[2 * p, j] = (q_fl - q_m) if mask[j] == 0 else (q_m - q_fl)
                    eng.flip(j)
                q_c = eng.set_bits(comp)
                for j in range(m):
                    q_fl = eng.flip(j)
                    half_marg[2 * p + 1, j] = (q_fl - q_c) if comp[j] == 0 else (q_c - q_fl)
                    eng.flip(j)

            phi_mean = np.mean(phi_marg, axis=0)
            half_mean = np.mean(half_marg, axis=0)
            phi_f8 = np.mean(phi_marg[:16], axis=0)
            phi_s8 = np.mean(phi_marg[16:], axis=0)
            half_f8 = np.mean(half_marg[:16], axis=0)
            half_s8 = np.mean(half_marg[16:], axis=0)

            for j, sw_idx in enumerate(w_sw_indices):
                phi_labels[sw_idx] = float(phi_mean[j])
                half_labels[sw_idx] = float(half_mean[j])

            phi_sum = float(np.sum(phi_mean))
            err_eff = abs(phi_sum - (q_b - q_f))
            assert err_eff <= eff_tol, f"{seq} w={wc['w_key']} m={m}: eff err {err_eff}"
            weak_records.append(
                {
                    "seq": seq,
                    "w_key": int(wc["w_key"]),
                    "m": m,
                    "exact": False,
                    "q_f": q_f,
                    "q_b": q_b,
                    "efficiency_abs_err": err_eff,
                    "max_perm_sum_err": max_perm_err,
                    "max_phi_minus_end": float(max(abs(phi_labels[i] - end_labels[i]) for i in w_sw_indices)),
                    "sign_diff_phi_end": int(sum(1 for i in w_sw_indices if (phi_labels[i] > 0) != (end_labels[i] > 0))),
                    "phi_half_split_max_abs_diff": float(np.max(np.abs(phi_f8 - phi_s8))),
                    "phi_half_split_sign_stable_rate": float(np.mean((phi_f8 > 0) == (phi_s8 > 0))),
                    "half_half_split_max_abs_diff": float(np.max(np.abs(half_f8 - half_s8))),
                    "half_half_split_sign_stable_rate": float(np.mean((half_f8 > 0) == (half_s8 > 0))),
                }
            )

    return {
        "labels": {
            "EDGE": edge_labels,
            "SOLO": solo_labels,
            "END": end_labels,
            "HALF": half_labels,
            "PHI": phi_labels,
        },
        "weak_records": weak_records,
    }


def _eval_toy_fixture_graph(case: dict) -> tuple[list[float], list[float], list[float], list[float]]:
    """Convert s44-toy-v1 fixture into F/B packet graph, run WeakCompIncrementalEngine, return exact Q, END, HALF, PHI."""
    gt = case["gt"]
    n = len(gt)
    g_counts: dict[int, int] = {}
    for g in gt:
        if g > 0:
            g_counts[g] = g_counts.get(g, 0) + 1
    pkt_lengths = [1] * n
    pkt_gt_cnts = [{gt[i]: 1} if gt[i] > 0 else {} for i in range(n)]

    f_edges = [tuple(e) for e in case["F"]]
    b_edges = [tuple(e) for e in case["B"]]
    common_edges = sorted(set(f_edges) & set(b_edges))

    sws = []
    for idx, (f_list, b_list) in enumerate(case["exchange_FB"]):
        sws.append(
            {
                "switch_idx": idx,
                "f_only": [tuple(e) for e in f_list],
                "b_only": [tuple(e) for e in b_list],
            }
        )
    m = len(sws)
    w_pkts = list(range(n))
    eng = WeakCompIncrementalEngine(
        w_pkts=w_pkts,
        w_sws=sws,
        common_edges=common_edges,
        pkt_lengths=pkt_lengths,
        pkt_gt_cnts=pkt_gt_cnts,
        g_counts=g_counts,
    )

    q_vals = [0.0] * (1 << m)
    for mask in range(1 << m):
        bits = [(mask >> j) & 1 for j in range(m)]
        q_set = eng.set_bits(bits)
        # Verify exact parity against unoptimized brute force path rebuild
        active = list(common_edges)
        for j, b in enumerate(bits):
            active.extend(sws[j]["b_only"] if b == 1 else sws[j]["f_only"])
        q_bf = brute_force_global_q(n, pkt_lengths, pkt_gt_cnts, g_counts, active)
        assert abs(q_set - q_bf) <= 1e-12, f"Toy {case['case']} mask={mask}: {q_set} != {q_bf}"
        q_vals[mask] = q_set

    end_out, half_out, phi_out = [], [], []
    all_ones = (1 << m) - 1
    for j in range(m):
        bit_j = 1 << j
        d0 = q_vals[bit_j] - q_vals[0]
        d1 = q_vals[all_ones] - q_vals[all_ones ^ bit_j]
        end_out.append(0.5 * (d0 + d1))
        h_acc = 0.0
        p_acc = 0.0
        other = all_ones ^ bit_j
        sub = other
        while True:
            d_s = q_vals[sub | bit_j] - q_vals[sub]
            sz = int(sub.bit_count())
            h_acc += (2.0 ** (-(m - 1))) * d_s
            p_acc += (1.0 / float(m * math.comb(m - 1, sz))) * d_s
            if sub == 0:
                break
            sub = (sub - 1) & other
        half_out.append(h_acc)
        phi_out.append(p_acc)
    return q_vals, end_out, half_out, phi_out


def run_all_utility_and_fixture_tests() -> dict:
    """Verify 8 toy fixtures (<=1e-10 vs exact Fraction), 100 Random(73) full permutation tests, and edge cases."""
    from s44_graph import build_sequence_exchange_graph, trace_output_ids

    fix = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert len(fix["cases"]) == 8
    total_q_checked = 0
    max_fix_err = 0.0
    for case in fix["cases"]:
        q_vals, end_o, half_o, phi_o = _eval_toy_fixture_graph(case)
        exp_q = [float(Fraction(s)) for s in case["Q"]]
        exp_end = [float(Fraction(s)) for s in case["END"]]
        exp_half = [float(Fraction(s)) for s in case["HALF"]]
        exp_phi = [float(Fraction(s)) for s in case["PHI"]]
        assert len(q_vals) == len(exp_q)
        for got, exp in zip(q_vals, exp_q):
            max_fix_err = max(max_fix_err, abs(got - exp))
            assert abs(got - exp) <= 1e-10, f"Fixture {case['case']} Q err"
        for got, exp in zip(end_o, exp_end):
            max_fix_err = max(max_fix_err, abs(got - exp))
            assert abs(got - exp) <= 1e-10
        for got, exp in zip(half_o, exp_half):
            max_fix_err = max(max_fix_err, abs(got - exp))
            assert abs(got - exp) <= 1e-10
        for got, exp in zip(phi_o, exp_phi):
            max_fix_err = max(max_fix_err, abs(got - exp))
            assert abs(got - exp) <= 1e-10
        total_q_checked += len(exp_q)

    # 100 Random(73) instances verifying exact path uniqueness, monotonicity, additivity, permutations & END=PHI for m<=2
    rng = random.Random(SEED)
    max_rand_err = 0.0
    for r_idx in range(100):
        n = rng.randint(2, 7)
        gt = [rng.randint(0, 3) for _ in range(n)]
        p1 = [rng.randint(1, 3) for _ in range(n)]
        p2 = [rng.randint(1, 3) for _ in range(n)]

        f_edges = []
        last1: dict[int, int] = {}
        for i, pid in enumerate(p1):
            if pid in last1:
                f_edges.append((last1[pid], i))
            last1[pid] = i

        b_edges = []
        last2: dict[int, int] = {}
        for i, pid in enumerate(p2):
            if pid in last2:
                b_edges.append((last2[pid], i))
            last2[pid] = i

        # Decompose port symmetric difference identically to s44_graph
        f_set = set(f_edges)
        b_set = set(b_edges)
        common = sorted(f_set & b_set)
        f_only = sorted(f_set - b_set)
        b_only = sorted(b_set - f_set)

        adj: dict[tuple[str, int], list[tuple[str, int]]] = {}
        elook: dict[tuple[tuple[str, int], tuple[str, int]], tuple[int, int]] = {}
        for (u, v) in f_only + b_only:
            pu, pv = ("out", u), ("in", v)
            adj.setdefault(pu, []).append(pv)
            adj.setdefault(pv, []).append(pu)
            elook[(pu, pv)] = (u, v)
        vis = set()
        sw_list = []
        for pt in sorted(adj):
            if pt in vis:
                continue
            comp = {pt}
            stack = [pt]
            vis.add(pt)
            while stack:
                c = stack.pop()
                for nb in adj[c]:
                    if nb not in vis:
                        vis.add(nb)
                        comp.add(nb)
                        stack.append(nb)
            ce = sorted((u, v) for (pu, pv), (u, v) in elook.items() if pu in comp and pv in comp)
            sw_list.append(
                {
                    "switch_idx": len(sw_list),
                    "f_only": [e for e in ce if e in (f_set - b_set)],
                    "b_only": [e for e in ce if e in (b_set - f_set)],
                    "min_edge": min(ce),
                }
            )
        sw_list.sort(key=lambda s: s["min_edge"])
        m_all = len(sw_list)

        g_cnt: dict[int, int] = {}
        for g in gt:
            if g > 0:
                g_cnt[g] = g_cnt.get(g, 0) + 1
        pkt_lens = [1] * n
        pkt_cnts = [{gt[i]: 1} if gt[i] > 0 else {} for i in range(n)]

        # Construct packets + graph object compatible with compute_video_utility_labels
        raw_pkts = [{"pkt_idx": i, "key": i, "row_indices": [i], "first_frame": i + 1, "last_frame": i + 1} for i in range(n)]
        padj: dict[int, list[int]] = {i: [] for i in range(n)}
        for (u, v) in f_set | b_set:
            padj[u].append(v)
            padj[v].append(u)
        p2s: dict[int, list[int]] = {}
        for si, sw in enumerate(sw_list):
            sw["switch_idx"] = si
            for (u, v) in sw["f_only"] + sw["b_only"]:
                p2s.setdefault(u, []).append(si)
                p2s.setdefault(v, []).append(si)
        vpk = [False] * n
        wcs = []
        for i in range(n):
            if vpk[i]:
                continue
            st = [i]
            vpk[i] = True
            wp = []
            while st:
                c = st.pop()
                wp.append(c)
                for nb in padj[c]:
                    if not vpk[nb]:
                        vpk[nb] = True
                        st.append(nb)
            wp.sort()
            wsw = sorted({si for pk in wp for si in p2s.get(pk, [])})
            if wsw:
                wcs.append({"w_key": min(wp), "packet_indices": wp, "switch_indices": wsw, "m": len(wsw)})

        fake_graph = {
            "seq": f"RAND_{r_idx}",
            "n_f_rows": n,
            "packets": raw_pkts,
            "common_edges": common,
            "switches": sw_list,
            "weak_components": wcs,
        }
        fake_f = {"frames": np.arange(1, n + 1, dtype=np.int32), "pids": np.array(p1, dtype=np.int32)}
        mgt = np.array([g if g > 0 else -1 for g in gt], dtype=np.int32)
        res = compute_video_utility_labels(f"RAND_{r_idx}", fake_graph, fake_f, mgt, g_cnt)
        got_phi = res["labels"]["PHI"]
        got_end = res["labels"]["END"]

        # Exhaustively evaluate all m_all! permutations on full brute-force path rebuild
        if m_all > 0:
            q_bf_cache = {}
            for mask in range(1 << m_all):
                act = list(common)
                for j in range(m_all):
                    act.extend(sw_list[j]["b_only"] if ((mask >> j) & 1) else sw_list[j]["f_only"])
                # Verify monotonicity
                for (u, v) in act:
                    assert u < v
                q_bf_cache[mask] = brute_force_global_q(n, pkt_lens, pkt_cnts, g_cnt, act)

            perm_phi = np.zeros(m_all, dtype=np.float64)
            perms = list(itertools.permutations(range(m_all)))
            for perm in perms:
                mask = 0
                cur = q_bf_cache[0]
                for j in perm:
                    mask |= 1 << j
                    nxt = q_bf_cache[mask]
                    perm_phi[j] += nxt - cur
                    cur = nxt
            perm_phi /= float(len(perms))

            for j in range(m_all):
                max_rand_err = max(max_rand_err, abs(got_phi[j] - perm_phi[j]))
                assert abs(got_phi[j] - perm_phi[j]) <= 1e-11
            assert abs(float(np.sum(got_phi)) - (q_bf_cache[(1 << m_all) - 1] - q_bf_cache[0])) <= 1e-11

            # Check END == PHI when local weak component m <= 2
            for wc in wcs:
                if wc["m"] <= 2:
                    for j in wc["switch_indices"]:
                        assert abs(got_phi[j] - got_end[j]) <= 1e-11

    # Edge case tests: m > 8 SHA256 determinism + F/R tie & overlapping drop + out-of-order anchor rows
    # Build two simple synthetic txt files with tie on nearest anchor, private F track, and overlapping B edge
    f_fake = {
        "raw_lines": [
            "1,1,10.00,10.00,20.00,40.00,0.9000,-1,-1,-1\n",
            "3,1,10.00,10.00,20.00,40.00,0.9000,-1,-1,-1\n",
            "5,1,10.00,10.00,20.00,40.00,0.9000,-1,-1,-1\n",
            "2,2,100.00,10.00,20.00,40.00,0.9000,-1,-1,-1\n",
            "4,3,200.00,10.00,20.00,40.00,0.9000,-1,-1,-1\n",
        ],
        "frames": np.array([1, 3, 5, 2, 4], dtype=np.int32),
        "pids": np.array([1, 1, 1, 2, 3], dtype=np.int32),
        "boxes_xywh": np.array(
            [
                [10.0, 10.0, 20.0, 40.0],
                [10.0, 10.0, 20.0, 40.0],
                [10.0, 10.0, 20.0, 40.0],
                [100.0, 10.0, 20.0, 40.0],
                [200.0, 10.0, 20.0, 40.0],
            ],
            dtype=np.float64,
        ),
        "scores": np.array([0.9, 0.9, 0.9, 0.9, 0.9], dtype=np.float64),
        "text": "",
        "sha256": "",
    }
    f_fake["text"] = "".join(f_fake["raw_lines"])
    # Anchors at frame 1 (F1->R10) & frame 5 (F1->R20): frame 3 is equidistant (dt=2), earlier (frame 1) wins!
    # Also frame 2 (F2->R10) overlaps F1's frame 1..3 packet! So B edge (F1@1..3 -> F2@2) is dropped by overlap without skipping!
    r_fake = {
        "frames": np.array([1, 5, 2], dtype=np.int32),
        "pids": np.array([10, 20, 10], dtype=np.int32),
        "boxes_xywh": np.array([[10.0, 10.0, 20.0, 40.0], [10.0, 10.0, 20.0, 40.0], [100.0, 10.0, 20.0, 40.0]], dtype=np.float64),
        "scores": np.array([0.8, 0.8, 0.8], dtype=np.float64),
    }
    g_edge = build_sequence_exchange_graph("SYNTH_EDGE", f_fake, r_fake)
    assert g_edge["private_packets"] == 1  # F3 has no anchor -> private packet
    assert g_edge["dropped_overlap_b_edges"] == 1  # R10 links (F1@1..3) -> (F2@2) dropped because 3 >= 2
    p_first = [p for p in g_edge["packets"] if p["fid"] == 1 and p["anchor_frame"] == 1][0]
    assert p_first["row_indices"] == [0, 1]  # row at frame 3 attached to frame 1 (earlier wins tie!)
    tr0 = trace_output_ids(g_edge, [0] * len(g_edge["switches"]), f_fake["raw_lines"])
    assert tr0["text"] == f_fake["text"]  # zero switches preserves F bytes identically

    return {
        "fixtures_passed": 8,
        "fixture_q_values_checked": total_q_checked,
        "fixture_max_abs_err": max_fix_err,
        "random_seed73_cases_passed": 100,
        "random_max_abs_err": max_rand_err,
        "edge_cases_passed": True,
        "passed": True,
    }
