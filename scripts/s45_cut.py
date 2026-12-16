#!/usr/bin/env python3
"""S45 canonical tick quantization, exact Python-int Dinic s-t min-cut solver, decoders, and 6+300 fixture checks."""

from __future__ import annotations

from collections import deque
from decimal import Decimal, ROUND_HALF_EVEN
from fractions import Fraction
import json
import random

import numpy as np

from s45_common import FIXTURE, SEED, TICK_SCALE


def quantize_ticks_nonneg(r: float) -> int:
    """Canonical round-to-nearest-even(1e6 * r) avoiding float truncation edge drift."""
    val = max(0.0, float(r))
    d = Decimal.from_float(val) * Decimal(TICK_SCALE)
    return int(d.quantize(Decimal("1"), rounding=ROUND_HALF_EVEN))


class _Edge:
    __slots__ = ("to", "rev", "cap")

    def __init__(self, to: int, rev: int, cap: int):
        self.to = to
        self.rev = rev
        self.cap = cap


class _IntDinic:
    """Arbitrary-precision Python int Dinic max-flow + source-reachable cut set."""

    def __init__(self, n: int):
        self.n = n
        self.adj: list[list[_Edge]] = [[] for _ in range(n)]

    def add_edge(self, u: int, v: int, cap: int) -> None:
        if cap <= 0:
            return
        fwd = _Edge(v, len(self.adj[v]), int(cap))
        rev = _Edge(u, len(self.adj[u]), 0)
        self.adj[u].append(fwd)
        self.adj[v].append(rev)

    def _bfs(self, s: int, t: int, level: list[int]) -> bool:
        for i in range(self.n):
            level[i] = -1
        level[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for e in self.adj[u]:
                if e.cap > 0 and level[e.to] < 0:
                    level[e.to] = level[u] + 1
                    if e.to == t:
                        return True
                    q.append(e.to)
        return level[t] >= 0

    def _dfs(self, u: int, t: int, pushed: int, level: list[int], ptr: list[int]) -> int:
        if pushed == 0 or u == t:
            return pushed
        edges = self.adj[u]
        while ptr[u] < len(edges):
            e = edges[ptr[u]]
            if e.cap > 0 and level[e.to] == level[u] + 1:
                tr = self._dfs(e.to, t, pushed if pushed < e.cap else e.cap, level, ptr)
                if tr > 0:
                    e.cap -= tr
                    self.adj[e.to][e.rev].cap += tr
                    return tr
            ptr[u] += 1
        return 0

    def max_flow_and_source_cut(self, s: int, t: int) -> tuple[int, set[int]]:
        flow = 0
        level = [-1] * self.n
        while self._bfs(s, t, level):
            ptr = [0] * self.n
            while True:
                pushed = self._dfs(s, t, 1 << 200, level, ptr)
                if pushed == 0:
                    break
                flow += pushed
        # Residual BFS from s for exact cut S
        reachable = {s}
        q = deque([s])
        while q:
            u = q.popleft()
            for e in self.adj[u]:
                if e.cap > 0 and e.to not in reachable:
                    reachable.add(e.to)
                    q.append(e.to)
        return flow, reachable


def solve_cut_exact(n_cells: int, int_terms: list[tuple[str, tuple[int, ...], int]]) -> dict:
    """Exact binary s-t mincut maximizing sum(activated integer reward) with ties preferring fewest R cells."""
    if n_cells == 0:
        return {"bits": [], "activated_ticks": 0, "min_cut_value": 0, "n_r_cells": 0}

    pos_terms = [(side, tuple(cells), int(w)) for (side, cells, w) in int_terms if int(w) > 0]
    mult = n_cells + 1
    total_finite = sum(w * mult for (_s, _c, w) in pos_terms) + n_cells
    inf_cap = total_finite + 1

    src = 0
    n_pos = len(pos_terms)
    sink = n_cells + n_pos + 1
    dinic = _IntDinic(sink + 1)

    for u in range(n_cells):
        dinic.add_edge(1 + u, sink, 1)

    for k, (side, cells, w) in enumerate(pos_terms):
        r_node = 1 + n_cells + k
        W = w * mult
        if side == "R":
            dinic.add_edge(src, r_node, W)
            for c in cells:
                dinic.add_edge(r_node, 1 + c, inf_cap)
        elif side == "F":
            for c in cells:
                dinic.add_edge(1 + c, r_node, inf_cap)
            dinic.add_edge(r_node, sink, W)
        else:
            raise ValueError(f"Unknown side {side}")

    flow, s_set = dinic.max_flow_and_source_cut(src, sink)
    bits = [1 if (1 + u) in s_set else 0 for u in range(n_cells)]
    n_r = sum(bits)

    activated = 0
    unactivated = 0
    for side, cells, w in pos_terms:
        target = 1 if side == "R" else 0
        if all(bits[c] == target for c in cells):
            activated += w
        else:
            unactivated += w

    assert flow == unactivated * mult + n_r, f"Min-cut identity failed: flow={flow} != {unactivated*mult + n_r}"
    return {
        "bits": bits,
        "activated_ticks": int(activated),
        "unactivated_ticks": int(unactivated),
        "min_cut_value": int(flow),
        "n_r_cells": int(n_r),
    }


def score_terms_at_bits(int_terms: list[tuple[str, tuple[int, ...], int]], bits: list[int]) -> int:
    tot = 0
    for side, cells, w in int_terms:
        target = 1 if side == "R" else 0
        if all(bits[c] == target for c in cells):
            tot += int(w)
    return tot


def decode_all_policies_from_pred_r(part: dict, terms: list[dict], pred_r: np.ndarray) -> dict[str, dict]:
    """Given continuous nonnegative term rewards pred_r, compute canonical integer decisions for VIDEO, GROUP, SPLIT, FLAT, CUT."""
    n_cells = int(part["n_cells"])
    int_terms = [
        (t["side"], tuple(t["cells"]), quantize_ticks_nonneg(float(pred_r[k])))
        for k, t in enumerate(terms)
    ]

    # 1. VIDEO (pick best uniform side F=[0]*N vs R=[1]*N; ties -> F)
    sum_f = sum(w for s, _cs, w in int_terms if s == "F")
    sum_r = sum(w for s, _cs, w in int_terms if s == "R")
    video_bits = [1] * n_cells if sum_r > sum_f else [0] * n_cells

    # 2. GROUP (within each connected cell group sharing parent tracks, pick uniform F or R; ties -> F)
    cell_to_grp = {}
    for g_idx, grp in enumerate(part["cell_groups"]):
        for c in grp:
            cell_to_grp[c] = g_idx
    grp_f = [0] * len(part["cell_groups"])
    grp_r = [0] * len(part["cell_groups"])
    for side, cells, w in int_terms:
        gi = cell_to_grp[cells[0]]
        if side == "F":
            grp_f[gi] += w
        else:
            grp_r[gi] += w
    group_bits = [0] * n_cells
    for g_idx, grp in enumerate(part["cell_groups"]):
        choose = 1 if grp_r[g_idx] > grp_f[g_idx] else 0
        for c in grp:
            group_bits[c] = choose

    # 3. SPLIT (doubled integers: diag -> 2*w, off-diag -> w to each endpoint; ties -> F)
    f_2x = [0] * n_cells
    r_2x = [0] * n_cells
    for side, cells, w in int_terms:
        if len(cells) == 1:
            if side == "F":
                f_2x[cells[0]] += 2 * w
            else:
                r_2x[cells[0]] += 2 * w
        else:
            c1, c2 = cells
            if side == "F":
                f_2x[c1] += w
                f_2x[c2] += w
            else:
                r_2x[c1] += w
                r_2x[c2] += w
    split_bits = [1 if r_2x[u] > f_2x[u] else 0 for u in range(n_cells)]

    # 4. CUT (joint binary mincut over int_terms)
    cut_res = solve_cut_exact(n_cells, int_terms)
    cut_bits = cut_res["bits"]

    # 5. FLAT (replace predicted y with mass-weighted mean y_hat per parent track keeping total unrounded reward, then quantize & mincut)
    by_parent_idx: dict[tuple[str, int], list[int]] = {}
    for k, t in enumerate(terms):
        by_parent_idx.setdefault((t["side"], t["parent_id"]), []).append(k)
    flat_pred_r = np.zeros_like(pred_r)
    for (_side, _pid), idxs in by_parent_idx.items():
        m_sum = float(sum(float(terms[k]["mass"]) for k in idxs))
        r_sum = float(sum(float(pred_r[k]) for k in idxs))
        yhat = min(1.0, max(0.0, r_sum / m_sum)) if m_sum > 0.0 else 0.0
        for k in idxs:
            flat_pred_r[k] = float(terms[k]["mass"]) * yhat
    flat_terms = [
        (t["side"], tuple(t["cells"]), quantize_ticks_nonneg(float(flat_pred_r[k])))
        for k, t in enumerate(terms)
    ]
    flat_res = solve_cut_exact(n_cells, flat_terms)
    flat_bits = flat_res["bits"]

    # Verify CUT's integer objective under original int_terms is >= EVERY comparator!
    cut_obj = score_terms_at_bits(int_terms, cut_bits)
    cut_tuple = (-cut_obj, sum(cut_bits), cut_bits)
    out = {}
    for name, bits in (
        ("F", [0] * n_cells),
        ("R", [1] * n_cells),
        ("VIDEO", video_bits),
        ("GROUP", group_bits),
        ("SPLIT", split_bits),
        ("FLAT", flat_bits),
        ("CUT", cut_bits),
    ):
        obj_on_cut_w = score_terms_at_bits(int_terms, bits)
        assert cut_obj >= obj_on_cut_w, f"{part['seq']} {name}: cut_obj={cut_obj} < {obj_on_cut_w}"
        if obj_on_cut_w == cut_obj and name != "CUT":
            assert sum(cut_bits) <= sum(bits)
        out[name] = {
            "bits": bits,
            "score_on_cut_ticks": int(obj_on_cut_w),
            "n_r_cells": int(sum(bits)),
        }
    out["_int_terms"] = int_terms
    out["_flat_int_terms"] = flat_terms
    return out


def run_cut_and_fixture_unit_tests() -> dict:
    """Verify all 6 integer_cut fixtures, 3 one_track fixtures, and 300 Random(73) brute-force optimality/tie checks."""
    fix = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert len(fix["integer_cut"]) == 6
    for idx, case in enumerate(fix["integer_cut"]):
        terms = [(side, tuple(cells), int(w)) for (side, cells, w) in case["rewards"]]
        res = solve_cut_exact(int(case["n"]), terms)
        assert res["bits"] == case["R_bits"], f"Fixture integer_cut[{idx}] bits {res['bits']} != {case['R_bits']}"
        assert res["activated_ticks"] == case["score"], f"Fixture integer_cut[{idx}] score {res['activated_ticks']} != {case['score']}"

    # 3 one_track fixtures checking exact LB and Q over all subsets (<= 1e-10)
    from s45_features import eval_partition_lb_and_q

    max_one_err = 0.0
    for idx, case in enumerate(fix["one_track"]):
        g_counts = {int(k): int(v) for k, v in case["G"].items()}
        blks_raw = case["blocks"]
        n_b = len(blks_raw)
        fake_blks = []
        blk_cnts = {}
        blk_lens = {}
        t_cnt = {}
        row_cursor = 0
        for bpos, row_gts in enumerate(blks_raw):
            rlist = list(range(row_cursor, row_cursor + len(row_gts)))
            row_cursor += len(row_gts)
            fake_blks.append({"side": "F", "parent_id": 1, "cell_idx": bpos, "row_indices": rlist})
            bc = {}
            for g in row_gts:
                if g > 0:
                    bc[g] = bc.get(g, 0) + 1
                    t_cnt[g] = t_cnt.get(g, 0) + 1
            blk_cnts[("F", 1, bpos)] = bc
            blk_lens[("F", 1, bpos)] = len(row_gts)
        fake_part = {"f_blocks_by_parent": {1: fake_blks}, "r_blocks_by_parent": {}}
        fake_lbl = {
            "g_counts": g_counts,
            "blk_gt_cnts": blk_cnts,
            "blk_lengths": blk_lens,
            "track_tot_cnts": {("F", 1): t_cnt},
            "track_lengths": {("F", 1): row_cursor},
        }
        assert len(case["bound_and_Q"]) == (1 << n_b)
        for mask, (exp_lb_s, exp_q_s) in enumerate(case["bound_and_Q"]):
            # In fixture: mask LSB is first block retaining it; bits==0 keeps F in our API
            keep_bits = [0 if ((mask >> j) & 1) else 1 for j in range(n_b)]
            lb, q = eval_partition_lb_and_q(fake_part, fake_lbl, keep_bits)
            exp_lb = float(Fraction(exp_lb_s))
            exp_q = float(Fraction(exp_q_s))
            max_one_err = max(max_one_err, abs(lb - exp_lb), abs(q - exp_q))
            assert abs(lb - exp_lb) <= 1e-10 and abs(q - exp_q) <= 1e-10
            assert lb <= q + 1e-12

    # 300 Random(73) instances: N=randint(1,8), 4*N terms, exhaustive brute force comparison (score, fewest R, lex F-first)
    rng = random.Random(SEED)
    for r_idx in range(300):
        N = rng.randint(1, 8)
        terms = []
        for _ in range(4 * N):
            side = rng.choice(["F", "R"])
            cs = tuple(sorted(rng.sample(range(N), rng.randint(1, min(2, N)))))
            w = rng.randint(0, 30)
            terms.append((side, cs, w))
        res = solve_cut_exact(N, terms)
        best_key = None
        best_bits = None
        best_sc = -1
        for mask in range(1 << N):
            bits = [(mask >> j) & 1 for j in range(N)]
            sc = score_terms_at_bits(terms, bits)
            key = (-sc, sum(bits), bits)
            if best_key is None or key < best_key:
                best_key = key
                best_bits = bits
                best_sc = sc
        assert res["bits"] == best_bits, f"Rand300[{r_idx}] bits {res['bits']} != {best_bits}"
        assert res["activated_ticks"] == best_sc

    # Huge-integer non-overflow stress test (10^15 ticks)
    big_res = solve_cut_exact(2, [("R", (0, 1), 10**15), ("F", (0,), 5 * 10**14)])
    assert big_res["bits"] == [1, 1] and big_res["activated_ticks"] == 10**15

    return {
        "integer_cut_fixtures": 6,
        "one_track_fixtures": 3,
        "one_track_max_abs_err": max_one_err,
        "random_seed73_cases": 300,
        "huge_int_non_overflow": True,
        "passed": True,
    }
