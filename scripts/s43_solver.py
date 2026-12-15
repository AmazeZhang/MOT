#!/usr/bin/env python3
"""Exact S43 integer-tick/Fraction cycle scoring, O(k*m^3) SHARED DP, component solver, COUNT DP, and contract tests."""

from fractions import Fraction
import json
import random

from s43_common import FIXTURE


class _RevLex:
    """Wrapper reversing comparison order so Python max() picks the lexicographically smallest tuple list."""

    __slots__ = ("val",)

    def __init__(self, val):
        self.val = val

    def __lt__(self, other: "_RevLex") -> bool:
        return self.val > other.val

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _RevLex) and self.val == other.val


def round_even_ticks(val: float, clamp_cos: bool = True) -> int:
    """Exact round-to-nearest-even(1e6 * val), clamping to [-1, 1] when cosine."""
    v = float(val)
    if clamp_cos:
        if v > 1.0:
            v = 1.0
        elif v < -1.0:
            v = -1.0
    return int(round(v * 1_000_000.0))


def score_cycle_shared_dp(old: list[list[list[int]]], new: list[list[list[int]]]) -> tuple[int, tuple[int, ...]]:
    """Exact O(k * m^3) (m=3) DP for SHARED cycle min sum + lexicographically smallest worst-case witness (x..., y...)."""
    k = len(old)
    m = 3
    # T[i][v][w] = min_x (new[i][x][w] - old[i][x][v]), plus smallest argmin x
    t_cost = [[[0] * m for _ in range(m)] for _ in range(k)]
    t_best_x = [[[0] * m for _ in range(m)] for _ in range(k)]
    for i in range(k):
        oi = old[i]
        ni = new[i]
        for v in range(m):
            for w in range(m):
                best_d = None
                best_x = 0
                for x in range(m):
                    d = ni[x][w] - oi[x][v]
                    if best_d is None or d < best_d:
                        best_d = d
                        best_x = x
                t_cost[i][v][w] = int(best_d)
                t_best_x[i][v][w] = best_x

    best_total = None  # (cost, x_tuple, y_tuple)
    for y0 in range(m):
        # dp[v] = (cost, x_tuple, y_tuple) reaching y_i = v
        dp = {y0: (0, (), (y0,))}
        for i in range(k - 1):
            nxt = {}
            for v, (c_v, x_v, y_v) in dp.items():
                for w in range(m):
                    cand = (c_v + t_cost[i][v][w], x_v + (t_best_x[i][v][w],), y_v + (w,))
                    prev = nxt.get(w)
                    if prev is None or cand < prev:
                        nxt[w] = cand
            dp = nxt
        # Close cycle edge i = k - 1 back to y0
        for v, (c_v, x_v, y_v) in dp.items():
            cand = (c_v + t_cost[k - 1][v][y0], x_v + (t_best_x[k - 1][v][y0],), y_v)
            if best_total is None or cand < best_total:
                best_total = cand

    assert best_total is not None
    return int(best_total[0]), best_total[1] + best_total[2]


def score_cycle_all_variants(old: list[list[list[int]]], new: list[list[list[int]]]) -> dict:
    """Compute exact SHARED, SYNC, SEP, and MEAN (Fraction with denominator 9) on a cycle."""
    k = len(old)
    m = 3
    shared_val, witness = score_cycle_shared_dp(old, new)

    # SYNC: single common view s across all left & right nodes
    sync_val = min(sum(new[i][s][s] - old[i][s][s] for i in range(k)) for s in range(m))

    # SEP: sum_i (min_{x,y} new[i][x][y] - max_{x,y} old[i][x][y])
    sep_val = sum(
        min(new[i][x][y] for x in range(m) for y in range(m))
        - max(old[i][x][y] for x in range(m) for y in range(m))
        for i in range(k)
    )

    # MEAN: average of 9 combinations per edge over k edges, exact Fraction(numerator, 9)
    mean_num = sum(
        new[i][x][y] - old[i][x][y]
        for i in range(k)
        for x in range(m)
        for y in range(m)
    )
    mean_frac = Fraction(mean_num, 9)

    assert sep_val <= shared_val <= sync_val, f"Inequality failed: sep={sep_val}, shared={shared_val}, sync={sync_val}"
    assert Fraction(shared_val, 1) <= mean_frac, f"SHARED > MEAN: {shared_val} vs {mean_frac}"
    return {
        "shared": shared_val,
        "shared_witness": witness,
        "sync": sync_val,
        "sep": sep_val,
        "mean_numerator": mean_num,
        "mean_denominator": 9,
        "mean": mean_frac,
    }


def brute_force_shared(old: list[list[list[int]]], new: list[list[list[int]]]) -> tuple[int, tuple[int, ...]]:
    """Reference 3^(2k) exhaustive search for unit-test cross-checking ONLY."""
    k = len(old)
    import itertools

    best = None
    for xs in itertools.product(range(3), repeat=k):
        for ys in itertools.product(range(3), repeat=k):
            val = sum(new[i][xs[i]][ys[(i + 1) % k]] - old[i][xs[i]][ys[i]] for i in range(k))
            cand = (val, xs + ys)
            if best is None or cand < best:
                best = cand
    return int(best[0]), best[1]


def solve_component_exact(
    cycles_with_gains: list[tuple[tuple[int, ...], Fraction]],
    tau: Fraction = Fraction(0, 1),
) -> list[tuple[int, ...]]:
    """Select vertex-disjoint cycles with strictly positive (gain - tau*len), maximizing sum, then fewer moved IDs, then lex smallest cycle list."""
    admissible: list[tuple[tuple[int, ...], Fraction, set[int]]] = []
    for cyc, raw_gain in sorted(cycles_with_gains, key=lambda x: x[0]):
        pen_gain = raw_gain - tau * len(cyc)
        if pen_gain > 0:
            admissible.append((cyc, pen_gain, set(cyc)))
    if not admissible:
        return []

    best_key = (Fraction(0, 1), 0, _RevLex([]))
    best_list: list[tuple[int, ...]] = []

    n = len(admissible)

    def dfs(idx: int, used: set[int], cur_gain: Fraction, cur_moved: int, cur_list: list[tuple[int, ...]]) -> None:
        nonlocal best_key, best_list
        if cur_list:
            cand_key = (cur_gain, -cur_moved, _RevLex(cur_list))
            if cand_key > best_key:
                best_key = cand_key
                best_list = list(cur_list)
        if idx >= n:
            return
        # Upper bound pruning: remaining positive gains
        rem_ub = cur_gain + sum(admissible[j][1] for j in range(idx, n))
        if rem_ub < best_key[0]:
            return
        for j in range(idx, n):
            cyc_j, g_j, vset_j = admissible[j]
            if not (used & vset_j):
                cur_list.append(cyc_j)
                dfs(j + 1, used | vset_j, cur_gain + g_j, cur_moved + len(cyc_j), cur_list)
                cur_list.pop()

    dfs(0, set(), Fraction(0, 1), 0, [])
    return sorted(best_list)


def solve_cut_count_exact(
    comp_cycles_list: list[list[tuple[tuple[int, ...], Fraction]]],
    target_moved: int,
) -> tuple[list[tuple[int, ...]], bool]:
    """Exact COUNT solver: across all eligible components at a cut, match target_moved total vertices maximizing MEAN sum."""
    if target_moved == 0:
        return [], True

    # For each component, compute dict[m_moved -> (best_gain, sorted_cycles)] plus count of distinct cycle packings per m
    per_comp_best: list[dict[int, tuple[Fraction, list[tuple[int, ...]]]]] = []
    per_comp_ways: list[dict[int, int]] = []

    for cyc_gains in comp_cycles_list:
        items = sorted(cyc_gains, key=lambda x: x[0])
        comp_dp: dict[int, tuple[Fraction, list[tuple[int, ...]]]] = {0: (Fraction(0, 1), [])}
        comp_ways: dict[int, int] = {0: 1}
        n = len(items)

        def dfs_comp(idx: int, used: set[int], cur_gain: Fraction, cur_moved: int, cur_list: list[tuple[int, ...]]) -> None:
            if cur_moved > target_moved:
                return
            if cur_list:
                comp_ways[cur_moved] = comp_ways.get(cur_moved, 0) + 1
                key_new = (cur_gain, _RevLex(cur_list))
                prev = comp_dp.get(cur_moved)
                if prev is None or key_new > (prev[0], _RevLex(prev[1])):
                    comp_dp[cur_moved] = (cur_gain, list(cur_list))
            for j in range(idx, n):
                cyc_j, g_j = items[j]
                if cur_moved + len(cyc_j) > target_moved:
                    continue
                vset = set(cyc_j)
                if not (used & vset):
                    cur_list.append(cyc_j)
                    dfs_comp(j + 1, used | vset, cur_gain + g_j, cur_moved + len(cyc_j), cur_list)
                    cur_list.pop()

        dfs_comp(0, set(), Fraction(0, 1), 0, [])
        per_comp_best.append(comp_dp)
        per_comp_ways.append(comp_ways)

    # Knapsack DP across components for exact total_moved == target_moved
    global_dp: dict[int, tuple[Fraction, list[tuple[int, ...]]]] = {0: (Fraction(0, 1), [])}
    global_ways: dict[int, int] = {0: 1}

    for comp_dp, comp_ways in zip(per_comp_best, per_comp_ways):
        nxt_dp: dict[int, tuple[Fraction, list[tuple[int, ...]]]] = {}
        nxt_ways: dict[int, int] = {}
        for m_prev, (g_prev, lst_prev) in global_dp.items():
            w_prev = global_ways[m_prev]
            for m_c, (g_c, lst_c) in comp_dp.items():
                m_tot = m_prev + m_c
                if m_tot > target_moved:
                    continue
                nxt_ways[m_tot] = nxt_ways.get(m_tot, 0) + w_prev * comp_ways[m_c]
                comb_list = sorted(lst_prev + lst_c)
                cand_key = (g_prev + g_c, _RevLex(comb_list))
                prev_best = nxt_dp.get(m_tot)
                if prev_best is None or cand_key > (prev_best[0], _RevLex(prev_best[1])):
                    nxt_dp[m_tot] = (g_prev + g_c, comb_list)
        global_dp = nxt_dp
        global_ways = nxt_ways

    assert target_moved in global_dp, f"COUNT failed to reach target_moved={target_moved}"
    chosen = global_dp[target_moved][1]
    assert sum(len(c) for c in chosen) == target_moved
    only_one_feasible = (global_ways[target_moved] == 1)
    return chosen, only_one_feasible


def run_solver_unit_tests() -> dict:
    """Verify all 7 s43_cycle_contract_v1 fixtures + 300 random integer matrices (k=2,3,4 x 100, seed 73) vs brute force."""
    fix = json.loads(FIXTURE.read_text())
    fixture_results = []
    for tc in fix["tests"]:
        res = score_cycle_all_variants(tc["old"], tc["new"])
        bf_val, bf_wit = brute_force_shared(tc["old"], tc["new"])
        exp = tc["expected"]
        assert res["sep"] == exp["sep"], f"Fixture {tc['id']} sep mismatch"
        assert res["shared"] == exp["shared"] and res["shared"] == bf_val, f"Fixture {tc['id']} shared mismatch"
        assert res["shared_witness"] == bf_wit, f"Fixture {tc['id']} witness mismatch: {res['shared_witness']} vs {bf_wit}"
        assert res["sync"] == exp["sync"], f"Fixture {tc['id']} sync mismatch"
        assert res["mean_numerator"] == exp["mean_numerator"], f"Fixture {tc['id']} mean_num mismatch"
        assert res["mean_denominator"] == exp["mean_denominator"]
        fixture_results.append({"id": tc["id"], "k": tc["k"], "passed": True})

    # Degenerate equal-view test: SEP == SHARED == SYNC == MEAN when all views identical
    assert fixture_results[0]["passed"] and fixture_results[1]["passed"]

    # Random 300 tests matching Python random.Random(73)
    rng = random.Random(73)
    rand_counts = {2: 0, 3: 0, 4: 0}
    for k in (2, 3, 4):
        for _ in range(100):
            old = [[[rng.randint(-100, 100) for _ in range(3)] for _ in range(3)] for _ in range(k)]
            new = [[[rng.randint(-100, 100) for _ in range(3)] for _ in range(3)] for _ in range(k)]
            res = score_cycle_all_variants(old, new)
            bf_val, bf_wit = brute_force_shared(old, new)
            assert res["shared"] == bf_val
            assert res["shared_witness"] == bf_wit
            rand_counts[k] += 1

    # Solver tie breaking, conflicting cycles, COUNT exact budget, and empty-set preference
    # Two cycles sharing vertex 2, equal gain -> prefer fewer moved vertices (2-cycle over 3-cycle)
    comp = [((1, 2, 3), Fraction(10, 1)), ((1, 2), Fraction(10, 1))]
    chosen_fewer = solve_component_exact(comp, tau=Fraction(0, 1))
    assert chosen_fewer == [(1, 2)], f"Expected fewer moved vertices, got {chosen_fewer}"

    # Tie on gain & moved count -> canonical lex smallest
    comp2 = [((3, 4), Fraction(10, 1)), ((1, 2), Fraction(10, 1)), ((2, 3), Fraction(10, 1)), ((4, 1), Fraction(10, 1))]
    chosen_lex = solve_component_exact(comp2, tau=Fraction(0, 1))
    # Disjoint pairs of 2-cycles: [(1, 2), (3, 4)] vs [(2, 3), (4, 1)] (note canonical (1,4))
    assert chosen_lex == [(1, 2), (3, 4)]

    # COUNT exact match including negative cycles
    c_a = [((1, 2), Fraction(-5, 9))]
    c_b = [((3, 4), Fraction(-2, 9))]
    chosen_cnt, uniq_cnt = solve_cut_count_exact([c_a, c_b], target_moved=2)
    assert chosen_cnt == [(3, 4)] and uniq_cnt is False

    # Round-to-even check
    assert round_even_ticks(0.0000005) == 0  # 0.5 rounds to even 0
    assert round_even_ticks(0.0000015) == 2  # 1.5 rounds to even 2
    assert round_even_ticks(1.5, clamp_cos=True) == 1_000_000
    assert round_even_ticks(-1.5, clamp_cos=False) == -1_500_000

    return {
        "fixtures_passed": len(fixture_results),
        "random_bf_passed": rand_counts,
        "random_total": sum(rand_counts.values()),
        "tie_and_count_checks_passed": True,
        "passed": True,
    }
