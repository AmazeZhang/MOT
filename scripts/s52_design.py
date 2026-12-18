"""CPU-only S52 matrix and decision rules. All metrics use official 0-100 points."""
from itertools import product
from math import isfinite
from statistics import mean

DEV = ("BASE", "K_OUT", "V_OUT", "KV_OUT", "V_ROT", "V_HALF")
BRIDGE = ("BASE", "K0")
EXTRA = ("V_OUT", "K_OUT", "KV_OUT", "V_ROT")
POLICIES = ("PLAIN", "HYBRID")
SEEDS = (13, 37, 73)
METRICS = ("HOTA", "AssA", "IDF1", "DetA", "IDSW", "MOTA", "FP", "FN", "Frag")


def matrix(stage):
    """One key per closed loop, including locked calibration and every seed."""
    if stage not in ("dev8", "bridge", "confirm"):
        raise ValueError(stage)
    arms = {"dev8": DEV, "bridge": BRIDGE, "confirm": EXTRA}[stage]
    fixed = set(DEV[1:]) if stage == "dev8" else {"K0", "V_OUT"}
    for seed, arm, policy in product((73,) if stage == "dev8" else SEEDS, arms, POLICIES):
        yield (seed, arm, policy, "AUTO")
        if arm in fixed:
            yield (seed, arm, policy, "FIXED")


def evaluate(stage, scores):
    """Input is keyed like matrix(). 'confirm' needs both bridge and confirm rows.

    Missing, unexpected or invalid rows raise, never return a scientific rejection.
    Run bridge separately even if confirm rows are missing.
    """
    required = set(matrix(stage))
    if stage == "confirm":
        required.update(matrix("bridge"))
    if set(scores) != required:
        raise ValueError("wrong coverage: " + str(set(scores) ^ required))
    for key, row in scores.items():
        for m in METRICS:
            v = row[m]
            if not isinstance(v, (float, int)) or not isfinite(v):
                raise ValueError((key, m, v))
            if m in {"FP", "FN", "Frag", "IDSW"}:
                if v < 0 or int(v) != v:
                    raise ValueError((key, m, v))
            elif v > 100 or (m != "MOTA" and v < 0):
                raise ValueError((key, m, v))
    seeds = (73,) if stage == "dev8" else SEEDS
    gates = {}

    def series(arm, policy="HYBRID", calibration="AUTO"):
        return [scores[s, arm, policy, calibration] for s in seeds]

    def avg(rows, metric):
        return mean(row[metric] for row in rows)

    def diff(left, right, metric):
        return mean(x[metric] - y[metric] for x, y in zip(left, right))

    def positive_pairs(left, right):
        return sum(x["HOTA"] > y["HOTA"] and x["AssA"] > y["AssA"] for x, y in zip(left, right))

    def gate(name, value, limit, strict=False):
        gates[name] = dict(value=value, threshold=limit, op=">" if strict else ">=",
                           passed=value > limit if strict else value >= limit)

    if stage == "bridge":
        for policy in POLICIES:
            a, b, locked = series("BASE", policy), series("K0", policy), series("K0", policy, "FIXED")
            gate(policy + "_HOTA", diff(a, b, "HOTA"), .5)
            gate(policy + "_AssA", diff(a, b, "AssA"), .8)
            gate(policy + "_joint", positive_pairs(a, b), 2)
            for m in ("HOTA", "AssA"):
                gate(policy + "_fixed_" + m, diff(a, locked, m), 0, True)
        return {p: all(row["passed"] for k, row in gates.items() if k.startswith(p))
                for p in POLICIES}, gates

    # Reference is one policy over the full seed block. No per-seed oracle.
    ref = max(("HYBRID", "PLAIN"), key=lambda p: avg(series("BASE", p), "HOTA"))
    a, b = series("V_OUT"), series("BASE", ref)
    if stage == "dev8":
        gate("system_HOTA", avg(a, "HOTA"), max(57.572, avg(b, "HOTA")) + .75)
    else:
        gate("system_dHOTA", diff(a, b, "HOTA"), .75)
        gate("system_joint", positive_pairs(a, b), 2)
    for m, limit in (("AssA", 1.), ("IDF1", 0.), ("DetA", -.50)):
        gate("system_d" + m, diff(a, b, m), limit)
    gate("system_IDSW_saved", diff(b, a, "IDSW"), 0)
    for arm in ("K_OUT", "KV_OUT", "V_ROT"):
        gate("mechanism_" + arm + "_HOTA", diff(a, series(arm), "HOTA"), .30)
        gate("mechanism_" + arm + "_AssA", diff(a, series(arm), "AssA"), 0, True)
    for m in ("HOTA", "AssA"):
        gate("mechanism_fixed_" + m, diff(series("V_OUT", "HYBRID", "FIXED"), series("BASE"), m), 0, True)
    passed = all(row["passed"] for row in gates.values())
    return dict(reference=ref, passed=passed), gates
