"""S53 v1 reference math. No tracker, data, Torch or device side effects."""
from collections import Counter
from hashlib import sha256
from itertools import product
from math import isfinite

POLICIES = ("HYBRID", "PLAIN")
CONTROLS = ("MOTION10", "APPEARANCE01", "KEEP00", "CONF", "SHORT", "ADD")
ARMS = ("BASE11", *CONTROLS, "FULL")
ACTIONS = ("11", "10", "01", "00")
FEATURES = ("confidence", "quality", "low_score", "iou", "center_distance",
            "log_area_ratio", "cos_current_history", "cos_current_anchor",
            "cos_history_anchor", "age", "other_iou", "other_history_cos")
METRICS = ("HOTA", "AssA", "DetA", "IDF1", "MOTA", "IDSW", "FP", "FN", "Frag", "AssPr", "AssRe")
FLOOR = 59.19029116630554


def matrix():
    for arm, policy in product(ARMS, POLICIES):
        yield arm, policy, "AUTO"
        if arm != "BASE11":
            yield arm, policy, "FIXED"


def select_events(sequence, end_frame, events):
    """Input contains all (frame, zero-based frame-local detection row) triggers."""
    events = list(events)
    if len(events) != len(set(events)):
        raise ValueError("duplicate trigger")
    if any(t < 1 or t > end_frame or i < 0 for t, i in events):
        raise ValueError("invalid trigger")
    def order(e):
        return sha256(f"73:{sequence}:{e[0]}:{e[1]}".encode("ascii")).digest(), e
    eligible = (e for e in events if 33 <= e[0] <= end_frame - 32)
    return sorted(sorted(eligible, key=order)[:128])


def pair_f1(past, future):
    """Rows are (GT or None, emitted track ID or None), one per endpoint.

    Past has only emissions. Future includes un-emitted high detections.
    Missing IDs are never equivalent. Counts include bystanders.
    """
    def counts(rows, require_emission):
        g, p, joint = Counter(), Counter(), Counter()
        for gt, tid in rows:
            if require_emission and tid is None:
                raise ValueError("past endpoint without emission")
            if gt is not None:
                g[gt] += 1
            if tid is not None:
                p[tid] += 1
                if gt is not None:
                    joint[gt, tid] += 1
        return g, p, joint
    true, pred, tp = (sum(n * b[k] for k, n in a.items()) for a, b in
                      zip(counts(past, True), counts(future, False)))
    return dict(tp=tp, fp=pred-tp, fn=true-tp, u=2*tp/(true+pred) if true+pred else 0.0)


def action(delta):
    """Unrounded 100-point gains in order 10, 01, 00. Stable ties."""
    if len(delta) != 3 or not all(isfinite(x) for x in delta):
        raise ValueError("invalid gain")
    values = [0., *delta]
    return ACTIONS[values.index(max(values))]


def evaluate(scores):
    """Official overall points and integer counts keyed by matrix(), after coverage QA."""
    if set(scores) != set(matrix()):
        raise ValueError("wrong condition coverage")
    for key, row in scores.items():
        for m in METRICS:
            x = row.get(m)
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not isfinite(x):
                raise ValueError((key, m, x))
            if m in ("FP", "FN", "Frag", "IDSW"):
                if x < 0 or int(x) != x:
                    raise ValueError((key, m, x))
            elif x > 100 or (m != "MOTA" and x < 0):
                raise ValueError((key, m, x))
    policy = max(POLICIES, key=lambda p: scores["BASE11", p, "AUTO"]["HOTA"])
    simple = max(CONTROLS, key=lambda a: scores[a, "HYBRID", "AUTO"]["HOTA"])
    ref = scores["BASE11", policy, "AUTO"]
    rival = scores[simple, "HYBRID", "AUTO"]
    main = scores["FULL", "HYBRID", "AUTO"]
    fixed = scores["FULL", "HYBRID", "FIXED"]
    base = scores["BASE11", "HYBRID", "AUTO"]
    gates = {}
    def check(name, value, limit, strict=False):
        gates[name] = dict(value=value, threshold=limit, op=">" if strict else ">=",
                           passed=value > limit if strict else value >= limit)
    check("system_HOTA", main["HOTA"], max(FLOOR, ref["HOTA"]) + .75)
    for m, limit in (("AssA", 1.), ("AssPr", 0.), ("IDF1", 0.), ("DetA", -.5)):
        check("system_d"+m, main[m]-ref[m], limit)
    check("method_dHOTA", main["HOTA"]-rival["HOTA"], .30)
    check("method_dAssA", main["AssA"]-rival["AssA"], 0., True)
    for m in ("HOTA", "AssA"):
        check("method_fixed_d"+m, fixed[m]-base[m], 0., True)
    return dict(reference_policy=policy, strongest_control=simple, gates=gates,
                passed=all(v["passed"] for v in gates.values()))
