"""Small CPU specification for S49. Not a tracking or GPU entry point.

Each row is one pixel. Columns follow the unchanged list of memory writers.
A column's two logits are from the same state, with and without extra anchors.
"""
from math import isfinite

POLICIES = ("ROBUST", "JOINT", "SELF", "MATCH")


def owner(values):
    """Index of first maximum if positive, otherwise background."""
    if not values:
        return None
    best = max(range(len(values)), key=values.__getitem__)
    return best if values[best] > 0 else None


def pixel(on, off):
    """Return ON owner, JOINT, SELF, ROBUST flags for removal and ON margin."""
    if len(on) != len(off) or not all(isfinite(x) for v in (on, off) for x in v):
        raise ValueError("two finite logits per writer required")
    i = owner(on)
    if i is None:
        return None, False, False, False, 0.0
    others = [x for j, x in enumerate(on) if j != i]
    margin = on[i] - max([0.0] + others)
    low = min(on[i], off[i])
    # Independent choices: make i weakest, every challenger strongest.
    worst = [low if j == i else max(a, b) for j, (a, b) in enumerate(zip(on, off))]
    self_only = [off[i] if j == i else a for j, a in enumerate(on)]
    return i, owner(off) != i, owner(self_only) != i, owner(worst) != i, margin


def deletions(on_rows, off_rows):
    """Return sets of (pixel index, writer index) to clamp AFTER normal exclusivity."""
    if len(on_rows) != len(off_rows):
        raise ValueError("inconsistent pixel count")
    out = {p: set() for p in POLICIES}
    candidates = {}
    counts = {}
    for p, (on, off) in enumerate(zip(on_rows, off_rows)):
        if len(on) != len(on_rows[0]):
            raise ValueError("inconsistent writer count")
        i, joint, own, robust, margin = pixel(on, off)
        if i is None:
            continue
        if joint:
            out["JOINT"].add((p, i))
        else:
            candidates.setdefault(i, []).append((margin, p))
        if own:
            out["SELF"].add((p, i))
        if robust:
            out["ROBUST"].add((p, i))
            if not joint:
                counts[i] = counts.get(i, 0) + 1
    out["MATCH"].update(out["JOINT"])
    for i, n in counts.items():
        for _, p in sorted(candidates[i])[:n]:
            out["MATCH"].add((p, i))
    return out
