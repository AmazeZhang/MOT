"""Post-hoc arithmetic on S49 Git summaries. CSV to stdout, checks and totals to stderr."""
import csv
from itertools import product
import sys

if __package__:
    from .s49_video_sensitivity import S49, load_counts
else:
    from s49_video_sensitivity import S49, load_counts

ARMS = ("SELF", "MATCH", "JOINT", "ROBUST")


def overlap_bounds(r, j, s, m, symdiff, foreground):
    """Bound |SELF & MATCH| on the same states. JOINT is in ROBUST and MATCH."""
    d, odd = divmod(symdiff, 2)
    if (r != m or odd or not 0 <= j <= r or not 0 <= s <= r
            or not 0 <= d <= min(r - j, foreground - r)):
        raise ValueError("Inconsistent candidate sets")
    return max(0, s - d), min(s, r - d)


def ledger(filename, column, expected):
    out = {}
    with (S49 / filename).open() as stream:
        for row in csv.DictReader(stream):
            key = row[column].removesuffix("_MIX"), row["sequence"]
            if key in out:
                raise ValueError(f"Duplicate {key} in {filename}")
            out[key] = row
    if set(out) != expected:
        raise ValueError(f"Coverage mismatch in {filename}")
    return out


def fallback_limits(rows):
    """Necessary constraints only. No stitched predictions or pooled HOTA."""
    costs = [r["delta_IDSW"] for r in rows]
    wins = [r["delta_HOTA"] > 0 for r in rows]
    outcomes = [(sum(w for w, use in zip(wins, mask) if use),
                 sum(c for c, use in zip(costs, mask) if use))
                for mask in product((False, True), repeat=len(rows))]
    return (len(outcomes), min(c for w, c in outcomes if w >= 5),
            max(w for w, c in outcomes if c <= 0))


def main():
    videos, gt, scores, counts, _ = load_counts()
    expected = set(product(ARMS, videos))
    own = ledger("ownership_by_rollout.csv", "policy", expected)
    common = ledger("common_detection.csv", "condition", expected)
    base = scores["S4_MIX"]
    f0 = base["COMBINED_SEQ"]["IDF1"]
    for arm in ("S4",) + ARMS:
        score = scores[arm + "_MIX"]
        for field in ("FP", "FN", "IDSW", "Frag"):
            if sum(score["per_sequence"][v][field] for v in videos) != score["COMBINED_SEQ"][field]:
                raise ValueError(f"Non-additive {arm} {field}")
        agg = score["COMBINED_SEQ"]
        rate = 1000 * agg["IDSW"] / (sum(gt.values()) - agg["FN"])
        print(arm, "IDSW/1000 CLEAR TP", rate, file=sys.stderr)

    writer = None
    for arm in ARMS:
        rows = []
        key = arm + "_MIX"
        denom = sum(counts[key, seq][1] for seq in videos)
        for seq in videos:
            x = scores[key]["per_sequence"][seq]
            ref = base["per_sequence"][seq]
            i, d = counts[key, seq]
            i0, d0 = counts["S4_MIX", seq]
            a = own[arm, seq]
            r, j, s, m = (int(a[k + "_candidate_pixels"]) for k in ("ROBUST", "JOINT", "SELF", "MATCH"))
            if (r-j, r-s) != (int(a["robust_not_joint"]), int(a["robust_not_self"])):
                raise ValueError(f"Subset counts inconsistent for {arm} {seq}")
            low, high = overlap_bounds(r, j, s, m, int(a["robust_match_symdiff"]), int(a["on_foreground_pixels"]))
            pairs = common[arm, seq]
            if sum(int(pairs[k]) for k in ("corrected", "harmed", "both_correct", "both_wrong")) != int(pairs["eligible_pairs"]):
                raise ValueError(f"Pair count mismatch for {arm} {seq}")
            row = dict(state_policy=arm, sequence=seq, delta_HOTA=x["HOTA"]-ref["HOTA"],
                       delta_IDSW=x["IDSW"]-ref["IDSW"], delta_IDTP=i-i0, delta_predictions=d-d0,
                       numerator_points=200*(i-i0)/denom, denominator_points=-f0*(d-d0)/denom,
                       IDF1_contribution=(200*(i-i0)-f0*(d-d0))/denom,
                       eligible_pairs=int(pairs["eligible_pairs"]), corrected=int(pairs["corrected"]), harmed=int(pairs["harmed"]),
                       R=r, J=j, S=s, M=m, S_and_M_min=low, S_and_M_max=high)
            rows.append(row)
        totals = {k: sum(row[k] for row in rows) for k in list(rows[0])[3:]}
        if abs(totals["IDF1_contribution"] - (scores[key]["COMBINED_SEQ"]["IDF1"] - f0)) > 1e-10:
            raise ValueError(f"IDF1 decomposition failed for {key}")
        print(arm, totals, file=sys.stderr)
        if arm == "SELF":
            print("SELF/S4 combinations, min extra IDSW at >=5 wins, max wins at <=0 extra IDSW",
                  fallback_limits(rows), file=sys.stderr)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
