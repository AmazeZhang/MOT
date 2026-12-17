"""Reconstruct leave-one-video-out IDF1 from Git results. CSV to stdout, no tracking."""
import csv
import json
import sys
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[1] / "reports"
S49 = REPORTS / "feasibility/s49_ownership_v1_20261217/evidence"
S48 = REPORTS / "diagnostics/s48_identity_diagnostics_b_completion_20261217/evidence"


def pooled(counts, videos, arm, omit=None):
    num, den = map(sum, zip(*(counts[arm, seq] for seq in videos if seq != omit)))
    return 200 * num / den


def load_counts():
    raw = json.loads((S49 / "scores.json").read_text())
    scores = {**raw["scores"], **json.loads((S49 / "reference_scores.json").read_text())}
    videos = raw["seqs"]
    with (S48 / "residual_counts.csv").open() as stream:
        gt = {x["sequence"]: int(x["denominator"]) for x in csv.DictReader(stream)
              if x["event_type"] == "detector_miss" and x["arm"] == "S0"}
    with (S49 / "ownership_by_rollout.csv").open() as stream:
        first = {(x["policy"] + "_MIX", x["sequence"]): int(x["first_assignment_divergence"])
                 for x in csv.DictReader(stream)}
    if set(gt) != set(videos) or len(videos) != 8 or sum(gt.values()) != 81099:
        raise ValueError("S48 and S49 coverage mismatch")

    counts = {}
    for arm, score in scores.items():
        for seq in videos:
            x = score["per_sequence"][seq]
            denom = 2 * gt[seq] - x["FN"] + x["FP"]
            idtp = x["IDF1"] * denom / 200
            mota = 100 * (1 - (x["FN"] + x["FP"] + x["IDSW"]) / gt[seq])
            if abs(mota - x["MOTA"]) > 1e-8 or abs(idtp - round(idtp)) > 1e-7:
                raise ValueError(f"Count reconstruction failed for {arm}/{seq}")
            counts[arm, seq] = round(idtp), denom

    for arm, score in scores.items():
        if abs(pooled(counts, videos, arm) - score["COMBINED_SEQ"]["IDF1"]) > 1e-10:
            raise ValueError(f"Combined IDF1 mismatch for {arm}")

    return videos, gt, scores, counts, first


def main():
    videos, gt, scores, counts, first = load_counts()

    def excluding(arm, seq):
        return pooled(counts, videos, arm, seq)

    writer = None
    for seq in videos:
        row = {"sequence": seq, "gt_person_frames": gt[seq]}
        base = scores["S4_MIX"]["per_sequence"][seq]
        for arm in ("ROBUST_MIX", "JOINT_MIX", "SELF_MIX", "MATCH_MIX", "S4_MIX"):
            row[arm + "_IDTP"], row[arm + "_IDF1_denominator"] = counts[arm, seq]
            if arm == "S4_MIX":
                continue
            x = scores[arm]["per_sequence"][seq]
            for key in ("HOTA", "AssA", "IDF1", "IDSW"):
                row[arm + "_minus_S4_" + key] = x[key] - base[key]
            row[arm + "_minus_S4_IDF1_excluding_sequence"] = excluding(arm, seq) - excluding("S4_MIX", seq)
            row[arm + "_first_assignment_divergence"] = first[arm, seq]
        row["SELF_minus_MATCH_IDF1_excluding_sequence"] = excluding("SELF_MIX", seq) - excluding("MATCH_MIX", seq)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
