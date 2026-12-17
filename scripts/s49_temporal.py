"""Read-only S49 diagnostics. No tracking, data loading, or evaluation entry point."""
import csv
import sys
from fractions import Fraction
from collections import Counter

if __package__:
    from .s49_video_sensitivity import load_counts
else:
    from s49_video_sensitivity import load_counts


def gap_bounds(gt, pred, clear_tp, idtp):
    """Bounds on relaxed per-frame capacity minus strict global identity matches."""
    if not 0 <= min(clear_tp, idtp) <= max(clear_tp, idtp) <= min(gt, pred):
        raise ValueError("Counts incompatible with one-to-one matching")
    return max(clear_tp - idtp, 0), min(gt, pred) - idtp


def temporal_counts(frames, solve, widths=(1, 8, 32, 128)):
    """Input contains every frame, each a set of eligible (GT, pred) edges.

    solve(counter) returns the integer weight of a maximum-weight one-to-one
    matching, with unmatched vertices allowed. Edges use video-global IDs.
    Each grid offset contributes once, including clipped boundary windows.
    """
    if not frames or any(w < 1 for w in widths):
        raise ValueError("Need nonempty video and positive widths")
    out = {"full": solve(Counter(e for frame in frames for e in frame))}
    for w in widths:
        mass = 0
        for offset in range(w):
            for start in range(-offset, len(frames), w):
                edges = Counter(e for frame in frames[max(start, 0):start+w] for e in frame)
                if edges:
                    mass += solve(edges)
        out[w] = Fraction(mass, w)
    return out


def decomposition(ref, arm, width=32):
    """Signed gains in person-frames. Positive means favorable to arm."""
    capacity = arm[1] - ref[1]
    short = (ref[1]-ref[width]) - (arm[1]-arm[width])
    across = (ref[width]-ref["full"]) - (arm[width]-arm["full"])
    return capacity, short, across


def main():
    videos, gt, scores, counts, _ = load_counts()
    writer = None
    for video in videos:
        intervals = {}
        for name in ("S4", "SELF", "MATCH", "JOINT", "ROBUST"):
            key = name + "_MIX"
            x = scores[key]["per_sequence"][video]
            i, d = counts[key, video]
            p = d - gt[video]
            tp = gt[video] - x["FN"]
            lo, hi = gap_bounds(gt[video], p, tp, i)
            intervals[name] = lo, hi
            a, b = intervals["S4"]
            row = dict(sequence=video, policy=name, gt=gt[video], predictions=p,
                       CLEAR_TP=tp, IDTP=i, IDSW=x["IDSW"], gap_min=lo, gap_max=hi,
                       gain_vs_S4_min=a-hi if name != "S4" else 0,
                       gain_vs_S4_max=b-lo if name != "S4" else 0)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
