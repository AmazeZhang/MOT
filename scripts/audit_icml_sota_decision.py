"""Descriptive S37 comparison from saved CSVs only. No tracker or GT access."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213"
FILES = {x["path"]: x for x in json.loads((BUNDLE / "artifacts.json").read_text())["files"]}
SEEDS = (13, 37, 73)
METRICS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW")
COMBINED = "COMBINED_SEQ"


def read(name):
    raw = (BUNDLE / name).read_bytes()
    for source in (raw, raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")):
        if (len(source) == FILES[name]["bytes"]
                and hashlib.sha256(source).hexdigest() == FILES[name]["sha256"]):
            break
    else:
        raise ValueError(name)
    return list(csv.DictReader(raw.decode().splitlines()))


def review(prefix, summary, scope, summary_scope, count, frames, ref):
    rows = {}
    names = {}
    for part in ("aggregate", "per_sequence"):
        for x in read(prefix + "_" + part + ".csv"):
            if x["scope_id"] != scope or x["seed"] == "0":
                continue
            arm = int(x["condition"].removeprefix("SP_A").removeprefix("A")[0])
            assert names.setdefault(arm, x["condition"]) == x["condition"]
            key = arm, int(x["seed"]), x["sequence"]
            assert (key[-1] == COMBINED) == (part == "aggregate")
            assert key not in rows and x["status"] == "COMPLETED"
            rows[key] = x
    videos = sorted({key[-1] for key in rows} - {COMBINED})
    assert len(videos) == count and len(rows) == 12 * (count + 1)
    for arm in range(2, 6):
        for seed in SEEDS:
            overall = rows[arm, seed, COMBINED]
            for field in ("num_frames", "IDSW", "FP", "FN"):
                assert sum(int(rows[arm, seed, v][field]) for v in videos) == int(overall[field])
            assert int(overall["num_frames"]) == frames
            assert all(rows[arm, seed, v]["num_frames"] == rows[2, 13, v]["num_frames"]
                       for v in videos)

    def avg(arm, video=COMBINED, metric="HOTA"):
        return mean(float(rows[arm, s, video][metric]) for s in SEEDS)

    summaries = [x for x in read(summary) if x["scope_id"] == summary_scope]
    for arm in range(2, 6):
        match, = [x for x in summaries if x["condition"] == names[arm]]
        for m in METRICS:
            assert abs(float(match[m + "_mean"]) - avg(arm, metric=m)) < 1e-9
    print(scope, len(rows), "verified rows")
    for a, b in ((3, 2), (4, 3), (5, 3)):
        diffs = [avg(a, v) - avg(b, v) for v in videos]
        print(f"A{a}-A{b}", {m: round(avg(a, metric=m)-avg(b, metric=m), 6) for m in METRICS},
              "win/tie/loss", sum(x > 1e-6 for x in diffs), sum(abs(x) <= 1e-6 for x in diffs),
              sum(x < -1e-6 for x in diffs), "median", round(median(diffs), 6))
    for start in (3, 2):
        # One choice per video after averaging seeds. No official pooled metric is inferred.
        gains = {v: max(avg(a, v) for a in range(start, 6)) - avg(ref, v) for v in videos}
        largest = max(gains, key=gains.get)
        print(f"A{start}..A5 vs A{ref}", "macro gain", mean(gains.values()), "largest", largest,
              gains[largest], "excluding largest", mean(x for v, x in gains.items() if v != largest))
    for v in sorted(videos, key=lambda v: avg(ref, v, "AssA"))[:5]:
        print(v, "DetA, AssA, delta AssA vs A2", avg(ref, v, "DetA"), avg(ref, v, "AssA"),
              avg(ref, v, "AssA") - avg(2, v, "AssA"))


if __name__ == "__main__":
    review("yolox_val25_3seed", "yolox_val25_3seed_summary.csv",
           "val25_unseen", "val25_unseen", 25, 25508, 3)
    review("sportsmot_val45", "sportsmot_val45_seed_summary.csv",
           "sportsmot_val45", "overall", 45, 26970, 4)
    for target in (74.8, 75.8, 76.1, 76.5):
        print("target", target, "AssA needed if DetA=83.6", target**2/83.6,
              "DetA needed if AssA=64.7", target**2/64.7)
