"""Reconcile archived Git tables and export SELF phase sensitivity. No server access."""
import csv
import json
import sys
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from s49_video_sensitivity import REPORTS, S49, load_counts

ROOT = REPORTS.parent
REPORT = REPORTS / "diagnostics/s49_temporal_audit_v1_20261217"


def read(name, folder=REPORT):
    return json.loads((folder / name).read_text())


def table(name):
    with (REPORT / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def indexed(name, expected):
    rows = table(name)
    by_key = {(r["condition"], r["sequence"]): r for r in rows}
    assert len(rows) == len(by_key) and set(by_key) == expected, name
    return by_key


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable validation")
    for file in read("artifacts.json")["files"]:
        path = REPORT / file["path"]
        assert file["location"] == "git" and path.stat().st_size == file["bytes"]
        assert digest(path) == file["sha256"], path
    manifest = read("run_manifest.json")
    protocol = manifest["protocol"]
    spec = protocol["frozen_design"]
    assert digest(ROOT / protocol["path"]) == protocol["sha256"]
    assert digest(ROOT / protocol["task"]) == protocol["task_sha256"]
    for name, expected in {**spec["locks"], **manifest["code"]["runtime_source_sha256"]}.items():
        assert digest(ROOT / name) == expected, name
    prediction = read("evidence/prediction_input_lock.json")
    boundary = read("evidence/gt_boundary.json")
    assert not prediction["gt_opened"] and prediction["at"] < boundary["at"]
    assert digest(REPORT / "evidence/prediction_input_lock.json") == boundary["prediction_lock_sha256"]
    old = read("historical_input_locks.json", S49)["reference_prediction_hashes"]
    new = read("prediction_lock.json", S49)["inventory"]
    predictions = {(r["condition"], r["sequence"]): r["sha256"] for r in prediction["predictions"]}
    videos, gt, scores, counts, _ = load_counts()
    arms = spec["data"]["conditions"]
    cells = {(a, v) for a in arms for v in videos}
    assert set(predictions) == cells and len(prediction["predictions"]) == len(cells) == 40
    coverage = indexed("coverage", cells)
    data = indexed("counts", cells)
    phases = defaultdict(dict)
    widths = spec["analysis"]["widths"]
    for r in table("phases"):
        a, v, w = r["condition"], r["sequence"], r["width"]
        i = int(r["phase"])
        assert (a, v) in cells and w in ["full", *map(str, widths)]
        assert int(r["frames_covered"]) == spec["data"]["frames"][v]
        assert i not in phases[a, v, w]
        phases[a, v, w][i] = int(r["block_optima_sum"])
    for (a, v), r in data.items():
        path = f"{a}/{v}.txt"
        expected = old[path] if a == "S4_MIX" else new["stage_b/predictions/" + path]["sha256"]
        assert predictions[a, v] == coverage[a, v]["prediction_sha256"] == expected
        assert coverage[a, v]["status"] == r["status"] == "COMPLETED"
        assert int(r["frames"]) == spec["data"]["frames"][v] and float(r["threshold"]) == 0.5
        i, d = counts[a, v]
        assert (int(r["GT"]), int(r["predictions"])) == (gt[v], d - gt[v])
        assert all(int(r[k]) == scores[a]["per_sequence"][v][k] for k in ("FP", "FN", "IDSW"))
        previous = min(gt[v], d - gt[v])
        for w in [*map(str, widths), "full"]:
            values = phases[a, v, w]
            n = 1 if w == "full" else int(w)
            assert set(values) == set(range(n))
            total = sum(values.values())
            assert (total, n) == (int(r[f"B{w}_num"]), int(r[f"B{w}_den"]))
            value = Fraction(total, n)
            assert previous >= value >= i
            previous = value
        assert previous == i

    def change(a, b, v, w):
        # Difference of restrictions from the same grid phase to full-video assignment.
        delta = counts[a, v][0] - counts[b, v][0]
        return [delta + phases[b, v, str(w)][p] - phases[a, v, str(w)][p] for p in range(w)]

    pairs = [(a, "S4_MIX") for a in arms if a != "S4_MIX"] + [("SELF_MIX", "MATCH_MIX")]
    contrasts = table("contrasts")
    assert len(contrasts) == 40
    assert {(r["condition"], r["reference"], r["sequence"]) for r in contrasts} == {
        (a, b, v) for a, b in pairs for v in videos}
    for r in contrasts:
        a, b, v = r["condition"], r["reference"], r["sequence"]
        delta = counts[a, v][0] - counts[b, v][0]
        assert delta == int(r["delta_IDTP"])
        assert int(r["delta_IDSW"]) == int(data[a, v]["IDSW"]) - int(data[b, v]["IDSW"])
        for w in widths:
            assert (sum(change(a, b, v, w)), w) == (int(r[f"across{w}_num"]), int(r[f"across{w}_den"]))
        cap = delta - sum(change(a, b, v, 1))
        assert cap == int(r["capacity_person_frames"])
        assert 32 * (delta - cap) == int(r["within32_num"]) + int(r["across32_num"])
        assert sum(sum(change(a, b, s, 32)) for s in videos if s != v) == int(r["leave_one_across32_num"])
        assert int(r["within32_den"]) == int(r["leave_one_across32_den"]) == 32

    gates = table("gates")
    assert len(gates) == 7
    passed = 0
    writer = None
    for b, gain in spec["decision"]["known_delta_IDTP"].items():
        assert gain == sum(counts["SELF_MIX", v][0] - counts[b, v][0] for v in videos)
        for w in widths:
            series = {v: change("SELF_MIX", b, v, w) for v in videos}
            totals = list(map(sum, zip(*series.values())))
            if w == 32:
                by_video = list(map(sum, series.values()))
                checks = {"cross_window_at_least_half_IDTP_gain": (sum(totals), 32, gain // 2, ">="),
                          "positive_videos": (sum(x > 0 for x in by_video), 1, 4, ">="),
                          "minimum_leave_one_positive": (sum(totals) - max(by_video), 32, 0, ">")}
                for gate, (num, den, cut, op) in checks.items():
                    row, = [r for r in gates if r["reference"] == b and r["gate"] == gate]
                    assert (num, den, cut, op) == (int(row["numerator"]), int(row["denominator"]),
                                                   int(row["threshold"]), row["operator"])
                    ok = num >= den * cut if op == ">=" else num > den * cut
                    assert str(ok) == row["passed"]
                    passed += ok
            for v, values in [*series.items(), ("COMBINED_SEQ", totals)]:
                row = dict(reference=b, sequence=v, width=w, across_mean=sum(values)/w,
                           phase_min=min(values), phase_max=max(values),
                           positive_phases=sum(x > 0 for x in values), tied_phases=values.count(0))
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
    overall, = [r for r in gates if r["reference"] == "BOTH"]
    assert passed == int(overall["numerator"]) == 5
    assert manifest["decision"] == overall["decision"] == "ARCHIVE_STOP"


if __name__ == "__main__":
    main()
