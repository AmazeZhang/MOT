"""Read-only S40 evidence extraction. No tracker, GT, GPU or evaluator access."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

S40 = "s40_m3_output_controls_v1_20261215"
BUNDLE = Path(__file__).resolve().parents[1] / "reports" / "diagnostics" / S40
ARMS = ("A0", "A1", "SCALE", "MIX", "LIN22", "NO_CONTEXT", "M3")
SEQS = tuple(f"dancetrack{i:04d}" for i in (12, 20, 24, 33, 37, 44, 53, 86))
FIELDS = ("idsw", "after_gap", "high_overlap_iou030")
METRICS = "HOTA DetA AssA IDF1 MOTA IDSW FP FN Frag".split()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def load_source(path, record, csv_file=False):
    blob = path.read_bytes()
    candidates = [blob]
    if csv_file:
        candidates.append(blob.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    require(any(len(b) == record["bytes"] and digest(b) == record["sha256"]
                for b in candidates), f"size/hash mismatch: {path.name}")
    return blob.decode("utf-8")


def extract(root, records):
    raw = {}
    for key in ("score_summary", "fit_summary", "lock_summary", "reconciliation_id_maps"):
        rec = records[key]
        raw[key] = json.loads(load_source(root / Path(rec["path"]).name, rec))
    score = raw["score_summary"]
    fit = raw["fit_summary"]
    require(fit["prediction_key_score_order_parity"] is True, "no order parity")
    require(score["strongest_simple_control"] == "MIX", "wrong comparison")
    for name, seqs in (("aggregate_metrics", ("COMBINED_SEQ",)),
                       ("per_sequence_metrics", SEQS)):
        src = load_source(BUNDLE / (name + ".csv"), records[name], True)
        rows = list(csv.DictReader(src.splitlines()))
        expected = {(a, q) for a in ARMS for q in seqs}
        require(len(rows) == len(expected) and
                {(r["condition"], r["sequence"]) for r in rows} == expected, name)
        for row in rows:
            arm, seq = row["condition"], row["sequence"]
            block = score["scores"][arm]
            m = block[seq] if seq == "COMBINED_SEQ" else block["per_sequence"][seq]
            require(row["status"] == "COMPLETED" and
                    all(float(row[k]) == float(m[k]) for k in METRICS), (arm, seq))
    output = {"source": S40, "summary_sha256": records["score_summary"]["sha256"],
              "clear": {}, "predictions": {}, "totals": {}}
    for arm in ARMS:
        group = score["clear_overlap"][arm]
        require(set(group) == set(SEQS), arm)
        output["clear"][arm] = {}
        output["predictions"][arm] = {}
        for seq in SEQS:
            counts = {k: group[seq][k] for k in FIELDS}
            n = counts["idsw"]
            require(all(type(v) is int and 0 <= v <= n for v in counts.values())
                    and n == score["scores"][arm]["per_sequence"][seq]["IDSW"],
                    (arm, seq, "counts"))
            counts["consecutive"] = n - counts["after_gap"]
            output["clear"][arm][seq] = counts
            path = root / "predictions" / arm / (seq + ".txt")
            expected = fit["locked_prediction_sha256"][arm][seq]
            actual = digest(path.read_bytes()) if path.is_file() else None
            output["predictions"][arm][seq] = {
                "expected": expected, "actual": actual,
                "status": "MISSING" if actual is None else
                ("OK" if actual == expected else "MISMATCH")}
        totals = {k: sum(x[k] for x in output["clear"][arm].values())
                  for k in (*FIELDS, "consecutive")}
        require(totals["idsw"] == score["scores"][arm]["COMBINED_SEQ"]["IDSW"],
                (arm, "aggregate"))
        output["totals"][arm] = totals
    output["all_predictions_verified"] = all(
        x["status"] == "OK" for grp in output["predictions"].values() for x in grp.values())
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("/media/imc/data/mot-data/runs") / S40)
    p.add_argument("--out", type=Path, required=True, help="New JSON, never overwrite")
    args = p.parse_args()
    records = {r["artifact_id"]: r for r in json.loads(
        (BUNDLE / "artifacts.json").read_text())["files"]}
    result = extract(args.run, records)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    if not result["all_predictions_verified"]:
        raise SystemExit("CLEAR summary saved. Prediction integrity incomplete. STOP.")


if __name__ == "__main__":
    main()
