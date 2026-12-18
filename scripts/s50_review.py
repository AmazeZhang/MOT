"""Read-only research review of the S50 Git bundle. Print paired differences as CSV."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "manifests/protocols/s50_source_v1_20261218.yaml"
SPEC = yaml.safe_load(PROTOCOL.read_text())
REPORT = ROOT / SPEC["paths"]["report"]
MODEL = SPEC["model"]
VIDEO = SPEC["data"]["dev"]
METRICS = "HOTA DetA AssA IDF1 MOTA IDSW FP FN Frag".split()


def read(name):
    return json.loads((REPORT / (name + ".json")).read_text())


def rows(name):
    with (REPORT / (name + ".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def check_sources():
    for base, records in [(REPORT, read("artifacts")["files"]),
                          (ROOT, read("evidence/execution_source_lock")["source_files"])]:
        for file, receipt in records.items():
            content = (base / file).read_bytes()
            assert len(content) == receipt["bytes"] and hashlib.sha256(content).hexdigest() == receipt["sha256"], file
    inputs = read("evidence/input_lock")
    assert hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() == inputs["protocol_sha256"]
    assert inputs["detector_sha256"] == SPEC["data"]["detector_sha256"]
    assert inputs["train_gt_opened"] == 32 and inputs["dev_gt_opened"] == 0
    lock = read("evidence/blind_lock")
    boundary = read("evidence/gt_boundary")
    assert boundary["blind_lock_sha256"] == hashlib.sha256((REPORT/"evidence/blind_lock.json").read_bytes()).hexdigest()
    assert lock["at"] < boundary["at"] < read("evidence/scores")["at"]
    assert len(lock["files"]) == boundary["files_rehashed"] == 151 and not lock["gt_opened"]
    coverage = rows("evidence/coverage")
    assert len(coverage) == 64 and sum(int(r["prediction_rows"]) for r in coverage) == 615660
    assert {(r["arm"], r["sequence"]) for r in coverage} == set(itertools.product(MODEL["evaluate"], VIDEO))
    for r in coverage:
        assert r["seed"] == "73" and r["status"] == "COMPLETED"
        assert int(r["executed_frames"]) == int(r["planned_frames"]) == VIDEO[r["sequence"]]


def check_training():
    init = read("evidence/initialization")
    for group, n in [("b2_digests", 6), ("head_digests", 5)]:
        assert len(init[group]) == n and len(set(init[group].values())) == 1
    fits = rows("evidence/fit")
    weights = {r["arm"]: r["checkpoint_sha256"] for r in fits}
    assert len(fits) == 6 and set(weights) == set(MODEL["train"])
    for r in fits:
        assert r["status"] == "COMPLETED" and r["reload_exact"] == "True"
        assert [int(r[k]) for k in ("fit_items","epochs","steps","samples")] == [16681,6,33366,100086]
        assert int(r["parameters_with_changed_values"]) == int(r["parameters"]) == init["parameters"][r["arm"]]
        assert weights[r["arm"]] == read("evidence/fit_lock")["files"][f'stage_b/fits/{r["arm"]}/final.pt']["sha256"]
    curves = rows("learning_curves")
    assert len(curves) == 36
    for epoch in range(1, 7):
        batch = [r for r in curves if int(r["epoch"]) == epoch]
        assert {r["arm"] for r in batch} == set(weights)
        assert all(r["seed"] == "73" and int(r["cumulative_steps"]) == epoch*5561 for r in batch)
        for k in ("raw_sample_stream_sha256", "augmentation_rng_before_sha256", "augmentation_rng_after_sha256"):
            assert len({r[k] for r in batch}) == 1
        aux = [r for r in batch if r["arm"] in ("POOL", "BAG", "LOCAL", "FULL")]
        assert len({r["auxiliary_stream_sha256"] for r in aux}) == 1 and all(r["auxiliary_stream_sha256"] for r in aux)
    return weights


def check_calibration(weights):
    trials = rows("evidence/calibration")
    axes = ("appearance", "high", "low")
    expected = {t for t in itertools.product(*(SPEC["calibration"]["grid"][k] for k in axes)) if t[2] <= t[1]}
    chosen = {}
    assert len(trials) == 189
    for arm in MODEL["calibrate"]:
        scores = {}
        for r in trials:
            if r["arm"] != arm:
                continue
            w, h, l = (float(r[k]) for k in axes)
            gt, pred, tp, sw = (int(r[k]) for k in ("gt", "pred", "idtp_proxy", "switches_proxy"))
            proxy = 200*tp/max(1,gt+pred)
            obj = proxy - 0.15*sw - 5*max(0,pred-gt)/max(1,gt)
            assert int(r["frames"]) == 512 and proxy == float(r["matched_IDF1_proxy"]) and obj == float(r["objective"])
            scores[w,h,l] = (-obj, sw, -h, -l, w)
        assert set(scores) == expected
        chosen[arm] = min(scores, key=scores.get)
        assert [tuple(float(r[k]) for k in axes) for r in trials if r["arm"] == arm and r["selected"] == "True"] == [chosen[arm]]
    for arm in MODEL["evaluate"]:
        source = "FULL" if arm == "FULL_OFF" else arm
        config = dict(arm=arm, parameters=chosen[source], checkpoint_sha256=weights[MODEL["reuse"].get(arm, arm)],
                      STRICT_HIGH_EMIT=True, disabled_source=arm == "FULL_OFF", seed=73, calibration_source=source, gt_read=False)
        raw = (json.dumps(config, indent=2) + "\n").encode()
        assert hashlib.sha256(raw).hexdigest() == read("evidence/blind_lock")["files"][f"stage_c/rollouts/{arm}/config.json"]["sha256"], arm


def check_scores():
    raw = read("evidence/scores")["scores"]
    data = {}
    for name, seqs in [("aggregate_metrics", {"COMBINED_SEQ": sum(VIDEO.values())}), ("per_sequence_metrics", VIDEO)]:
        table = rows(name)
        assert len(table) == len(seqs)*8
        for r in table:
            a, s = r["condition"], r["sequence"]
            assert a in MODEL["evaluate"] and (a,s) not in data and int(r["num_frames"]) == seqs[s]
            assert r["status"] == "COMPLETED" and r["scope_id"] == "motion_dev8" and r["seed"] == "73"
            source = raw[a][s] if s == "COMBINED_SEQ" else raw[a]["per_sequence"][s]
            assert all(float(r[k]) == source[k] for k in METRICS)
            data[a,s] = source
    overall = {a:data[a,"COMBINED_SEQ"] for a in MODEL["evaluate"]}
    ref = max(("B2", "HYBRID"), key=lambda a: overall[a]["HOTA"])
    thresholds = {"HOTA":max(57.572,overall[ref]["HOTA"])+.75, "AssA":1., "IDF1":0., "DetA":-.5}
    plan = {("system",a,ref,k):v for a in MODEL["train"][1:] for k,v in thresholds.items()}
    plan.update({("paired","FULL",a,k):v for a in MODEL["train"][1:-1] for k,v in [("HOTA",.30),("AssA",.40)]})
    for r in rows("evidence/gates"):
        g,a,b,k = (r[key] for key in ("group","arm","reference","metric"))
        threshold = plan.pop((g,a,b,k))
        diff = overall[a][k] - overall[b][k]
        value = overall[a][k] if (g,k) == ("system","HOTA") else diff
        assert diff == float(r["delta"]) and threshold == float(r["threshold"])
        assert value == float(r["measured_for_gate"]) and r["passed"] == str(value >= threshold)
    assert not plan
    return data


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable verification")
    check_sources()
    check_calibration(check_training())
    data = check_scores()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["arm","reference","sequence", *["delta_"+k for k in METRICS]])
    for a,b in [("FULL","FULL_OFF"),("FULL","LOCAL"),("FULL","B2"),("FULL","HYBRID"),
                ("FULL_OFF","B2"),("HYBRID","B2")]:
        for s in ["COMBINED_SEQ", *VIDEO]:
            out.writerow([a,b,s,*(data[a,s][k]-data[b,s][k] for k in METRICS)])


if __name__ == "__main__":
    main()
