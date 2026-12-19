"""Read-only CPU verification of S53 design, dependencies and planned coverage."""
from __future__ import annotations

import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import yaml

if __package__:
    from . import s52_v11_check_handoff as parent, s53_design as design
else:
    import s52_v11_check_handoff as parent
    import s53_design as design

ROOT = Path(__file__).resolve().parents[1]
ID = "s53_state_update_v1_20261219"
PROTOCOL = ROOT / "manifests/protocols" / (ID + ".yaml")


def check():
    def require(value, why):
        if not value:
            raise ValueError(why)

    prev = parent.check()
    raw = PROTOCOL.read_bytes()
    spec = yaml.safe_load(raw)
    require(spec["protocol_id"] == ID and spec["version"] == "1.0", "wrong protocol")
    require(prev["protocol_sha256"] == spec["parent_sha256"], "wrong parent")
    locks = spec["locks"]
    needed = {spec["task"], "scripts/s53_design.py", "scripts/s53_student.py",
              "scripts/s53_check_handoff.py", "tests/test_s53_design.py"}
    require(needed <= set(locks) and len(locks) == spec["lock_count"], "incomplete locks")
    for file, digest in locks.items():
        require(sha256((ROOT / file).read_bytes()).hexdigest() == digest, file)
    p = yaml.safe_load((ROOT / spec["parent_design"]).read_text())
    data = spec["data"]
    inv = json.loads((ROOT / p["data"]["inventory"]).read_text())["train"]
    split = yaml.safe_load((ROOT / p["data"]["split"]).read_text())
    tails = p["data"]["dev_training_tails"]
    end = {s: tails[s][0]-1 if s in tails else inv[s]["frames"]
           for s in split["motion_train"]["sequences"]}
    require(data["train_end"] == end and sum(end.values()) == 33719, "train prefixes")
    require(data["tails"] == tails and sum(j-i+1 for i,j in tails.values()) == 512, "tails")
    require(data["dev_end"] == p["data"]["dev_frames"], "dev8")
    require(spec["safety"]["allowed"] == p["safety"]["allowed"] and
            spec["safety"]["forbidden"] == [0, 5], "GPU policy")
    evidence = ROOT / data["parent_report"] / "evidence"
    def table(name):
        with (evidence / name).open(newline="") as f:
            return list(csv.DictReader(f))
    base = [x for x in table("fit_summary.csv") if x["scope"] == "D" and x["arm"] == "BASE"]
    require(len(base) == 1 and base[0]["seed"] == "73" and base[0]["epochs"] == "6" and
            base[0]["checkpoint_sha256"] == data["checkpoint_sha256"], "D checkpoint")
    chosen = {x["policy"]: [float(x[m]) for m in ("appearance","high","low")]
              for x in table("calibration.csv") if x["scope"] == "D" and x["arm"] == "BASE"
              and x["selected"] == "True" and x["seed"] == "73"}
    require(chosen == spec["calibration"]["base"], "parent thresholds")
    require(spec["calibration"]["grid"] == p["calibration"]["grid"], "parent grid")
    grid = spec["calibration"]["grid"]
    points = sum(l <= h for _,h,l in product(grid["appearance"], grid["high"], grid["low"]))
    require(points == 27, "grid")
    require(spec["arms"] == list(design.ARMS) and spec["policies"] == list(design.POLICIES)
            and spec["actions"] == list(design.ACTIONS) and spec["seed"] == 73, "matrix")
    require(spec["student"]["features"] == list(design.FEATURES), "feature order")
    require(spec["gate"]["hota_floor"] == design.FLOOR, "baseline floor")
    require(spec["budget"]["wall_minutes"] == 480 and spec["budget"]["gpu_hours"] == 24
            and spec["budget"]["disk_gib"] == 30, "resource limits")
    keys = list(design.matrix())
    require(len(keys) == len(set(keys)), "duplicate rows")
    auto = sum(k[2] == "AUTO" for k in keys)
    n = len(end)*spec["events"]["per_video_cap"]
    counts = dict(aggregate=len(keys), videos=len(keys)*len(data["dev_end"]),
                  frames=len(keys)*sum(data["dev_end"].values()), auto=auto,
                  fixed=len(keys)-auto, regular_candidates=auto*points,
                  confidence_pairs=len(spec["policies"])*len(spec["calibration"]["conf_axis"])**2,
                  max_events=n, max_future_frames=n*len(design.ACTIONS)*spec["events"]["future"])
    require(counts == spec["counts"], "count mismatch")
    return dict(status="PASS_REPO_ONLY", protocol_sha256=sha256(raw).hexdigest(),
                direct_locks=len(locks), parent_locks=[prev["files"], prev["v11_locks"]], counts=counts)


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
