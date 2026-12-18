"""S50 A0: check the repository handoff only. No images, GT, models or GPUs."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "manifests/protocols/s50_source_v1_20261218.yaml"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def train_inventory(spec, split, inventory):
    """Return only the train32 entries, in the field layout used by S26."""
    data = spec["data"]
    train = sorted(split["motion_train"]["sequences"])
    dev = sorted(split["motion_dev"]["sequences"])
    meta = inventory["train"]
    require(len(train) == len(set(train)) == 32 and len(dev) == len(set(dev)) == 8
            and set(train).isdisjoint(dev) and set(train + dev) == set(meta), "split mismatch")
    require(data["dev"] == {s: meta[s]["frames"] for s in dev}, "dev frames mismatch")
    tails = {s: inventory["calibration"][s] for s in train if s in inventory["calibration"]}
    require(tails == data["calibration"] and len(tails) == 4, "wrong calibration members")
    for seq, (start, end) in tails.items():
        require(end == meta[seq]["frames"] and end - start == 127, f"wrong tail: {seq}")
    require(sum(meta[s]["frames"] for s in train) - 512 == 33719, "fit frames mismatch")
    return {"sequences": {"train": {s: meta[s] for s in train}},
            "train40_calibration_suffixes": tails}


def check():
    raw = PROTOCOL.read_bytes()
    spec = yaml.safe_load(raw)
    data, model, execution = spec["data"], spec["model"], spec["execution"]
    locks = spec["locks"]
    needed = {spec["task"], data["split"], data["inventory"], model["core"],
              execution["uuid_source"], "scripts/s50_check_handoff.py", "tests/test_s50_source.py"}
    require(len(locks) == 22 and needed <= locks.keys(), "incomplete handoff locks")
    for file, digest in locks.items():
        require(sha256((ROOT / file).read_bytes()).hexdigest() == digest, f"hash mismatch: {file}")
    split = yaml.safe_load((ROOT / data["split"]).read_text())
    inv = train_inventory(spec, split, json.loads((ROOT / data["inventory"]).read_text()))
    gpu = yaml.safe_load((ROOT / execution["uuid_source"]).read_text())["gpu_safety"]
    allowed = execution["allowed_physical"]
    require(allowed == [1, 2, 3, 4, 6, 7] == sorted(gpu["six_gpu_uuids"]), "GPU list mismatch")
    train = ["B2", "POOL", "HEAD", "BAG", "LOCAL", "FULL"]
    cal = ["B2", "HYBRID"] + train[1:]
    require(model["train"] == train and model["calibrate"] == cal
            and model["evaluate"] == cal + ["FULL_OFF"], "arm mismatch")
    grid = spec["calibration"]["grid"]
    trials = {(w, h, l) for w, h, l in product(grid["appearance"], grid["high"], grid["low"])
              if l <= h}
    expected = dict(fits=len(train), calibration_trials=len(cal) * len(trials),
                    conditions=8, videos=8 * len(data["dev"]),
                    frames=8 * sum(data["dev"].values()), prefix_frames=200)
    require(execution["expected"] == expected and len(trials) == 27, "coverage mismatch")
    return dict(status="PASS_REPO_ONLY", protocol_sha256=sha256(raw).hexdigest(),
                locks=len(locks), fit_frames=33719, calibration_frames=512,
                train_sequences=len(inv["sequences"]["train"]), expected=expected)


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
