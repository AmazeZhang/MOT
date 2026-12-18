"""Resolve the S51 v1.2 engineering retry against the byte-locked v1.1 design."""
from hashlib import sha256
import json
from pathlib import Path

import yaml

if __package__:
    from . import s51_check_handoff as parent
else:
    import s51_check_handoff as parent

ROOT = parent.ROOT
ID = "s51_b2_paper_ablation_v1_2_20261218"
PROTOCOL = ROOT / "manifests/protocols" / f"{ID}.yaml"
PROTOCOL_SHA = "6d30ee594f723fcde48bf3595c814fa7f65450d1e132d293e086b44e37c14192"


def resolve():
    """Only execution metadata changes. No free-form overrides of scientific fields."""
    raw = PROTOCOL.read_bytes()
    parent.require(sha256(raw).hexdigest() == PROTOCOL_SHA, "S51 v1.2 protocol mismatch")
    retry = yaml.safe_load(raw)
    parent.require(retry["protocol_id"] == ID and retry["version"] == "1.2", "wrong retry")
    base = parent.PROTOCOL.read_bytes()
    parent.require(sha256(base).hexdigest() == retry["parent_sha256"], "S51 v1.1 protocol mismatch")
    spec = yaml.safe_load(base)
    parent.require(spec["protocol_id"] == retry["parent_id"], "wrong parent")
    for field in ("run", "report"):
        original = Path(spec["paths"][field])
        parent.require(original.name == retry["parent_id"], "unexpected parent output path")
        spec["paths"][field] = str(original.with_name(ID))
    spec["budgets"]["immutable_attempts"] = retry["attempts"]
    parent.require(retry["attempts"] == ["r3", "r4", "r5"] and
                   spec["budgets"]["compatibility_repairs"] == 2, "wrong retry budget")
    spec["execution"]["intake"] = retry["intake"]
    spec["execution"]["order"] = retry["order"]
    spec["locks"].update(retry["locks"])
    for key in ("protocol_id", "version", "status", "base_commit", "task",
                "handoff_checker", "revision_summary"):
        spec[key] = retry[key]
    spec["retry"] = retry
    return spec


def check():
    spec = resolve()
    result = parent.check()
    for name, expected in spec["retry"]["locks"].items():
        parent.require(sha256((ROOT / name).read_bytes()).hexdigest() == expected,
                       f"S51 retry lock mismatch: {name}")
    return dict(result, protocol_id=ID, protocol_sha256=PROTOCOL_SHA,
                parent_sha256=result["protocol_sha256"], locks=len(spec["locks"]),
                attempts=spec["budgets"]["immutable_attempts"])


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
