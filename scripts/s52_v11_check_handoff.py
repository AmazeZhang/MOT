"""Verify S52 v1.1 resume protocol against the frozen v1 parent locks and updated runner scripts."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import yaml

if __package__:
    from . import s52_check_handoff as parent
else:
    import s52_check_handoff as parent

ROOT = parent.ROOT
ID = "s52_neighbor_value_v1_1_20261219"
PROTOCOL = ROOT / "manifests/protocols" / f"{ID}.yaml"
PROTOCOL_SHA = "1da2873b1eb534aa1377038a40f47d4afff6628841cc0b798d5805b162fa09fa"


def check():
    parent_res = parent.check()
    raw = PROTOCOL.read_bytes()
    parent.require(sha256(raw).hexdigest() == PROTOCOL_SHA, "S52 v1.1 protocol SHA mismatch")
    v11 = yaml.safe_load(raw)
    parent.require(v11["protocol_id"] == ID and v11["version"] == "1.1", "wrong v1.1 version")
    parent.require(v11["parent_sha256"] == parent_res["protocol_sha256"], "parent SHA mismatch")
    parent.require(v11["budget"]["attempts"] == ["r4", "r5", "r6"] and v11["budget"]["compatibility_repairs"] == 2, "wrong v1.1 budget")
    for rel, expected in v11["locks"].items():
        actual = sha256((ROOT / rel).read_bytes()).hexdigest()
        parent.require(actual == expected, f"S52 v1.1 lock mismatch: {rel} ({actual} != {expected})")
    return dict(
        parent_res,
        status="PASS_V11_REPO_ONLY",
        protocol_id=ID,
        protocol_sha256=PROTOCOL_SHA,
        v11_locks=len(v11["locks"]),
        attempts=v11["budget"]["attempts"],
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
