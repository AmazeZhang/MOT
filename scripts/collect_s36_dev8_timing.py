"""Read eight existing S36 JSON records for S47 cost review. Stdout only, no GPU or GT."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

EVIDENCE = (Path(__file__).resolve().parents[1] / "reports" / "feasibility"
            / "s47_online_lifecycle_v1_1_20261216" / "evidence")
ARM = "A0_S0_PERSISTENT_SAM2"
META = (Path("/media/imc/data/mot-data/runs/s36_amodal_sam2_st_idc_mot_20261213")
        / "train40_s0_rollout" / "meta" / ARM)


def collect(folder: Path) -> dict:
    frame_counts = json.loads((EVIDENCE / "resolved_config.json").read_bytes())["data"]["frame_counts"]
    rows = json.loads((EVIDENCE / "historical_24_hashes.json").read_bytes())["sequences"]
    expected = {row["seq"]: row["rows_raw_mix_det"] for row in rows}
    if len(frame_counts) != 8 or set(frame_counts) != set(expected):
        raise ValueError("Inconsistent dev8 reference")
    records = []
    for seq, frames in frame_counts.items():
        result = {"sequence": seq, "status": "UNAVAILABLE"}
        records.append(result)
        try:
            raw = (folder / (seq + ".json")).read_bytes()
            result["sha256"] = hashlib.sha256(raw).hexdigest()
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError
            checks = {"sequence": seq, "split": "train", "arm": ARM,
                      "row_count": expected[seq], "frames": frames}
            bad = [key for key, value in checks.items() if data.get(key) != value]
            if data.get("gt_read") is not False:
                bad.append("gt_read")
            if data["max_frames_limit"] is not None:
                bad.append("max_frames_limit")
            if data["physical_gpu"] not in (1, 2, 3, 4, 6, 7):
                bad.append("physical_gpu")
            seconds, fps = float(data["elapsed_seconds"]), float(data["fps"])
            if not (math.isfinite(seconds) and seconds > 0 and math.isfinite(fps)
                    and math.isclose(frames / seconds, fps, rel_tol=1e-6)):
                bad.append("timing")
            if bad:
                result.update(status="INCOMPATIBLE", fields=bad)
                continue
            result.update(status="OK", frames=frames, row_count=expected[seq],
                          physical_gpu=data["physical_gpu"], elapsed_seconds=seconds, fps=fps)
        except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
            result["reason"] = type(exc).__name__
    count = sum(r["status"] == "OK" for r in records)
    summary = {"source": "S36 train40_s0_rollout/meta/" + ARM,
               "scope": "Historical S36 loop only, excludes serialization and S47 changes",
               "valid": count, "expected": len(records), "records": records}
    if count == len(records):
        seconds = sum(r["elapsed_seconds"] for r in records)
        dense = next(r for r in records if r["sequence"] == "dancetrack0020")
        summary["dev8_loop_seconds"] = seconds
        summary["dev8_fps"] = sum(frame_counts.values()) / seconds
        summary["ratio_0020_to_dev8_seconds_per_frame"] = summary["dev8_fps"] / dense["fps"]
    return summary


if __name__ == "__main__":
    print(json.dumps(collect(META), indent=2, allow_nan=False))
