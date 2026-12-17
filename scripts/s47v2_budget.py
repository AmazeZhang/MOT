"""CPU-only S47 v2 planning arithmetic. No discovery, scheduling or execution."""
from __future__ import annotations

import math


def project_b(protocol: dict, *, idle_physical, elapsed_wall_s: float,
              a1_gpu_s: float, init_s: float, s0: dict, s7: dict | None,
              pre_b_disk_gib: float) -> dict:
    """Compute the initial B forecast. Never infer a missing S7 from S0.

    The caller supplies verified idle indices, never CUDA selectors. Each smoke
    record has worker_s, bytes and peak_gib (larger of allocated and reserved).
    Only budget feasibility is checked. Authenticity and safety remain external.
    """
    limits = protocol["resources"]
    budget = limits["B"]
    cfg = protocol["forecast"]
    allowed = limits["physical_allowlist"]
    cards = list(idle_physical)
    if (not cards or len(cards) != len(set(cards)) or
            any(type(p) is not int or p not in allowed or p in (0, 5) for p in cards)):
        raise ValueError("Expected unique, verified idle physical indices from the allowlist")
    cards.sort(key=allowed.index)
    if not all(math.isfinite(x) and x >= 0 for x in
               (elapsed_wall_s, a1_gpu_s, init_s, pre_b_disk_gib)):
        raise ValueError("Invalid cost")
    frames = protocol["data"]["frame_counts"]
    order = protocol["execution"]["order"]
    loads = {p: 0 for p in cards}
    for _ in order:
        for count in frames.values():
            p = min(cards, key=loads.get)
            loads[p] += count
    total = sum(loads.values())
    if total != protocol["render"]["totals"]["inference_frame_steps"]:
        raise ValueError("Frame count mismatch")
    smoke = [s0] if s7 is None else [s0, s7]
    for m in smoke:
        if not all(math.isfinite(m[k]) and m[k] > 0 for k in ("worker_s", "bytes", "peak_gib")):
            raise ValueError("Invalid smoke measurement")
    multiplier = cfg["time_and_disk_multiplier"]
    smoke_frames = frames[cfg["sequence"]]
    per_frame = multiplier * (max(m["worker_s"] for m in smoke) / smoke_frames)
    gpu_s = total * per_frame + len(cards) * init_s
    wall_s = max(loads.values()) * per_frame + init_s + cfg["render_reserve_s"]
    disk = total * multiplier * (max(m["bytes"] for m in smoke) / smoke_frames) / 2**30
    peak = cfg["vram_multiplier"] * max(m["peak_gib"] for m in smoke)
    checks = {
        "a1_gpu": a1_gpu_s <= limits["A1"]["gpu_s"],
        "b_gpu": gpu_s <= budget["gpu_s"],
        "total_gpu": a1_gpu_s + gpu_s <= limits["total"]["gpu_s"],
        "total_wall": elapsed_wall_s + wall_s + cfg["c_reserve_s"] <= limits["total"]["wall_s"],
        "b_disk": disk <= budget["disk_GiB"],
        "total_disk": pre_b_disk_gib + disk + limits["C"]["disk_GiB"] <= limits["total"]["disk_GiB"],
        "vram": peak <= limits["total"]["vram_per_card_GiB"],
    }
    # Partial inputs are informational only. S7 is always required for admission.
    state = "NEED_S7" if s7 is None else ("FITS" if all(checks.values()) else "OVER_CAP")
    return dict(state=state, loads=loads, gpu_s=gpu_s, wall_s=wall_s,
                disk_GiB=disk, peak_GiB=peak, checks=checks)
