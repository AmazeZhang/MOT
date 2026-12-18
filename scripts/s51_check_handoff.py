"""S51 A0: check the repository handoff only. No images, GT, models or GPUs."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re

import yaml


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "manifests/protocols/s51_b2_paper_ablation_v1_20261218.yaml"
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_inventory(inventory):
    """Verify official DanceTrack train40 (with 5 calibration tails) and val25 counts."""
    train = inventory["train"]
    val = inventory["val"]
    cal = inventory["calibration"]
    train_seqs = sorted(train)
    val_seqs = sorted(val)
    require(len(train_seqs) == 40 and len(val_seqs) == 25, "split sequence count mismatch")
    require(set(train_seqs).isdisjoint(val_seqs), "train/val overlap")
    require(val_seqs[0] == "dancetrack0004", "unexpected first val sequence for prefix check")

    train_frames = sum(train[s]["frames"] for s in train_seqs)
    val_frames = sum(val[s]["frames"] for s in val_seqs)
    require(train_frames == 41796, f"train40 frames mismatch: {train_frames}")
    require(val_frames == 25508, f"val25 frames mismatch: {val_frames}")

    expected_cal_seqs = train_seqs[::8]
    require(sorted(cal) == expected_cal_seqs and len(cal) == 5, "train40[::8] calibration mismatch")
    cal_frames = 0
    for seq in expected_cal_seqs:
        start, end = cal[seq]
        require(end == train[seq]["frames"] and end - start == 127, f"wrong tail bounds: {seq}")
        cal_frames += end - start + 1
    require(cal_frames == 640, f"calibration frames mismatch: {cal_frames}")
    return dict(
        train_sequences=len(train_seqs),
        train_frames=train_frames,
        calibration_sequences=expected_cal_seqs,
        calibration_frames=cal_frames,
        fit_frames=train_frames - cal_frames,
        val_sequences=len(val_seqs),
        val_frames=val_frames,
    )


def check():
    raw = PROTOCOL.read_bytes()
    spec = yaml.safe_load(raw)
    require(spec["protocol_id"] == "s51_b2_paper_ablation_v1_20261218", "protocol_id mismatch")
    require(str(spec["version"]) == "1.1", "version mismatch")

    locks = spec["locks"]
    needed = {
        spec["task"],
        "scripts/s51_check_handoff.py",
        spec["data"]["inventory"],
        spec["models_and_matrix"]["architecture_core_path"],
        spec["gpu_safety"]["uuid_source"],
        "reports/feasibility/s27_pafpn_rt_multiseed_test35_and_motip_v2_20261209/aggregate_metrics.csv",
        "reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/ablation_2x2_and_k.csv",
        "reports/feasibility/s34_thesis_paper_supplement_and_backup_20261212/seed13_unification.csv",
    }
    require(len(locks) == 23 and needed <= set(locks), f"incomplete handoff locks: {len(locks)}")
    for rel, digest in locks.items():
        require(isinstance(digest, str) and HEX64.match(digest), f"invalid sha256 format: {rel}")
        target = ROOT / rel
        require(target.is_file(), f"missing locked file: {rel}")
        actual = sha256(target.read_bytes()).hexdigest()
        require(actual == digest, f"hash mismatch: {rel} ({actual} != {digest})")

    inv_stats = check_inventory(json.loads((ROOT / spec["data"]["inventory"]).read_text()))

    gpu_cfg = spec["gpu_safety"]
    s26_gpu = yaml.safe_load((ROOT / gpu_cfg["uuid_source"]).read_text())["gpu_safety"]
    allowed = gpu_cfg["physical_gpu_allowed"]
    forbidden = gpu_cfg["physical_gpu_forbidden"]
    require(allowed == [1, 2, 3, 4, 6, 7] == sorted(s26_gpu["six_gpu_uuids"]), "allowed GPU mismatch")
    require(forbidden == [0, 5] and gpu_cfg["zero_health_probe_on_forbidden_gpus"] is True, "forbidden GPU policy mismatch")
    require(gpu_cfg["six_gpu_uuids"] == s26_gpu["six_gpu_uuids"], "GPU UUID map mismatch vs s26")

    runs = spec["models_and_matrix"]["new_learned_runs"]
    expected_runs = [
        dict(arm="PAFPN_B2_K0", spatial_mask=True, quality_memory=True, neighbors=0, seeds=[13, 37, 73]),
        dict(arm="PAFPN_QMEM_ONLY_K0", spatial_mask=False, quality_memory=True, neighbors=0, seeds=[13, 37]),
        dict(arm="PAFPN_MASK_ONLY_K3", spatial_mask=True, quality_memory=False, neighbors=3, seeds=[13, 37]),
    ]
    require(runs == expected_runs, "new_learned_runs matrix mismatch")
    require(all("PAFPN" in item["arm"] for item in runs), "PAFPN dispatch guard violated")
    learned_fits = sum(len(item["seeds"]) for item in runs)

    cal = spec["models_and_matrix"]["calibration_recipe"]
    grid = cal["grid"]
    trials = {
        (w, h, l)
        for w, h, l in product(grid["appearance"], grid["high"], grid["low"])
        if l <= h
    }
    require(len(trials) == 27 == cal["valid_tuples"], "calibration grid count mismatch")

    mandatory_pub = spec["models_and_matrix"]["public_tbd_same_detector_cpu"]["mandatory"]
    require([item["arm"] for item in mandatory_pub] == ["PUB_BYTETRACK", "PUB_OCSORT_NATIVE"], "public TbD arm mismatch")

    expected = dict(
        learned_fits=learned_fits,
        calibration_trials=learned_fits * len(trials),
        learned_val25_rollouts=learned_fits * inv_stats["val_sequences"],
        learned_val25_frames=learned_fits * inv_stats["val_frames"],
        public_tbd_val25_rollouts_min=len(mandatory_pub) * inv_stats["val_sequences"],
        public_tbd_val25_frames_min=len(mandatory_pub) * inv_stats["val_frames"],
    )
    require(spec["expected_counts"] == expected, f"expected_counts mismatch: {spec['expected_counts']} != {expected}")

    a1 = spec["a1_parity_and_smoke_checks"]
    require(a1["param_count_exact"] == 356482 and a1["k0_key_length_exact"] == 4, "A1 model check constants mismatch")

    return dict(
        status="PASS_REPO_ONLY",
        protocol_sha256=sha256(raw).hexdigest(),
        locks=len(locks),
        **inv_stats,
        expected_counts=expected,
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
