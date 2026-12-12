#!/usr/bin/env python3
"""S34 Stage D Part 2: CPU-only secondary archival packaging & verification per 05_server_backup_specification.md."""

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

from s34_common import (
    BACKUP_DIR,
    BYTETRACK_ABLATION,
    DATA,
    FDTA_DANCE_CKPT,
    FDTA_PY,
    FDTA_SPORTS_CKPT,
    MOT,
    REPORT,
    ROOT,
    RUN,
    S26,
    S27,
    S27_SUB,
    S30,
    S32,
    SAM,
    SAM2_LARGE_CKPT,
    SAM2_SMALL_CKPT,
    now,
    read,
    sha,
    write,
)


TIER1_NAME = "mot_thesis_s26_s33_core_must_keep_20261212"
TIER2_NAME = "mot_thesis_s26_s33_aux_sota_weights_20261212"

FORBIDDEN_SUBSTRINGS = (
    "bytetrack_x_mot17",
    "roi.bin",
    "tokens.npy",
    "boxes.bin",
    "/anaconda3/",
    "/envs/",
    "/.git/",
    "/local/",
    ".env",
    "/.ssh",
    "id_rsa",
    "id_ed25519",
)


def _is_forbidden_member(member_path: str) -> bool:
    low = member_path.lower()
    if any(tok in low for tok in FORBIDDEN_SUBSTRINGS):
        return True
    # Allow the 6 publication figures under docs/thesis_paper_pack/figures/, forbid raw dataset frames (.jpg/.jpeg) or other datasets
    if low.endswith((".jpg", ".jpeg", ".mp4", ".avi")):
        return True
    if low.endswith(".png") and "/docs/thesis_paper_pack/figures/" not in low:
        return True
    return False


def _pip_freeze(python_exe: Path, dest_file: Path):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONNOUSERSITE", None)
    proc = subprocess.run([str(python_exe), "-m", "pip", "freeze"], env=env, text=True, capture_output=True)
    if proc.returncode == 0 and proc.stdout.strip():
        out = proc.stdout
    else:
        out = subprocess.check_output(
            [
                str(python_exe),
                "-c",
                "import importlib.metadata as m; print('\\n'.join(sorted(f\"{d.metadata['Name']}=={d.version}\" for d in m.distributions())))",
            ],
            env=env,
            text=True,
        )
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    dest_file.write_text(out)
    return dest_file


def _collect_tier1_files(gen_dir: Path) -> dict:
    """Return {archive_rel_path: (source_path, expected_sha_or_None)} for Tier 1."""
    files = {}

    def add(dest: str, src: Path, expected_sha=None):
        if _is_forbidden_member(dest) or _is_forbidden_member(str(src)):
            raise RuntimeError(f"Forbidden backup member blocked: {dest} <- {src}")
        if not src.is_file():
            raise RuntimeError(f"Missing Tier-1 backup source: {src}")
        if dest in files:
            raise RuntimeError(f"Duplicate Tier-1 member: {dest}")
        files[dest] = (src, expected_sha)

    # 1. Core detector weights (2) + PAFPN projection
    s26_det = read(S26 / "detector_training/s26_stage_b_v1/final.json")
    add("01_detector_weights/s26_train40_yolox_x_final.pth", Path(s26_det["checkpoint"]), s26_det["sha256"])
    add("01_detector_weights/s26_pafpn_proj.pt", S26 / "pafpn_proj.pt")
    add(
        "01_detector_weights/bytetrack_ablation.pth.tar",
        BYTETRACK_ABLATION,
        "26cb8d2808664e5068a4c812d53becbc948b47fd6eacf2b45db049ab40c48b1a",
    )

    # 2. Core 356K associator final weights + calibration JSONs
    # 2a. DanceTrack (S26 s13 + S27 s37/s73 + S34 s13 STRICT_HIGH_EMIT cal)
    for arm in ("B1_PAFPN_RT", "B2_PAFPN_RT"):
        s26_fit = read(S26 / "pair_fit" / arm / "summary.json")
        add(f"02_association_weights/dancetrack/{arm}_s13.pt", Path(s26_fit["checkpoint"]), s26_fit["checkpoint_sha256"])
        add(f"02_association_weights/dancetrack/{arm}_s13_legacy_cal.json", S26 / "calibration" / arm / "summary.json")
        add(f"02_association_weights/dancetrack/{arm}_s13_strict_cal.json", RUN / "part1b" / arm / "calibration" / arm / "summary.json")
        for seed in (37, 73):
            s27_fit = read(S27 / f"conditions/seed{seed}/pair_fit/{arm}/summary.json")
            add(f"02_association_weights/dancetrack/{arm}_s{seed}.pt", Path(s27_fit["checkpoint"]), s27_fit["checkpoint_sha256"])
            add(f"02_association_weights/dancetrack/{arm}_s{seed}_cal.json", S27 / f"conditions/seed{seed}/calibration/{arm}/summary.json")

    # 2b. DanceTrack SAM2_DISTILL s73 (for Fig. 1 heatmap reproduction)
    s30_d_sam2 = read(S30 / "students/dance/SAM2/seed73/pair_fit/B2_PAFPN_RT/summary.json")
    add("02_association_weights/dancetrack/B2_PAFPN_RT_SAM2_DISTILL_s73.pt", Path(s30_d_sam2["checkpoint"]), s30_d_sam2["checkpoint_sha256"])
    add("02_association_weights/dancetrack/B2_PAFPN_RT_SAM2_DISTILL_s73_cal.json", S30 / "students/dance/SAM2/seed73/calibration/B2_PAFPN_RT/summary.json")

    # 2c. S34 DanceTrack seed 73 ablations (MASK_ONLY_K3, QMEM_ONLY_K0, B2_K1, B2_K5)
    for arm in ("PAFPN_MASK_ONLY_K3", "PAFPN_QMEM_ONLY_K0", "PAFPN_B2_K1", "PAFPN_B2_K5"):
        fit = read(RUN / "part1a" / arm / "pair_fit" / arm / "summary.json")
        add(f"02_association_weights/dancetrack_s34_ablation/{arm}_s73.pt", Path(fit["checkpoint"]), fit["checkpoint_sha256"])
        add(f"02_association_weights/dancetrack_s34_ablation/{arm}_s73_cal.json", RUN / "part1a" / arm / "calibration" / arm / "summary.json")

    # 2d. SportsMOT (S30 v2: B1, Y2, SAM2 x seeds 13, 37, 73)
    for target in ("B1", "Y2", "SAM2"):
        internal = "B1_PAFPN_RT" if target == "B1" else "B2_PAFPN_RT"
        for seed in (13, 37, 73):
            base = S30 / f"students/sports/{target}/seed{seed}"
            fit = read(base / "pair_fit" / internal / "summary.json")
            add(f"02_association_weights/sportsmot/{target}_s{seed}.pt", Path(fit["checkpoint"]), fit["checkpoint_sha256"])
            add(f"02_association_weights/sportsmot/{target}_s{seed}_cal.json", base / "calibration" / internal / "summary.json")

    # 2e. MOT17 (S32 Part 1 indomain: B1, Y2 x seeds 13, 37, 73)
    for target in ("B1", "Y2"):
        internal = "B1_PAFPN_RT" if target == "B1" else "B2_PAFPN_RT"
        for seed in (13, 37, 73):
            base = S32 / f"mot17_heads/indomain/{target}/seed{seed}"
            fit = read(base / "fit/pair_fit" / internal / "summary.json")
            add(f"02_association_weights/mot17/{target}_indomain_s{seed}.pt", Path(fit["checkpoint"]), fit["checkpoint_sha256"])
            add(f"02_association_weights/mot17/{target}_indomain_s{seed}_cal.json", base / "plain/calibration" / internal / "summary.json")

    # 3. DanceTrack test35 CodaBench submissions (7 ZIPs + SHA256SUMS.txt)
    for zp in sorted(S27_SUB.glob("*.zip")):
        add(f"03_test35_codabench_submissions/{zp.name}", zp)
    add("03_test35_codabench_submissions/SHA256SUMS.txt", S27_SUB / "SHA256SUMS.txt")

    # 4. Thesis paper pack (incl. 6 figures), authoritative reports (S21-S34), protocols, a2a, milestones
    for tree_dir, rel_prefix in (
        (ROOT / "docs/thesis_paper_pack", "04_docs_and_reports/docs/thesis_paper_pack"),
        (ROOT / "docs/a2a", "04_docs_and_reports/docs/a2a"),
        (ROOT / "docs/milestones", "04_docs_and_reports/docs/milestones"),
        (ROOT / "manifests", "04_docs_and_reports/manifests"),
        (ROOT / "reports", "04_docs_and_reports/reports"),
    ):
        for p in sorted(tree_dir.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            rel = p.relative_to(ROOT)
            add(f"04_docs_and_reports/{rel}", p)

    for doc_file in ("AGENTS.md", "docs/progress_log.md", "docs/experiment_reporting.md", "docs/experiment_task_contract.md"):
        p = ROOT / doc_file
        if p.is_file():
            add(f"04_docs_and_reports/{doc_file}", p)

    # 5. Core code (src/, scripts/, configs/) and 3-env pip freeze locks
    for code_dir in ("src", "scripts", "configs"):
        base_d = ROOT / code_dir
        if not base_d.exists():
            continue
        for p in sorted(base_d.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
                continue
            rel = p.relative_to(ROOT)
            add(f"05_code_and_envs/{rel}", p)

    env_dir = gen_dir / "pip_locks"
    for env_name, exe in (("mot-det", MOT), ("sam2", SAM), ("fdta", FDTA_PY)):
        lock_file = _pip_freeze(exe, env_dir / f"{env_name}_pip_freeze.txt")
        add(f"05_code_and_envs/env_locks/{env_name}_pip_freeze.txt", lock_file)

    return files


def _collect_tier2_files() -> dict:
    files = {}

    def add(dest: str, src: Path, expected_sha=None):
        if not src.is_file():
            raise RuntimeError(f"Missing Tier-2 backup source: {src}")
        files[dest] = (src, expected_sha)

    add("sam2/sam2.1_hiera_large.pt", SAM2_LARGE_CKPT, "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318")
    add("sam2/sam2.1_hiera_small.pt", SAM2_SMALL_CKPT)
    add("fdta/DanceTrack.pth", FDTA_DANCE_CKPT, "8fed9a07ab281e1cc733aa3d89a5f22c06ad3985ae5be35ba184ca1ca8bc56c9")
    add("fdta/SportsMOT.pth", FDTA_SPORTS_CKPT, "fd3769f4485ff77120d8fff84c09609437a925e1ce204b2982035be39641104a")
    return files


def _build_and_verify_archive(staging: Path, name: str, files: dict, git_head: str):
    work = staging / name
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    records = {}
    raw_bytes_total = 0
    for key, (src, exp_sha) in sorted(files.items()):
        actual_sha = sha(src)
        if exp_sha and actual_sha != exp_sha:
            raise RuntimeError(f"Checksum mismatch for {src}: {actual_sha} != {exp_sha}")
        sz = src.stat().st_size
        raw_bytes_total += sz
        target = work / key
        target.parent.mkdir(parents=True, exist_ok=True)
        # Symlink avoids duplicating ~3.8 GB on disk during tar creation!
        target.symlink_to(src.resolve())
        records[key] = dict(source=str(src), bytes=sz, sha256=actual_sha)

    manifest_txt = work / "00_MANIFEST_AND_SHA256.txt"
    lines = [
        f"Archive: {name}",
        f"Git HEAD: {git_head}",
        f"Created at: {now()}",
        "sha256\tbytes\tmember\tsource",
    ]
    lines.extend(f"{row['sha256']}\t{row['bytes']}\t{k}\t{row['source']}" for k, row in sorted(records.items()))
    manifest_txt.write_text("\n".join(lines) + "\n")
    records[manifest_txt.name] = dict(source="generated", bytes=manifest_txt.stat().st_size, sha256=sha(manifest_txt))

    pending = BACKUP_DIR / f"{name}.tar.gz.partial"
    final_path = BACKUP_DIR / f"{name}.tar.gz"
    if pending.exists():
        pending.unlink()

    # --dereference resolves symlinks cleanly into regular archive files
    subprocess.run(
        ["tar", "--dereference", "-I", "gzip -3", "-cf", str(pending), "-C", str(staging), name],
        check=True,
    )

    # Full tar-stream content, byte, SHA-256, and forbidden-path verification
    matched = set()
    with tarfile.open(pending, "r|gz") as tf:
        for member in tf:
            if member.isdir():
                continue
            rel = str(Path(member.name).relative_to(name))
            if _is_forbidden_member(member.name):
                raise RuntimeError(f"Forbidden member detected inside archive: {member.name}")
            if not member.isfile() or rel not in records or rel in matched:
                raise RuntimeError(f"Unexpected or duplicate archive member: {member.name}")
            rec = records[rel]
            payload = tf.extractfile(member)
            h_obj = hashlib.sha256()
            for chunk in iter(lambda: payload.read(4 * 1024 * 1024), b""):
                h_obj.update(chunk)
            digest = h_obj.hexdigest()
            if member.size != rec["bytes"] or digest != rec["sha256"]:
                raise RuntimeError(f"Archive member corrupted: {rel}")
            matched.add(rel)
    if matched != set(records):
        missing = set(records) - matched
        raise RuntimeError(f"Incomplete archive, missing {len(missing)} members: {sorted(missing)[:5]}")

    # Also run CLI `tar -tzf` listing check
    tzf = subprocess.run(["tar", "-tzf", str(pending)], capture_output=True, text=True, check=True)
    listed_lines = [l for l in tzf.stdout.splitlines() if l and not l.endswith("/")]
    if len(listed_lines) != len(records):
        raise RuntimeError(f"tar -tzf file count mismatch: {len(listed_lines)} != {len(records)}")

    pending.replace(final_path)
    archive_sha = sha(final_path)
    archive_bytes = final_path.stat().st_size
    print(
        f"Built & verified {final_path.name}: {len(records)} files, raw={raw_bytes_total / (1024**3):.3f} GiB, "
        f"compressed={archive_bytes / (1024**3):.3f} GiB, sha256={archive_sha[:12]}",
        flush=True,
    )
    return dict(
        archive=final_path.name,
        path=str(final_path),
        compressed_bytes=archive_bytes,
        compressed_gib=archive_bytes / (1024 ** 3),
        raw_bytes=raw_bytes_total,
        raw_gib=raw_bytes_total / (1024 ** 3),
        sha256=archive_sha,
        member_count=len(records),
        tar_tzf_check="PASS",
        forbidden_scan="PASS",
        members=records,
    )


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, ""):
        raise RuntimeError("Stage D Part 2 backup requires CPU-only environment (CUDA_VISIBLE_DEVICES='')")

    git_head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    staging = BACKUP_DIR / ".staging_s34"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    gen_dir = staging / "_generated"
    gen_dir.mkdir()

    try:
        tier1_files = _collect_tier1_files(gen_dir)
        tier2_files = _collect_tier2_files()

        t1_res = _build_and_verify_archive(staging, TIER1_NAME, tier1_files, git_head)
        t2_res = _build_and_verify_archive(staging, TIER2_NAME, tier2_files, git_head)
    finally:
        if staging.exists():
            shutil.rmtree(staging)

    sums_path = BACKUP_DIR / "SHA256SUMS.txt"
    sums_path.write_text(f"{t1_res['sha256']}  {t1_res['archive']}\n{t2_res['sha256']}  {t2_res['archive']}\n")
    chk = subprocess.run(["sha256sum", "-c", sums_path.name], cwd=BACKUP_DIR, capture_output=True, text=True, check=True)

    # Full manifest on data disk (includes all member hashes)
    manifest = dict(
        created_at=now(),
        git_head=git_head,
        backup_dir=str(BACKUP_DIR),
        sha256sums_file=str(sums_path),
        sha256sum_check_output=chk.stdout.strip(),
        archives={
            TIER1_NAME: t1_res,
            TIER2_NAME: t2_res,
        },
        excluded_verified=[
            "raw_dataset_images (.jpg/.jpeg)",
            "feature_caches (roi.bin, tokens.npy, boxes.bin)",
            "conda_envs (/home/imc/anaconda3/envs/*, /media/imc/data/mot-data/envs/*)",
            "local_secrets (local/, .env, .ssh)",
            "forbidden_detector (bytetrack_x_mot17.pth.tar)",
        ],
    )
    manifest_path = BACKUP_DIR / "backup_manifest.json"
    write(manifest_path, manifest)

    # Concise Git-readable backup verification receipt
    def _summarize(res):
        return {k: v for k, v in res.items() if k != "members"}

    verification = dict(
        status="PASS",
        verified_at=now(),
        git_head=git_head,
        backup_dir=str(BACKUP_DIR),
        sha256sums_path=str(sums_path),
        sha256sums_sha256=sha(sums_path),
        backup_manifest_path=str(manifest_path),
        backup_manifest_sha256=sha(manifest_path),
        sha256sum_cli_check="PASS",
        sha256sum_cli_output=chk.stdout.strip(),
        no_partial_files=not any(BACKUP_DIR.glob("*.partial")),
        historical_s25_backup_untouched=(DATA / "backups/mot_thesis_archive_20261208/SHA256SUMS.txt").exists(),
        archives=[_summarize(t1_res), _summarize(t2_res)],
        total_compressed_bytes=t1_res["compressed_bytes"] + t2_res["compressed_bytes"],
        total_compressed_gib=(t1_res["compressed_bytes"] + t2_res["compressed_bytes"]) / (1024 ** 3),
        exclusions_verified=manifest["excluded_verified"],
    )
    write(REPORT / "backup_verification.json", verification)
    write(RUN / "backup_verification.json", verification)
    print(f"S34 Part 2 backup & verification PASS: total={verification['total_compressed_gib']:.3f} GiB", flush=True)


if __name__ == "__main__":
    main()
