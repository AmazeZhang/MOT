"""S32 Part 2 Stage A2 blocker check for TripleJoy/SAM2MOT upstream availability."""
import subprocess
from pathlib import Path

from s32_common import SAM, SAM2_LARGE_WEIGHT, SAM2_SMALL_WEIGHT, SAM2MOT_REPO, RUN, freeze, now, read, sha, write


def check_stage_a2():
    if not (RUN / "mot17_lane.json").exists() or read(RUN / "mot17_lane.json").get("status") != "COMPLETED":
        raise RuntimeError("Stage A1 MOT17 Part 1 must complete before Stage A2")

    repo_exists = (SAM2MOT_REPO / ".git").is_dir()
    commit = (
        subprocess.check_output(["git", "-C", str(SAM2MOT_REPO), "rev-parse", "HEAD"], text=True).strip()
        if repo_exists
        else None
    )
    non_git_files = (
        sorted(str(p.relative_to(SAM2MOT_REPO)) for p in SAM2MOT_REPO.rglob("*") if p.is_file() and ".git" not in p.parts)
        if repo_exists
        else []
    )
    py_files = [f for f in non_git_files if f.endswith(".py")]
    readme_text = (SAM2MOT_REPO / "README.md").read_text() if (SAM2MOT_REPO / "README.md").is_file() else ""
    incoming_lines = [
        dict(line=idx, text=line.strip())
        for idx, line in enumerate(readme_text.splitlines(), 1)
        if "release our code" in line.lower() or "incoming" in line.lower()
    ]

    large_ok = SAM2_LARGE_WEIGHT.is_file() and SAM2_LARGE_WEIGHT.stat().st_size == 898083611
    large_sha = sha(SAM2_LARGE_WEIGHT) if large_ok else None
    small_ok = SAM2_SMALL_WEIGHT.is_file()
    small_sha = sha(SAM2_SMALL_WEIGHT) if small_ok else None

    sam2_py = (
        subprocess.check_output([str(SAM), "-c", "import torch, sam2; print(torch.__version__, sam2.__file__)"], text=True).strip()
        if SAM.is_file()
        else None
    )

    if len(py_files) == 0:
        blocker = dict(
            at=now(),
            status="BLOCKED_UNAVAILABLE_SAM2MOT_CODE",
            blocker_reason="Official TripleJoy/SAM2MOT repository cloned at commit HEAD contains zero tracking Python modules (README.md states code will be released soon); cannot run authentic SAM2MOT_OFFICIAL_YOLOX without fabricating an unauthorized custom implementation.",
            repo_url="https://github.com/TripleJoy/SAM2MOT",
            local_checkout=str(SAM2MOT_REPO),
            repo_cloned=repo_exists,
            commit=commit,
            upstream_files=non_git_files,
            python_files=py_files,
            readme_incoming_notices=incoming_lines,
            sam2_env=sam2_py,
            sam2_hiera_large=dict(path=str(SAM2_LARGE_WEIGHT), ready=large_ok, bytes=SAM2_LARGE_WEIGHT.stat().st_size if large_ok else 0, sha256=large_sha),
            sam2_hiera_small=dict(path=str(SAM2_SMALL_WEIGHT), ready=small_ok, sha256=small_sha),
            stages_blocked=["A2_sam2mot_setup_and_smoke", "C_sam2mot_anchor_val25", "D_innovations_and_conditional_test35"],
            part1_status="COMPLETED",
        )
        write(RUN / "part2_sam2mot_blocker.json", blocker)
        write(RUN / "stage_a2_gate.json", dict(status="BLOCKED_UNAVAILABLE_SAM2MOT_CODE", at=now(), pass_gate=False, blocker=blocker))
        write(RUN / "test35_submissions.json", dict(at=now(), status="NOT_TRIGGERED", reason="Part 2 blocked by unreleased TripleJoy/SAM2MOT source code", uploaded=False, packages=[]))
        freeze("a2_blocker", choices=dict(status="BLOCKED_UNAVAILABLE_SAM2MOT_CODE", commit=commit, py_files=0))
        print("S32 STAGE A2: BLOCKED_UNAVAILABLE_SAM2MOT_CODE (0 python files in upstream TripleJoy/SAM2MOT)", flush=True)
        return blocker

    raise RuntimeError("Unexpected non-empty TripleJoy/SAM2MOT checkout; implement Stage A2 runner")


if __name__ == "__main__":
    check_stage_a2()
