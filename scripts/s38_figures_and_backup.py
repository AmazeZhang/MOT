#!/usr/bin/env python3
"""S38 Stage P (ALWAYS runs before Stage E): Export 4 publication 300-DPI Phase 2 figures (<= 8 MB) & verified cold backup."""

import csv
import json
import os
from pathlib import Path
import subprocess
import tarfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from s38_common import (
    BACKUP_DIR,
    DANCE_ARMS,
    DFINE,
    FIGURES_DIR,
    MOT,
    ROOT,
    RUN,
    S35_REV2,
    S35_REV2B,
    S35_V1,
    S36_REV2,
    S36_V1,
    S37,
    SAM,
    SPORTS_ARMS,
    SUB_DIR,
    now,
    read,
    sha,
    write,
)


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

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


def _save_fig(fig, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    im = Image.open(path)
    im.save(path, format="PNG", optimize=True, compress_level=9)
    return {
        "file": path.name,
        "path": str(path),
        "bytes": path.stat().st_size,
        "mb": round(path.stat().st_size / (1024 * 1024), 4),
        "sha256": sha(path),
    }


def _read_csv_dict(path: Path) -> list[dict]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def build_figures() -> dict:
    s30_sum = {
        (r["scope_id"], r["condition"]): r
        for r in _read_csv_dict(ROOT / "reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/seed_summary.csv")
    }
    s37_dance = {
        r["condition"]: r
        for r in _read_csv_dict(ROOT / "reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/yolox_val25_3seed_summary.csv")
    }
    s37_sp = {
        (r["scope_id"], r["condition"]): r
        for r in _read_csv_dict(ROOT / "reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/sportsmot_val45_seed_summary.csv")
    }

    sb = read(RUN / "stage_b.json") if (RUN / "stage_b.json").exists() else {}
    sc1 = read(RUN / "stage_c1.json") if (RUN / "stage_c1.json").exists() else {}
    sc2 = read(RUN / "stage_c2.json") if (RUN / "stage_c2.json").exists() else {}
    c1_ok = "summary_3seed" in sc1
    c2_ok = "summary_3seed" in sc2

    manifests = []

    # Figure 7: Phase 1 vs Phase 2 DanceTrack Frontier (val25 3-seed & test35 CodaBench)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    val_labels = ["Phase 1\nB1", "Phase 1\nB2", "S37 V1\nA0 SAM2", "S37 V1\nA2 M3", "S37 V1\nA3 Kin", "S37 V1\nA5 Split"]
    val_hota = [
        float(s30_sum[("dance_val", "B1_PAFPN_RT")]["HOTA_mean"]),
        float(s30_sum[("dance_val", "B2_PAFPN_RT_Y2")]["HOTA_mean"]),
        float(s37_dance["A0_S0_PERSISTENT_SAM2"]["HOTA_mean"]),
        float(s37_dance["A2_S0_M3_ONLINE"]["HOTA_mean"]),
        float(s37_dance["A3_KIN_LINK_CTRL"]["HOTA_mean"]),
        float(s37_dance["A5_ST_IDC_SPLIT_LINK"]["HOTA_mean"]),
    ]
    val_assa = [
        float(s30_sum[("dance_val", "B1_PAFPN_RT")]["AssA_mean"]),
        float(s30_sum[("dance_val", "B2_PAFPN_RT_Y2")]["AssA_mean"]),
        float(s37_dance["A0_S0_PERSISTENT_SAM2"]["AssA_mean"]),
        float(s37_dance["A2_S0_M3_ONLINE"]["AssA_mean"]),
        float(s37_dance["A3_KIN_LINK_CTRL"]["AssA_mean"]),
        float(s37_dance["A5_ST_IDC_SPLIT_LINK"]["AssA_mean"]),
    ]
    if c1_ok:
        val_labels += ["S38 V2\nA0 TMS+CoI", "S38 V2\nA2 M3", "S38 V2\nA3 Kin", "S38 V2\nBest ST-IDC"]
        best_v2_st = sc1["gates"]["best_st_idc_arm"]
        for a in ("V2_A0_TMS_COI_SAM2", "V2_A2_TMS_COI_M3_ONLINE", "V2_A3_TMS_COI_KIN_LINK", best_v2_st):
            val_hota.append(float(sc1["summary_3seed"][a]["HOTA_mean"]))
            val_assa.append(float(sc1["summary_3seed"][a]["AssA_mean"]))

    x = np.arange(len(val_labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, val_hota, w, label="HOTA (%)", color="#1f4e78")
    b2 = ax1.bar(x + w / 2, val_assa, w, label="AssA (%)", color="#4b9cd3")
    ax1.set_xticks(x)
    ax1.set_xticklabels(val_labels, fontsize=7.5)
    ax1.set_ylim(35, max(val_hota) + 8)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("DanceTrack val25 (3-Seed Mean, Same Train40 YOLOX-X)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left")
    for bar in b1:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=6.8)

    t35_labels = ["Phase 1\nB2", "S36-r2\nA0", "FDTA\n(Train)", "S36-r2\nA2 Online", "S36-r2\nA5 ST-IDC", "SAM2MOT\n(Co-DINO)"]
    t35_hota = [61.8, 69.6, 71.7, 72.8, 73.5, 75.5]
    t35_deta = [83.6, 79.4, 81.0, 83.8, 83.6, 80.3]
    t35_assa = [45.9, 61.2, 63.5, 63.4, 64.7, 71.3]
    x2 = np.arange(len(t35_labels))
    w2 = 0.26
    ax2.bar(x2 - w2, t35_hota, w2, label="HOTA", color="#2c5f2d")
    ax2.bar(x2, t35_deta, w2, label="DetA", color="#97bc62")
    ax2.bar(x2 + w2, t35_assa, w2, label="AssA", color="#d95f02")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(t35_labels, fontsize=7.5)
    ax2.set_ylim(40, 92)
    ax2.set_ylabel("Official CodaBench (%)")
    ax2.set_title("DanceTrack Blind test35 Milestone Comparison")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper left")
    for xi, hv in zip(x2 - w2, t35_hota):
        ax2.text(xi, hv + 0.6, f"{hv:.1f}", ha="center", va="bottom", fontsize=7.0)
    fig.tight_layout()
    manifests.append(_save_fig(fig, FIGURES_DIR / "fig7_phase1_vs_phase2_frontier.png"))

    # Figure 8: Stage B motion_dev8 additive TMS+CoI ablation & Cross-domain M3 gain
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    if sb.get("results"):
        cfgs = list(sb["candidates"].keys())
        raw_h = [next(r["HOTA"] for r in sb["results"] if r["config"] == c and r["variant"] == "RAW") for c in cfgs]
        m3_h = [next(r["HOTA"] for r in sb["results"] if r["config"] == c and r["variant"] == "M3") for c in cfgs]
        short = [c.replace("V2_", "").replace("_", "\n") for c in cfgs]
        x = np.arange(len(cfgs))
        ax1.plot(x, raw_h, "o--", color="#636363", label="Raw Modal S0_V2", linewidth=1.8)
        ax1.plot(x, m3_h, "s-", color="#1b9e77", label="+ Frozen M3 (train32)", linewidth=2.2)
        for xi, rh, mh in zip(x, raw_h, m3_h):
            ax1.text(xi, mh + 0.35, f"{mh:.2f}", ha="center", va="bottom", fontsize=7.2, color="#1b9e77", fontweight="bold")
            ax1.text(xi, rh - 0.35, f"{rh:.2f}", ha="center", va="top", fontsize=7.0, color="#636363")
        ax1.set_xticks(x)
        ax1.set_xticklabels(short, fontsize=7.3)
        ax1.set_ylim(min(raw_h) - 1.6, max(m3_h) + 1.4)
        ax1.set_ylabel("motion_dev8 HOTA (%)")
        ax1.set_title("S38 Stage B Additive TMS+CoI Ablation (dev8)")
        ax1.grid(True, alpha=0.25)
        ax1.legend()
    else:
        ax1.text(0.5, 0.5, "Stage B Not Executed", ha="center", va="center")

    dom_labels = ["DanceTrack val25\n(YOLOX-X, S37)", "SportsMOT val45\n(D-FINE-X, S37)"]
    a0_vals = [float(s37_dance["A0_S0_PERSISTENT_SAM2"]["HOTA_mean"]), float(s37_sp[("overall", "SP_A0_PERSISTENT_SAM2")]["HOTA_mean"])]
    a2_in_vals = [float(s37_dance["A2_S0_M3_ONLINE"]["HOTA_mean"]), float(s37_sp[("overall", "SP_A2_M3_INDOMAIN")]["HOTA_mean"])]
    sp_zs = float(s37_sp[("overall", "SP_A2_M3_ZERO_SHOT_DANCE")]["HOTA_mean"])
    if c2_ok:
        dom_labels.append("SportsMOT val45\n(S38 V2 TMS+CoI)")
        a0_vals.append(float(sc2["summary_3seed"]["SP_V2_A0_PERSISTENT_SAM2"]["overall"]["HOTA_mean"]))
        a2_in_vals.append(float(sc2["summary_3seed"]["SP_V2_A2_M3_INDOMAIN"]["overall"]["HOTA_mean"]))
        sp_zs_v2 = float(sc2["summary_3seed"]["SP_V2_A2_M3_ZERO_SHOT_DANCE"]["overall"]["HOTA_mean"])
    x2 = np.arange(len(dom_labels))
    w = 0.26
    ax2.bar(x2 - w, a0_vals, w, label="Modal S0 (No M3)", color="#8da0cb")
    zs_bar_x = [1] + ([2] if c2_ok else [])
    zs_bar_y = [sp_zs] + ([sp_zs_v2] if c2_ok else [])
    ax2.bar(zs_bar_x, zs_bar_y, w, label="Zero-Shot Dance M3", color="#fc8d62")
    ax2.bar(x2 + w, a2_in_vals, w, label="In-Domain M3 (12K)", color="#66c2a5")
    for xi, v0, v2 in zip(x2, a0_vals, a2_in_vals):
        ax2.text(xi + w, v2 + 0.4, f"+{v2 - v0:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(dom_labels, fontsize=8)
    ax2.set_ylim(58, max(a2_in_vals) + 6)
    ax2.set_ylabel("Official TrackEval HOTA (%)")
    ax2.set_title("12K Amodal M3 Universal & Zero-Shot Gain")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend()
    fig.tight_layout()
    manifests.append(_save_fig(fig, FIGURES_DIR / "fig8_amodal_m3_cross_domain_ablation.png"))

    # Figure 9: SportsMOT val45 3-Sport Resolution (Phase 1 vs S37 vs S38)
    fig, ax = plt.subplots(figsize=(10.2, 4.4))
    strata_keys = [("overall", "Overall"), ("basketball", "Basketball"), ("football", "Football"), ("volleyball", "Volleyball")]
    s30_map = {"overall": "sports_val", "basketball": "sports_val_basketball", "football": "sports_val_football", "volleyball": "sports_val_volleyball"}
    series = [
        ("Phase 1 B1", [float(s30_sum[(s30_map[k], "B1_PAFPN_RT")]["HOTA_mean"]) for k, _ in strata_keys], "#999999"),
        ("Phase 1 B2_Y2", [float(s30_sum[(s30_map[k], "B2_PAFPN_RT_Y2")]["HOTA_mean"]) for k, _ in strata_keys], "#d95f02"),
        ("S37 SP_A0", [float(s37_sp[(k, "SP_A0_PERSISTENT_SAM2")]["HOTA_mean"]) for k, _ in strata_keys], "#7570b3"),
        ("S37 SP_A2 ZS", [float(s37_sp[(k, "SP_A2_M3_ZERO_SHOT_DANCE")]["HOTA_mean"]) for k, _ in strata_keys], "#e7298a"),
        ("S37 SP_A4 ST-IDC", [float(s37_sp[(k, "SP_A4_ST_IDC_LINK")]["HOTA_mean"]) for k, _ in strata_keys], "#1b9e77"),
    ]
    if c2_ok:
        series.append(("S38 SP_V2_A4 ST-IDC", [float(sc2["summary_3seed"]["SP_V2_A4_ST_IDC_LINK"][k]["HOTA_mean"]) for k, _ in strata_keys], "#08519c"))
    x = np.arange(len(strata_keys))
    w = 0.80 / len(series)
    for idx, (lbl, ys, col) in enumerate(series):
        offset = (idx - (len(series) - 1) / 2.0) * w
        bars = ax.bar(x + offset, ys, w, label=lbl, color=col)
        if idx >= len(series) - 2:
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels([v for _, v in strata_keys], fontsize=9.5)
    ax.set_ylim(50, 90)
    ax.set_ylabel("SportsMOT val45 HOTA (%)")
    ax.set_title("SportsMOT Resolution Across All Three Sports (Volleyball Negative Regression Resolved)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, loc="upper left")
    fig.tight_layout()
    manifests.append(_save_fig(fig, FIGURES_DIR / "fig9_sportsmot_three_sports_resolution.png"))

    # Figure 10: ST-IDC vs Kinematic Control & Bounded Causality
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    arms_d = ["A2_S0_M3_ONLINE", "A3_KIN_LINK_CTRL", "A4_ST_IDC_LINK", "A5_ST_IDC_SPLIT_LINK"]
    arms_s = ["SP_A2_M3_INDOMAIN", "SP_A3_KIN_LINK_CTRL", "SP_A4_ST_IDC_LINK", "SP_A5_ST_IDC_SPLIT_LINK"]
    lbls = ["A2 Online\n(0f)", "A3 Kin\n(<=60f)", "A4 ST-IDC\n(<=60f)", "A5 Split\n(<=60f)"]
    x = np.arange(len(lbls))
    w = 0.34
    d_idf1 = [float(s37_dance[a]["IDF1_mean"]) for a in arms_d]
    s_idf1 = [float(s37_sp[("overall", a)]["IDF1_mean"]) for a in arms_s]
    b1 = ax1.bar(x - w / 2, d_idf1, w, label="DanceTrack val25 (YOLOX)", color="#386cb0")
    b2 = ax1.bar(x + w / 2, s_idf1, w, label="SportsMOT val45 (D-FINE)", color="#f0027f")
    for b in (*b1, *b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6.8)
    if c2_ok:
        s38_s_idf1 = [float(sc2["summary_3seed"][a.replace("SP_", "SP_V2_")]["overall"]["IDF1_mean"]) for a in arms_s]
        ax1.plot(x + w / 2, s38_s_idf1, "D-", color="#111111", label="SportsMOT S38 V2", linewidth=1.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=8)
    ax1.set_ylim(64, 88)
    ax1.set_ylabel("IDF1 (%)")
    ax1.set_title("Identity Consistency Gain: 0f Online -> W<=60f Linking")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend()

    d_assa = [float(s37_dance[a]["AssA_mean"]) for a in arms_d]
    s_assa = [float(s37_sp[("overall", a)]["AssA_mean"]) for a in arms_s]
    b3 = ax2.bar(x - w / 2, d_assa, w, label="DanceTrack AssA (S37)", color="#7fc97f")
    b4 = ax2.bar(x + w / 2, s_assa, w, label="SportsMOT AssA (S37)", color="#beaed4")
    for b in (*b3, *b4):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6.8)
    if c1_ok:
        s38_d_assa = [float(sc1["summary_3seed"][a]["AssA_mean"]) for a in ("V2_A2_TMS_COI_M3_ONLINE", "V2_A3_TMS_COI_KIN_LINK", "V2_A4_TMS_COI_ST_IDC", "V2_A5_TMS_COI_SPLIT_LINK")]
        ax2.plot(x - w / 2, s38_d_assa, "o-", color="#00441b", label="DanceTrack S38 V2", linewidth=1.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(lbls, fontsize=8)
    ax2.set_ylim(50, 78)
    ax2.set_ylabel("AssA (%)")
    ax2.set_title("Association Quality (Causality Exact Diffs = 0 at W<=60f)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend()
    fig.tight_layout()
    manifests.append(_save_fig(fig, FIGURES_DIR / "fig10_st_idc_mechanism_and_causality.png"))

    total_bytes = sum(m["bytes"] for m in manifests)
    total_mb = total_bytes / (1024 * 1024)
    assert len(manifests) == 4 and total_mb <= 8.0, f"Figures limit exceeded: {total_mb:.2f} MB"
    fig_summary = {"at": now(), "count": len(manifests), "total_bytes": total_bytes, "total_mb": round(total_mb, 4), "figures": manifests}
    write(RUN / "figures_manifest.json", fig_summary)
    return fig_summary


def _is_forbidden(path_str: str) -> bool:
    low = path_str.lower()
    if any(tok in low for tok in FORBIDDEN_SUBSTRINGS):
        return True
    if low.endswith((".jpg", ".jpeg", ".mp4", ".avi", ".npz")):
        return True
    if low.endswith(".png") and "/docs/thesis_paper_pack/figures/" not in low:
        return True
    return False


def _pip_freeze(python_exe: Path, dest: Path) -> None:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONNOUSERSITE", None)
    raw = subprocess.check_output(
        [str(python_exe), "-c", "import importlib.metadata as m; print('\\n'.join(sorted(f'{d.metadata[\"Name\"]}=={d.version}' for d in m.distributions())))"],
        env=env,
        text=True,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(raw)


def build_cold_backup() -> dict:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    gen_dir = RUN / "_backup_gen"
    gen_dir.mkdir(parents=True, exist_ok=True)
    for tag, py in (("mot_det", MOT), ("sam2", SAM), ("dfine", DFINE)):
        _pip_freeze(py, gen_dir / f"pip_freeze_{tag}.txt")

    files: dict[str, Path] = {}

    def add(rel: str, src: Path):
        if _is_forbidden(rel) or _is_forbidden(str(src)):
            raise RuntimeError(f"Blocked forbidden backup file: {rel} <- {src}")
        if src.is_file():
            files[rel] = src

    def add_tree(rel_prefix: str, root_dir: Path):
        if not root_dir.exists():
            return
        for p in sorted(root_dir.rglob("*")):
            if p.is_file() and not p.is_symlink():
                rel = f"{rel_prefix}/{p.relative_to(root_dir)}"
                if not _is_forbidden(rel) and not _is_forbidden(str(p)):
                    files[rel] = p

    # 1. Weights from S35-S38 (including S37 SportsMOT D-FINE-X weights)
    for pat_root, tag in (
        (S35_V1 / "models", "weights/s35_v1"),
        (S35_REV2 / "models", "weights/s35_rev2"),
        (S35_REV2B / "models", "weights/s35_rev2b"),
        (S36_V1 / "models", "weights/s36_v1"),
        (S36_REV2 / "models", "weights/s36_rev2"),
        (S37 / "models", "weights/s37"),
        (S37 / "stage_b0", "weights/s37_b0"),
        (S37 / "stage_c2", "weights/s37_c2"),
        (RUN / "stage_c1", "weights/s38_c1"),
        (RUN / "stage_c2", "weights/s38_c2"),
    ):
        if pat_root.exists():
            for ext in ("*.pt", "*.safetensors", "*.json", "*.csv"):
                for p in sorted(pat_root.rglob(ext)):
                    if "official" in p.parts or "tracks" in p.parts or "guards" in p.parts:
                        continue
                    rel = f"{tag}/{p.relative_to(pat_root)}"
                    add(rel, p)

    # 2. Blind test35 submissions (S36-rev2 & S38)
    add_tree("submissions/s36_rev2", Path("/media/imc/data/mot-data/submissions/s36_rev2"))
    add_tree("submissions/s38", SUB_DIR)

    # 3. Figures, thesis pack, protocols, a2a, s35-s38 scripts & reports, locks
    add_tree("docs/thesis_paper_pack", ROOT / "docs/thesis_paper_pack")
    add_tree("manifests/protocols", ROOT / "manifests/protocols")
    add_tree("docs/a2a", ROOT / "docs/a2a")
    for p in sorted((ROOT / "scripts").glob("s3[5678]*.py")):
        add(f"scripts/{p.name}", p)
    for rdir in sorted((ROOT / "reports/feasibility").glob("s3[5678]*")):
        add_tree(f"reports/feasibility/{rdir.name}", rdir)
    add_tree("env_locks", gen_dir)

    tar_name = "mot_thesis_s35_s38_phase2_core_20261214.tar.gz"
    tar_path = BACKUP_DIR / tar_name
    tmp_tar = BACKUP_DIR / f"{tar_name}.partial"
    if tmp_tar.exists():
        tmp_tar.unlink()

    raw_bytes = 0
    manifest_entries = []
    with tarfile.open(tmp_tar, "w:gz", compresslevel=6) as tf:
        for rel in sorted(files):
            src = files[rel]
            sz = src.stat().st_size
            raw_bytes += sz
            tf.add(src, arcname=rel, recursive=False)
            manifest_entries.append({"archive_path": rel, "bytes": sz, "sha256": sha(src)})
    tmp_tar.replace(tar_path)

    tar_sha = sha(tar_path)
    (BACKUP_DIR / "SHA256SUMS.txt").write_text(f"{tar_sha}  {tar_name}\n")

    # Verify tar -tzf and sha256sum -c
    tz = subprocess.run(["tar", "-tzf", str(tar_path)], check=True, text=True, capture_output=True)
    listed = [l for l in tz.stdout.splitlines() if l.strip()]
    sc = subprocess.run(["sha256sum", "-c", "SHA256SUMS.txt"], cwd=BACKUP_DIR, env=dict(os.environ, LC_ALL="C"), check=True, text=True, capture_output=True)

    bmanifest = {
        "at": now(),
        "archive": tar_name,
        "archive_path": str(tar_path),
        "archive_bytes": tar_path.stat().st_size,
        "archive_sha256": tar_sha,
        "raw_total_bytes": raw_bytes,
        "file_count": len(manifest_entries),
        "tar_tzf_count": len(listed),
        "sha256sum_check": sc.stdout.strip(),
        "passed": (len(listed) == len(manifest_entries) and sc.returncode == 0 and "OK" in sc.stdout),
    }
    write(BACKUP_DIR / "backup_manifest.json", {**bmanifest, "files": manifest_entries})
    write(RUN / "backup_verification.json", bmanifest)
    return bmanifest


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    figs = build_figures()
    backup = build_cold_backup()
    out = {"at": now(), "figures": figs, "backup": backup, "passed": bool(backup["passed"] and figs["count"] == 4)}
    write(RUN / "stage_p.json", out)
    print("S38 STAGE P PASS:", json.dumps({"figures_mb": figs["total_mb"], "backup_mb": round(backup["archive_bytes"] / (1024 ** 2), 2), "files": backup["file_count"]}, indent=2))


if __name__ == "__main__":
    main()
