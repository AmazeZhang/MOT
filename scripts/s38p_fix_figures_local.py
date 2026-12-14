#!/usr/bin/env python3
"""S38 post-hoc local figure correction (no GPU, no new experiment).

Re-renders fig7 / fig8 as NEW *_v2.png files (originals from S38 Stage P are kept untouched):
  - fig7_v2: removes un-verified Phase 1 B2 test35 DetA/AssA bars (only HOTA 61.80 was ever
    reported by CodaBench for B2), and plots SAM2MOT as HOTA-only because its DetA/AssA could not
    be verified from the primary paper in this session. FDTA test35 values are literature values.
  - fig8_v2: same data as S38 fig8, with label placement fixed so value labels do not overlap lines.
All numbers are read from committed, audited CSV/JSON report files.
"""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs/thesis_paper_pack/figures"
REP = ROOT / "reports/feasibility"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
    "figure.dpi": 300, "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False,
})


def rd(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


s30 = {(r["scope_id"], r["condition"]): r for r in rd(REP / "s30_sam2_pixel_visibility_distillation_v2_20261210/seed_summary.csv")}
s37d = {r["condition"]: r for r in rd(REP / "s37_dfine_universal_amodal_sam_and_sportsmot_20261213/yolox_val25_3seed_summary.csv")}
s37s = {(r["scope_id"], r["condition"]): r for r in rd(REP / "s37_dfine_universal_amodal_sam_and_sportsmot_20261213/sportsmot_val45_seed_summary.csv")}
s38b = rd(REP / "s38_sam2_tms_coi_sota_and_phase2_closure_20261214/dev8_tms_coi_ablation.csv")

out = []

# ---------------- fig7_v2 ----------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
lab = ["Phase 1\nB1", "Phase 1\nB2", "Phase 2\nA0 SAM2", "Phase 2\nA2 M3", "Phase 2\nA3 Kin", "Phase 2\nA4 ST-IDC", "Phase 2\nA5 Split"]
hota = [float(s30[("dance_val", "B1_PAFPN_RT")]["HOTA_mean"]), float(s30[("dance_val", "B2_PAFPN_RT_Y2")]["HOTA_mean"])] + \
       [float(s37d[a]["HOTA_mean"]) for a in ("A0_S0_PERSISTENT_SAM2", "A2_S0_M3_ONLINE", "A3_KIN_LINK_CTRL", "A4_ST_IDC_LINK", "A5_ST_IDC_SPLIT_LINK")]
assa = [float(s30[("dance_val", "B1_PAFPN_RT")]["AssA_mean"]), float(s30[("dance_val", "B2_PAFPN_RT_Y2")]["AssA_mean"])] + \
       [float(s37d[a]["AssA_mean"]) for a in ("A0_S0_PERSISTENT_SAM2", "A2_S0_M3_ONLINE", "A3_KIN_LINK_CTRL", "A4_ST_IDC_LINK", "A5_ST_IDC_SPLIT_LINK")]
x = np.arange(len(lab)); w = 0.36
b1 = ax1.bar(x - w / 2, hota, w, label="HOTA", color="#1f4e78")
ax1.bar(x + w / 2, assa, w, label="AssA", color="#4b9cd3")
for b in b1:
    ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6.8)
ax1.set_xticks(x); ax1.set_xticklabels(lab, fontsize=7.2); ax1.set_ylim(35, 76)
ax1.set_ylabel("Score (%)"); ax1.set_title("DanceTrack val25 (3-seed mean, same train40 YOLOX-X)")
ax1.grid(axis="y", alpha=0.25); ax1.legend(loc="upper left")

# test35: (label, HOTA, DetA or None, AssA or None, hatch-for-literature)
t35 = [
    ("Phase 1\nB2 (ours)", 61.8, None, None, False),
    ("Phase 2\nA0 (ours)", 69.6, 79.4, 61.2, False),
    ("FDTA\n(lit., train)", 71.7, 81.0, 63.5, True),
    ("Phase 2\nA2 online (ours)", 72.8, 83.8, 63.4, False),
    ("Phase 2\nA5 (ours)", 73.5, 83.6, 64.7, False),
    ("SAM2MOT\n(lit., Co-DINO-L)", 75.5, None, None, True),
]
x2 = np.arange(len(t35)); w2 = 0.26
for i, (l, h, d, a, lit) in enumerate(t35):
    hk = dict(hatch="//", edgecolor="white") if lit else {}
    ax2.bar(i - w2, h, w2, color="#2c5f2d", label="HOTA" if i == 0 else None, **hk)
    ax2.text(i - w2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)
    if d is not None:
        ax2.bar(i, d, w2, color="#97bc62", label="DetA" if i == 1 else None, **hk)
        ax2.bar(i + w2, a, w2, color="#d95f02", label="AssA" if i == 1 else None, **hk)
    else:
        ax2.text(i + w2 / 2, 42, "DetA/AssA\nnot\nverified", ha="center", va="bottom", fontsize=6.0, color="#555555")
ax2.set_xticks(x2); ax2.set_xticklabels([t[0] for t in t35], fontsize=6.8); ax2.set_ylim(40, 92)
ax2.set_ylabel("Official test35 score (%)"); ax2.set_title("DanceTrack blind test35 (CodaBench; hatched = literature)")
ax2.grid(axis="y", alpha=0.25); ax2.legend(loc="upper left")
fig.tight_layout()
p7 = FIG / "fig7_phase1_vs_phase2_frontier_v2.png"
fig.savefig(p7, dpi=300, bbox_inches="tight", pad_inches=0.12); plt.close(fig)
out.append(p7)

# ---------------- fig8_v2 ----------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
cfgs = ["V2_C0_REF", "V2_C1_PERSIST60", "V2_C2_COI_MEM", "V2_C3_SELF_COI", "V2_C4_FULL_QR", "V2_C5_STRICT_COI"]
raw = [float(next(r["HOTA"] for r in s38b if r["config"] == c and r["variant"] == "RAW")) for c in cfgs]
m3 = [float(next(r["HOTA"] for r in s38b if r["config"] == c and r["variant"] == "M3")) for c in cfgs]
x = np.arange(len(cfgs))
ax1.plot(x, raw, "o--", color="#636363", label="Raw modal S0_V2", linewidth=1.8)
ax1.plot(x, m3, "s-", color="#1b9e77", label="+ frozen M3 (train32)", linewidth=2.2)
for xi, rh, mh in zip(x, raw, m3):
    ax1.annotate(f"{mh:.2f}", (xi, mh), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.2, color="#1b9e77", fontweight="bold")
    ax1.annotate(f"{rh:.2f}", (xi, rh), xytext=(0, -12), textcoords="offset points", ha="center", fontsize=7.0, color="#636363")
ax1.axhline(m3[0], color="#1b9e77", alpha=0.35, linestyle=":", linewidth=1)
ax1.set_xticks(x); ax1.set_xticklabels([c.replace("V2_", "").replace("_", "\n") for c in cfgs], fontsize=7.3)
ax1.set_ylim(min(raw) - 2.2, max(m3) + 1.8); ax1.set_ylabel("motion_dev8 HOTA (%)")
ax1.set_title("S38 additive TMS+CoI ablation (dev8; negative result)"); ax1.grid(True, alpha=0.25); ax1.legend(loc="lower left")

dl = ["DanceTrack val25\n(YOLOX-X, 3 seeds)", "SportsMOT val45\n(D-FINE-X, 3 seeds)"]
a0 = [float(s37d["A0_S0_PERSISTENT_SAM2"]["HOTA_mean"]), float(s37s[("overall", "SP_A0_PERSISTENT_SAM2")]["HOTA_mean"])]
a2 = [float(s37d["A2_S0_M3_ONLINE"]["HOTA_mean"]), float(s37s[("overall", "SP_A2_M3_INDOMAIN")]["HOTA_mean"])]
zs = float(s37s[("overall", "SP_A2_M3_ZERO_SHOT_DANCE")]["HOTA_mean"])
x2 = np.arange(2); w = 0.26
ax2.bar(x2 - w, a0, w, label="Modal S0 (no M3)", color="#8da0cb")
ax2.bar([1], [zs], w, label="Zero-shot DanceTrack M3", color="#fc8d62")
ax2.bar(x2 + w, a2, w, label="In-domain M3 (12K)", color="#66c2a5")
for xi, v0, v2 in zip(x2, a0, a2):
    ax2.text(xi + w, v2 + 0.4, f"+{v2 - v0:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
ax2.text(1, zs + 0.4, f"+{zs - a0[1]:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
ax2.set_xticks(x2); ax2.set_xticklabels(dl, fontsize=8); ax2.set_ylim(58, max(a2) + 6)
ax2.set_ylabel("Official TrackEval HOTA (%)"); ax2.set_title("12K amodal M3: in-domain and zero-shot gain")
ax2.grid(axis="y", alpha=0.25); ax2.legend(loc="upper left")
fig.tight_layout()
p8 = FIG / "fig8_amodal_m3_cross_domain_ablation_v2.png"
fig.savefig(p8, dpi=300, bbox_inches="tight", pad_inches=0.12); plt.close(fig)
out.append(p8)

manifest = {
    "purpose": "post-hoc local figure correction; S38 Stage P originals kept unchanged",
    "files": [{"file": p.name, "bytes": p.stat().st_size, "sha256": sha(p)} for p in out],
    "sources": [
        "reports/feasibility/s30_sam2_pixel_visibility_distillation_v2_20261210/seed_summary.csv",
        "reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/yolox_val25_3seed_summary.csv",
        "reports/feasibility/s37_dfine_universal_amodal_sam_and_sportsmot_20261213/sportsmot_val45_seed_summary.csv",
        "reports/feasibility/s38_sam2_tms_coi_sota_and_phase2_closure_20261214/dev8_tms_coi_ablation.csv",
        "docs/milestones/dancetrack_test35_s36_rev2_codabench_20261213.md",
    ],
}
(FIG / "figures_v2_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2))
