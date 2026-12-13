"""Pooling gain versus sequencing depth across the five whole slides (ENACT +4 um cells -> SuperSpot g2 / g5).

Usage:
    python scripts/figures_depth_rule.py <out dir>
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
U = Path(os.environ.get("HDBENCH_DATA_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).parent))
from si_style import ZERO, C_SLIDE, letter, save_png  # noqa: E402
S = [("CRC P1", U / "Metaspot_visium_HD/hdbench/runs/crc_p1_wholeslide/slide_eval/metrics.csv", C_SLIDE["CRC P1"], "o", "RCTD cell type"),
     ("CRC P2", U / "Metaspot_visium_HD/hdbench/runs/crc_wholeslide/slide_eval/metrics.csv", C_SLIDE["CRC P2"], "o", "RCTD cell type"),
     ("CRC P5", U / "Metaspot_visium_HD/hdbench/runs/crc_p5_wholeslide/slide_eval/metrics.csv", C_SLIDE["CRC P5"], "o", "RCTD cell type"),
     ("Tonsil", U / "hd_tonsil_if/runs/wholeslide/slide_eval/metrics.csv", C_SLIDE["Tonsil"], "s", "same-section IF class"),
     ("SPATCH colon", U / "hd_spatch_coad/runs/slide_eval/metrics.csv", C_SLIDE["SPATCH colon"], "^", "CODEX cell type")]
PAN = [("TF_class_bal_acc", "", "Δ cell-type accuracy"),
       ("TF_region_bal_acc", "", "Δ tissue-region accuracy"),
       ("median_marker_TF_AUROC", "", "Δ marker-TF AUROC")]
rows = []
for name, f, col, mk, truth in S:
    m = pd.read_csv(f).set_index(["arm", "set"]).loc["enact_area_exp4um"]
    for met, _, _ in PAN:
        for g in (2, 5):
            rows.append(dict(sample=name, depth=m.loc["units", "median_genes"], metric=met, gamma=g,
                             delta=m.loc[f"superspot_g{g}", met] - m.loc["units", met], col=col, mk=mk, truth=truth))
D = pd.DataFrame(rows); D.to_csv(OUT / "depth_rule.csv", index=False)
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.5)); plt.subplots_adjust(wspace=0.45)
for ax, (met, t, yl) in zip(axs, PAN):
    q = D[D.metric == met]
    for s, g in q.groupby("sample", sort=False):
        g = g.set_index("gamma")
        ax.plot([g.depth.iloc[0]] * 2, [g.loc[2, "delta"], g.loc[5, "delta"]], color=g.col.iloc[0], lw=0.8, alpha=0.6)
        ax.scatter(g.depth.iloc[0], g.loc[2, "delta"], color=g.col.iloc[0], marker=g.mk.iloc[0], s=22, facecolors="white", linewidths=1.1)
        ax.scatter(g.depth.iloc[0], g.loc[5, "delta"], color=g.col.iloc[0], marker=g.mk.iloc[0], s=22)
    lo_, hi_ = ax.get_ylim()
    if lo_ >= -0.02 * (hi_ - lo_):
        ax.set_ylim(-0.06 * (hi_ - lo_), hi_)       # pad below 0 so the zero line and points at 0 stay visible
    ax.axhline(0, **ZERO)   # 0 = no difference
    ax.set_ylabel(yl + "\n(SuperSpot − single cells)"); ax.set_xlabel("Median genes per cell")
for k, L in enumerate("abc"):
    letter(axs[k], L, -0.36, 1.02)
from matplotlib.lines import Line2D
h = [Line2D([], [], color=c, marker=mk, ls="", label=n) for n, _, c, mk, _ in S]
h += [Line2D([], [], color="grey", marker="o", ls="", markerfacecolor="white", label="γ = 2"), Line2D([], [], color="grey", marker="o", ls="", label="γ = 5")]
fig.legend(handles=h, ncol=7, loc="upper center", bbox_to_anchor=(0.5, 1.1), columnspacing=1.2, handletextpad=0.3)
save_png(fig, OUT / "Fig_depth_rule.png")
(OUT / "Fig_depth_rule_caption.md").write_text(
    "**Figure | How much pooling helps depends on how many genes a cell captures.** Five whole Visium HD slides, ENACT +4 µm "
    "cells pooled into SuperSpot metaspots (open symbols γ = 2, filled γ = 5; a line joins the two). x: median genes per "
    "single cell. y: change against single cells in **a**, balanced accuracy of predicting the cell type (CRC: 10x RCTD; "
    "tonsil: same-section IF class; SPATCH: CODEX cell type), **b**, the tissue region (CRC P2: pathologist; P1/P5: RCTD "
    "compartments; tonsil: IF regions; SPATCH: CODEX niches) and **c**, the median marker-TF AUROC. Pooling always helps "
    "region-level readouts, but it costs cell-type resolution in the deeper CRC slides (P2 and P5, ~450–600 genes) and much "
    "less in the shallow CRC P1 (~200 genes), while the shallow tonsil gains. Within one tissue and one reference (CRC P1, P5, "
    "P2) the cell-level cost grows with depth. Truths differ between tissues, so cross-tissue points are indicative only.\n")
print(D[D.metric == "TF_class_bal_acc"].round(3).to_string())
