"""Supplementary figure: random-regulon permutation null (1,000 random target sets per TF).

Usage:
    python scripts/figures_perm.py <perm_regulons_all.csv> <out dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

A = pd.read_csv(sys.argv[1]); OUT = Path(sys.argv[2])
sys.path.insert(0, str(Path(__file__).parent))
from si_style import C_LEVEL, MAROON, letter, save_png  # noqa: E402
ORD = ["P1", "P2", "P5", "tonsil", "spatch"]; LAB = {"P2": "CRC P2", "P1": "CRC P1", "P5": "CRC P5", "tonsil": "Tonsil", "spatch": "SPATCH colon"}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[3, 2])); plt.subplots_adjust(wspace=0.5)
ax = axs[0]; q = A[A.stat == "AUROC"]
for i, sl in enumerate(ORD):
    for j, (s, c, lab) in enumerate((("units", C_LEVEL["cells"], "Cells"), ("superspot_g2", C_LEVEL["γ2"], "SuperSpot γ2"))):
        z = q[(q.slide == sl) & (q.set == s)].z.to_numpy()
        x = i + (j - 0.5) * 0.44 + np.random.default_rng(i * 10 + j).uniform(-0.06, 0.06, len(z))
        ax.scatter(x, z, s=9, color=c, edgecolor="#555555", lw=0.3, label=lab if i == 0 else None, zorder=3)
        ax.text(i + (j - 0.5) * 0.44, -3.9 - 0.85 * j, f"{(q[(q.slide == sl) & (q.set == s)].p_perm < 0.05).sum()}/{len(z)}", ha="center", fontsize=6.5)
ax.axhline(1.645, color=MAROON, lw=0.8, ls="--"); ax.text(1.01, 1.645, "p = 0.05", fontsize=6.5, ha="left", va="center", color=MAROON,
                                                  transform=ax.get_yaxis_transform(), clip_on=False)
ax.set_xticks(range(len(ORD)), [LAB[s] for s in ORD]); ax.set_ylabel("Marker-TF AUROC, z-score\nvs random regulons"); ax.set_ylim(-5.4, None)
ax.set_xlim(-0.55, len(ORD) - 0.45)
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, handletextpad=0.2, columnspacing=1.0); letter(ax, "a", -0.13, 1.02)   # legend: one row above the axes, level with b
ax = axs[1]; p = A[A.stat == "rho_protein"].copy(); p["lab"] = p.tf + "–" + p.tf.map({"PAX5": "CD20", "CDX2": "PanCK", "TWIST1": "SMA", "SPI1": "CD68"})
p = p[p.set == "units"].reset_index(drop=True)
for i, r in p.iterrows():
    ax.plot([r.null_mean, r.null_q95], [i, i], color="#bdbdbd", lw=4, solid_capstyle="butt")
    ax.scatter(r.observed, i, color=MAROON, s=18, zorder=3)
    ax.text(r.observed + 0.02, i, f"p = {r.p_perm:.3f}", va="center", fontsize=6.5)
ax.set_yticks(range(len(p)), p.lab + "\n(" + p.slide.map(LAB) + ")"); ax.set_xlabel("TF activity vs protein, Spearman ρ"); ax.set_xlim(-0.05, 0.62)
from matplotlib.lines import Line2D  # noqa: E402
ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=4.5, color=MAROON, label="observed"),
                   Line2D([], [], color="#bdbdbd", lw=4, label="null (mean to 95th pct.)")], loc="lower right", bbox_to_anchor=(1.02, 1.0),
          ncol=2, handlelength=1.2, columnspacing=0.8)
letter(ax, "b", -0.5, 1.02)
save_png(fig, OUT / "S_perm_regulons.png")
cap = ("**Supplementary Figure | Real regulons beat random gene sets.** For each marker TF, its CollecTRI weights were assigned to "
       "random expressed genes 1,000 times and ULM was recomputed exactly as in hdbench. **a**, z-score of the observed AUROC (TF "
       "activity for its expected cell type) against this null, ENACT +4 µm cells (grey) and SuperSpot γ = 2 metaspots (light blue); dashed line, p = 0.05; numbers "
       "give TFs with permutation p < 0.05. **b**, Spearman ρ of TF activity with protein (maroon) against the null (grey bar: mean to 95th "
       "percentile), single cells. In CRC 57 of 63 marker TFs (cells) and 60 of 63 (SuperSpot γ = 2) beat random regulons; all four "
       "TF–protein pairs do. T-cell TFs in tonsil sit at the null, so their failure reflects the data (sparse T-cell transcripts at "
       "this depth), not the scoring method.")
with open(OUT / "captions.md", "a") as fh:
    fh.write("\n\n`S_perm_regulons.png` — " + cap + "\n")
