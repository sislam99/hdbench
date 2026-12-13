"""SPATCH supplementary maps from maps.parquet (cluster extraction).

Usage:
    python scripts/figures_supp_spatch.py <maps.parquet> <metrics.csv> <out dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.metrics import normalized_mutual_info_score as nmi

M = pd.read_parquet(sys.argv[1]); OUT = Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).parent))
from si_style import C_LEVEL, save_png  # noqa: E402  (Arial, main-figure type scale)
LEVEL_TAG = {"units": ("Cells / bins", C_LEVEL["cells"], "k"), "superspot_g2": ("SuperSpot γ2", C_LEVEL["γ2"], "k"),
             "superspot_g5": ("SuperSpot γ5", C_LEVEL["γ5"], "white")}
from _gridimg import bin_rc, imshow_bins, snap_to_grid
from matplotlib.colors import to_rgba
_r, _c = bin_rc(M.index); M = snap_to_grid(M, _r, _c, M.x.to_numpy(), M.y.to_numpy(), 1.0)
xy = M[["x", "y"]].to_numpy()
sub = np.arange(len(M))
SEGS = [("grid8um", "8 µm grid"), ("bin2cell", "Bin2cell"), ("enact_area", "ENACT"), ("enact_area_exp4um", "ENACT +4 µm")]
SETS = [("units", "Cells / bins"), ("superspot_g2", "SuperSpot γ2"), ("superspot_g5", "SuperSpot γ5")]
caps = {}


def clean(ax):
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


for tf, prot, plabel in [("CDX2", "codex_Pan-Cytokeratin", "Pan-cytokeratin (CODEX)"), ("TWIST1", "codex_SMA", "SMA (CODEX)"),
                         ("SPI1", "codex_CD68", "CD68 (CODEX)")]:
    fig, axs = plt.subplots(3, 5, figsize=(8.4, 5.4)); plt.subplots_adjust(wspace=0.22, hspace=0.18)
    for r in range(3):
        axs[r, 0].set_axis_off()
        b_ = axs[r, 0].get_position(); axs[r, 0].set_position([b_.x0 - 0.045, b_.y0, b_.width, b_.height])  # room for row labels
    pv = M[prot].to_numpy(); lo, hi = np.nanpercentile(pv, [2, 98])
    axs[0, 0].set_axis_on(); imshow_bins(axs[0, 0], xy[sub, 0], xy[sub, 1], pv[sub], 1.0, cmap="magma", vmin=lo, vmax=hi); clean(axs[0, 0])
    axs[0, 0].text(0.5, -0.05, plabel + "\nadjacent section", transform=axs[0, 0].transAxes, ha="center", va="top", fontsize=6.5)
    cols = [f"{a}__{s}__{tf}" for a, _ in SEGS for s, _ in SETS]
    allv = np.concatenate([M[c].dropna().to_numpy() for c in cols]); vm = np.percentile(np.abs(allv), 98)
    for c, (a, al) in enumerate(SEGS, 1):
        for r, (s, sl) in enumerate(SETS):
            v = M[f"{a}__{s}__{tf}"].to_numpy(); ok = np.isfinite(v) & np.isfinite(pv)
            sc_ = imshow_bins(axs[r, c], xy[sub, 0], xy[sub, 1], v[sub], 1.0, cmap="RdBu_r", vmin=-vm, vmax=vm); clean(axs[r, c])
            axs[r, c].text(0.5, -0.03, f"ρ = {spearmanr(v[ok], pv[ok])[0]:.2f}", transform=axs[r, c].transAxes, ha="center", va="top", fontsize=6.5)
            if r == 0:
                axs[r, c].set_title(al, fontweight="bold", fontsize=7.5)
            if c == 1:
                axs[r, c].text(-0.05, 0.5, LEVEL_TAG[s][0], transform=axs[r, c].transAxes, rotation=90, ha="right", va="center",
                               fontsize=7.5, fontweight="bold", color="k")
    cb = fig.colorbar(sc_, ax=axs[:, 1:], fraction=0.015, pad=0.01); cb.set_label(f"{tf} activity")
    fn = f"S_spatch_{tf}"; save_png(fig, OUT / f"{fn}.png", dpi=250)
    caps[fn] = (f"**Supplementary Figure | SPATCH colorectal adenocarcinoma (Visium HD FFPE, independent lab), whole slide: {tf} activity "
                f"against {plabel}.** Left, CODEX protein on the adjacent section (registered by SPATCH; mean within 8 µm). Columns: four "
                "segmentation strategies; rows: cells, SuperSpot γ = 2 and γ = 5. Spearman ρ with the protein under each map; shared colour scale.")
    print("saved", fn)

# domains with n = #niches
niche = M.truth_region.astype(object).to_numpy(); ok = pd.notna(niche)
names = sorted(set(niche[ok])); NC = {n: matplotlib.colors.to_hex(c) for n, c in zip(names, plt.cm.tab10(np.arange(len(names))))}
fig, axs = plt.subplots(1, 3, figsize=(8.0, 3.2)); plt.subplots_adjust(wspace=0.08)
s2 = np.arange(len(M))[ok]
imshow_bins(axs[0], xy[s2, 0], xy[s2, 1], np.array([to_rgba(NC[n]) for n in niche[s2]]), 1.0); clean(axs[0])
axs[0].set_title("CODEX niches", fontweight="bold", fontsize=7.5)
for j, (s, t) in enumerate([("units", "ENACT +4 µm cells"), ("superspot_g5", "ENACT +4 µm, SuperSpot γ5")], 1):
    d = M[f"enact_area_exp4um__{s}__domain_k"].astype(object).to_numpy(); o = ok & pd.notna(d)
    ct = pd.crosstab(d[o], niche[o]); rr, cc = linear_sum_assignment(-ct.to_numpy())
    mp = {ct.index[a]: NC[ct.columns[b]] for a, b in zip(rr, cc)}
    s3 = np.arange(len(M))[o]
    imshow_bins(axs[j], xy[s3, 0], xy[s3, 1], np.array([to_rgba(mp.get(x, "#d0d0d0")) for x in d[s3]]), 1.0)
    clean(axs[j]); axs[j].set_title(t, fontweight="bold", fontsize=7.5)
    axs[j].text(0.5, -0.03, f"Leiden (smoothed PCA), {len(names)} domains: NMI = {nmi(niche[o].astype(str), d[o].astype(str)):.2f}",
                transform=axs[j].transAxes, ha="center", va="top", fontsize=6.5)
fig.legend(handles=[Patch(color=NC[n], label=n.replace("niche_", "niche ")) for n in names], ncol=8, loc="lower center", bbox_to_anchor=(0.5, 0.02), fontsize=6.5,
           handlelength=1, handleheight=1)
save_png(fig, OUT / "S_spatch_domains.png", dpi=250)
caps["S_spatch_domains"] = ("**Supplementary Figure | SPATCH whole slide: spatial domains against CODEX niches.** Leiden (smoothed PCA) domains for ENACT +4 µm cells and SuperSpot γ = 5 metaspots, re-run with "
                            "as many domains as CODEX niches (8) and coloured by their best-matching niche (Hungarian assignment).")
if False:
    pass
print("done")
