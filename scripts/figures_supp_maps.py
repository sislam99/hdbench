"""Supplementary whole-slide maps: P5 tumour vs matched normal, edge zooms per sample, graining in P5.

python scripts/figures_supp_maps.py <maps dir (maps_<label>.parquet)> <out dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

MD = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).parent))
from si_style import GAP, save_png  # noqa: E402  (Arial, main-figure type scale)
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
LAB = {"tumour_P5": "CRC P5", "normal_P5": "Normal colon P5", "tumour_P2": "CRC P2", "tumour_P1": "CRC P1"}
LR_T = "SPP1" + GAP + "CD44"
M = {k: pd.read_parquet(MD / f"maps_{k}.parquet") for k in LAB}
sys.path.insert(0, str(Path(__file__).parent))
from _gridimg import bin_rc, imshow_bins, snap_to_grid
for _k, _m in M.items():
    _r, _c = bin_rc(_m.index); _p = 8 / _m.um_per_px.iloc[0]
    M[_k] = snap_to_grid(_m, _r, _c, _m.x.to_numpy(), _m.y.to_numpy(), _p); M[_k]["pitch"] = _p
for _m in M.values():
    for _s in ("units", "superspot_g2", "superspot_g5"):
        if f"{_s}__SPP1^CD44" not in _m:
            _m[f"{_s}__SPP1^CD44"] = np.nan          # not testable: SPP1 or CD44 too sparse on this slide
EPI = ListedColormap(["#efe6d2", "#3b6fb6"])
EPI_LEG = [Patch(color="#3b6fb6", label="Epithelium"), Patch(color="#efe6d2", label="Other tissue")]
caps = {}


def clean(ax):
    ax.set_aspect("equal")
    if ax.get_ylim()[0] < ax.get_ylim()[1]:
        ax.invert_yaxis()
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def scalebar(ax, m, um, label, corner="left"):
    px = um / m.um_per_px.iloc[0]
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()     # y inverted: y0 > y1
    if corner == "below":      # off the tissue: just under the map's lower right corner, label to its left
        xs = x1 - px; ys = y0 + 0.035 * (y0 - y1)
        ax.plot([xs, xs + px], [ys, ys], color="k", lw=1.5, solid_capstyle="butt", clip_on=False)
        ax.text(xs - 0.02 * (x1 - x0), ys, label, ha="right", va="center", fontsize=6.5, clip_on=False)
        return
    xs = x0 + 0.05 * (x1 - x0) if corner == "left" else x1 - 0.05 * (x1 - x0) - px; ys = y0 - 0.04 * (y0 - y1)
    ax.plot([xs, xs + px], [ys, ys], color="k", lw=1.5, solid_capstyle="butt")
    ax.text(xs + px / 2, ys - 0.015 * (y0 - y1), label, ha="center", va="bottom", fontsize=6.5)


def panel(ax, m, col, cmap, vmin, vmax, s=0.12, step=2, mask=None):
    q = m if mask is None else m[mask]
    P = q.pitch.iloc[0]
    if col != "epi" and q[col].isna().all():
        imshow_bins(ax, q.x, q.y, np.tile([0.9, 0.9, 0.9, 1.0], (len(q), 1)), P)
        ax.text(0.5, 0.5, "not testable\n(ligand/receptor\ntoo sparse)", transform=ax.transAxes, ha="center", va="center", fontsize=6.5)
        return None
    if col == "epi":
        return imshow_bins(ax, q.x, q.y, q.epi.astype(float), P, cmap=EPI, vmin=0, vmax=1)
    return imshow_bins(ax, q.x, q.y, q[col].to_numpy(float), P, cmap=cmap, vmin=vmin, vmax=vmax)


# ---------- 1. P5 tumour vs normal, whole slide, shared colour scales per column
FE = [("epi", "Epithelium mask", None), ("MYC", "MYC", "magma"), ("E2F1", "E2F1", "magma"), ("IRF1", "IRF1", "magma"),
      ("SPP1^CD44", LR_T, "viridis")]
ext = {}
# one grid: two equal map rows plus a thin colour-bar row, every column the same width, so masks and maps line up
fig = plt.figure(figsize=(8.4, 4.1))
gs = fig.add_gridspec(3, len(FE), height_ratios=[1, 1, 0.055], wspace=0.06, hspace=0.1)
axs = np.array([[fig.add_subplot(gs[r, c]) for c in range(len(FE))] for r in range(2)])
# common data extent per row so the mask and the four maps cover exactly the same tissue
for r, k in enumerate(("tumour_P5", "normal_P5")):
    q = M[k]; P = q.pitch.iloc[0]; ext[k] = (q.x.min() - P, q.x.max() + P, q.y.max() + P, q.y.min() - P)
for c, (f, t, cm) in enumerate(FE):
    col = "epi" if f == "epi" else f"superspot_g2__{f}"
    if f != "epi":
        allv = np.concatenate([M[k][col].dropna().to_numpy() for k in ("tumour_P5", "normal_P5")])
        lo, hi = np.percentile(allv, [2, 99])
    last = None
    for r, k in enumerate(("tumour_P5", "normal_P5")):
        ax = axs[r, c]; sc_ = panel(ax, M[k], col, cm, *(None, None) if f == "epi" else (lo, hi)); clean(ax)
        x0, x1, y0, y1 = ext[k]; ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        last = sc_ or last
        if sc_ is None and f != "epi":      # not testable here (ligand/receptor too sparse): leave the panel blank
            ax.cla(); ax.set_axis_off()
        if r == 0:
            ax.set_title(t, fontsize=7.5)
        if c == 0:
            ax.text(-0.04, 0.5, LAB[k], transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=7.5, fontweight="bold")
            scalebar(ax, M[k], 1000, "1 mm", corner="below")
    cax = fig.add_subplot(gs[2, c])
    if f == "epi":
        cax.set_axis_off()
        cax.legend(handles=EPI_LEG, loc="upper center", bbox_to_anchor=(0.5, 1.6), ncol=1, fontsize=6.5, handlelength=1,
                   handleheight=1, frameon=False)
        continue
    bb = cax.get_position(); cax.set_position([bb.x0 + 0.09 * bb.width, bb.y0, 0.82 * bb.width, bb.height])  # gap between bars
    cb = fig.colorbar(last, cax=cax, orientation="horizontal")
    cb.set_label("TF activity" if f != "SPP1^CD44" else "LR score", fontsize=7.5); cb.ax.tick_params(labelsize=7.5)
    cb.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
save_png(fig, OUT / "S_P5_tumour_vs_normal_maps.png", dpi=250)
caps["S_P5_tumour_vs_normal_maps"] = (
    "**Supplementary Figure | Same-patient tumour and normal colon (patient P5), whole slides.** Left, epithelium mask "
    "(blue: epithelium; beige: other tissue; 8 µm bins whose smoothed EPCAM/KRT8/KRT20/CDH17 score exceeds an Otsu threshold; the same definition used for the edge "
    "profiles). Other columns: TF activity (CollecTRI + ULM) on SuperSpot γ = 2 metaspots built from ENACT +4 µm cells, and "
    "the local SPP1 → CD44 ligand–receptor score; each column has one colour scale shared by tumour and normal (2nd–99th "
    "percentile of both). MYC and E2F1 are high throughout the tumour epithelium but low in normal crypts (epithelial means "
    "MYC 5.1 vs 3.3, E2F1 0.76 vs −0.10 at cell level); IRF1 is high in normal surface epithelium too, so it is not "
    "tumour-specific; SPP1 → CD44 is scored in tumour but cannot be scored in normal colon (ligand or receptor too sparse).")


# ---------- 2. Edge zooms: one 1 mm window per sample, chosen by most epithelial-edge bins (neutral criterion)
def edge_window(m, w_um=800):
    w = w_um / m.um_per_px.iloc[0]
    gx = ((m.x - m.x.min()) // (w / 2)).astype(int); gy = ((m.y - m.y.min()) // (w / 2)).astype(int)
    edge = (m.dist_um.abs() < 12)
    best, bxy = -1, None
    for (i, j), _ in m.groupby([gx, gy]).size().items():
        sel = (gx.between(i, i + 1)) & (gy.between(j, j + 1))
        n = int((edge & sel).sum()); fe = m.epi[sel].mean() if sel.sum() else 0
        if sel.sum() > 0.8 * (w / (8 / m.um_per_px.iloc[0])) ** 2 and 0.35 < fe < 0.65 and (best < 0 or n < best):
            best, bxy = n, (m.x.min() + i * w / 2, m.y.min() + j * w / 2)
    x0, y0 = bxy
    return (m.x >= x0) & (m.x < x0 + w) & (m.y >= y0) & (m.y < y0 + w)


ORDER = ["tumour_P1", "tumour_P2", "tumour_P5", "normal_P5"]
FZ = [("epi", "Epithelium", None), ("IRF1", "IRF1", "magma"), ("SPI1", "SPI1", "magma"), ("NFKB1", "NF-κB1", "magma"),
      ("SPP1^CD44", LR_T, "viridis")]
WIN = {k: edge_window(M[k]) for k in ORDER}
# one grid (as S19): equal rows and columns, a thin colour-bar row, and one data extent per row shared by all panels
fig = plt.figure(figsize=(7.4, 6.5))
gs = fig.add_gridspec(len(ORDER) + 1, len(FZ), height_ratios=[1] * len(ORDER) + [0.07], wspace=0.04, hspace=0.06)
axs = np.array([[fig.add_subplot(gs[r, c]) for c in range(len(FZ))] for r in range(len(ORDER))])
EXT = {}
for k in ORDER:
    q = M[k][WIN[k]]; P = q.pitch.iloc[0]; EXT[k] = (q.x.min() - P, q.x.max() + P, q.y.max() + P, q.y.min() - P)
for c, (f, t, cm) in enumerate(FZ):
    col = "epi" if f == "epi" else f"superspot_g2__{f}"
    if f != "epi":
        allv = np.concatenate([M[k].loc[WIN[k], col].dropna().to_numpy() for k in ORDER]); lo, hi = np.percentile(allv, [2, 99])
    lastz = None
    for r, k in enumerate(ORDER):
        ax = axs[r, c]; sc_ = panel(ax, M[k], col, cm, *(None, None) if f == "epi" else (lo, hi), s=1.6, step=1, mask=WIN[k])
        if r == 0:
            ax.set_title(t, fontsize=7.5)
        if c == 0:
            ax.text(-0.04, 0.5, LAB[k], transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=7.5, fontweight="bold")
        if sc_ is None and f != "epi":      # not testable (ligand/receptor too sparse): leave the panel blank
            ax.cla(); ax.set_axis_off()
            if r == 0:
                ax.set_title(t, fontsize=7.5)
            continue
        lastz = sc_ if sc_ is not None else lastz
        q = M[k][WIN[k] & (M[k].dist_um > -1) & (M[k].dist_um < 9)]        # first stromal bin row = edge
        ax.scatter(q.x, q.y, s=0.5, c="#00e5ff" if f != "epi" else "k", marker="s", linewidths=0, rasterized=True)
        clean(ax); x0, x1, y0, y1 = EXT[k]; ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        if r == len(ORDER) - 1 and c == 0:
            scalebar(ax, M[k], 200, "200 µm", corner="below")
    cax = fig.add_subplot(gs[len(ORDER), c])
    if f == "epi":
        cax.set_axis_off()
        cax.legend(handles=EPI_LEG + [Line2D([], [], color="#00e5ff", lw=1.5, label="Epithelial edge")], loc="upper center",
                   bbox_to_anchor=(0.5, 0.6), fontsize=6.5, handlelength=1, handleheight=1, frameon=False)
        continue
    bb = cax.get_position(); cax.set_position([bb.x0 + 0.09 * bb.width, bb.y0, 0.82 * bb.width, bb.height])
    cb = fig.colorbar(lastz, cax=cax, orientation="horizontal")
    cb.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    cb.set_label("TF activity" if f != "SPP1^CD44" else "LR score", fontsize=7.5); cb.ax.tick_params(labelsize=7.5)
save_png(fig, OUT / "S_edge_zooms.png", dpi=250)
caps["S_edge_zooms"] = (
    "**Supplementary Figure | The epithelial edge in four slides.** One 0.8 × 0.8 mm field per slide, chosen automatically "
    "as the field with the simplest epithelium–stroma boundary (fewest edge bins among fields with 35–65% epithelium; no "
    "feature values used in the choice). Rows: CRC P1, P2, P5 and normal colon P5. Columns: epithelium mask (blue: epithelium; beige: other tissue); IRF1, SPI1 and NF-κB1 activity and the local SPP1 → CD44 "
    "score on SuperSpot γ = 2 metaspots (ENACT +4 µm cells), mapped to 8 µm bins; the cyan line marks the first stromal bins "
    "outside the epithelium. Colour scales are shared across the four slides. SPP1 → CD44 panels for P1 and normal "
    "colon are left blank because the ligand and receptor are detected too sparsely there to score. The quantitative rim comparison across whole slides is in the main tumour/normal "
    "figure (panels a–d, i).")


# ---------- 3. Graining in P5: cells vs SuperSpot g2 / g5 in the P5 edge field
GS = [("units", "ENACT +4 µm cells"), ("superspot_g2", "SuperSpot γ2"), ("superspot_g5", "SuperSpot γ5")]
FG = [("MYC", "magma"), ("IRF1", "magma"), ("SPP1^CD44", "viridis")]
k = "tumour_P5"; m = M[k]
fig, axs = plt.subplots(len(FG), len(GS), figsize=(5.6, 5.6)); plt.subplots_adjust(wspace=0.04, hspace=0.08)
for r, (f, cm) in enumerate(FG):
    for c, (s, t) in enumerate(GS):
        v = m.loc[WIN[k], f"{s}__{f}"]
        mm = m.loc[WIN[k]].copy()
        if "^" in f:      # LR score is zero-inflated: show the raw 0-1 score on one shared scale (z-scores would turn zero into a flat mid colour)
            mm["z"] = v; hi_lr = np.nanpercentile(np.concatenate([m.loc[WIN[k], f"{s_}__{f}"].dropna().to_numpy() for s_, _ in GS]), 99.5)
            ax = axs[r, c]; sc_ = panel(ax, mm, "z", cm, 0, hi_lr, s=1.6, step=1); clean(ax)
        else:             # z-score per panel: ULM t grows with depth
            mm["z"] = (v - v.mean()) / v.std()
            ax = axs[r, c]; sc_ = panel(ax, mm, "z", cm, -2, 2.5, s=1.6, step=1); clean(ax)
        q = mm[(mm.dist_um > -1) & (mm.dist_um < 9)]; ax.scatter(q.x, q.y, s=0.5, c="#00e5ff", marker="s", linewidths=0, rasterized=True)
        if r == 0:
            ax.set_title(t, fontsize=7.5)
        if c == 0:
            ax.text(-0.04, 0.5, f.replace("^", GAP), transform=ax.transAxes, rotation=90, ha="right", va="center",
                    fontsize=7.5, fontweight="bold")
    cb = fig.colorbar(sc_, ax=axs[r, :], fraction=0.02, pad=0.01)
    cb.set_label("LR score" if "^" in f else "z-score within panel", fontsize=7.5); cb.ax.tick_params(labelsize=7.5)
scalebar(axs[-1, 0], m, 200, "200 µm")
axs[-1, 1].legend(handles=[Line2D([], [], color="#00e5ff", lw=1.5, label="Epithelial edge")], loc="upper center",
                  bbox_to_anchor=(0.5, -0.02), fontsize=6.5, frameon=False)
save_png(fig, OUT / "S_P5_graining.png", dpi=250)
caps["S_P5_graining"] = (
    "**Supplementary Figure | Effect of SuperSpot graining in tumour P5 (same field as in the edge zooms).** Rows: MYC, IRF1 "
    "activity and local SPP1 → CD44 score; columns: single ENACT +4 µm cells, SuperSpot γ = 2 and γ = 5 metaspots; cyan = "
    "epithelial edge. TF activities are z-scored within each panel because ULM scores grow with sequencing depth per unit; the "
    "SPP1 → CD44 score is shown on its own 0–1 scale, shared by the three columns. Metaspots remove "
    "the salt-and-pepper dropout noise of single cells while keeping the epithelium/stroma boundary sharp at γ = 2; at γ = 5 "
    "thin structures start to blur, matching the smaller gains at γ = 5 in the replication analysis.")
with open(OUT / "captions.md", "a") as fh:
    fh.write("\n\n" + "\n\n".join(f"`{k}.png` — {v}" for k, v in caps.items()) + "\n")
print("done")
