"""Figure 1: study overview (data + references, hdbench pipeline, scoring), panels a-c.

    python scripts/paper/fig1_overview.py          -> Fig1_overview (a-c only; 13 Dec 2026)
    python scripts/paper/fig1_overview.py --full   -> Graphical_abstract (a-c plus headline findings d-g)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, to_rgba
from matplotlib.patches import FancyArrow, FancyBboxPatch

from style import (ZERO, C_ARM, C_LEVEL, C_POOL, C_SLIDE, MM, OUT, RUNS, ROOT, SLIDES, W2, bin_rc, clean_map, grid_img, letter, save)

plt.rcParams.update({"font.family": "Arial", "mathtext.default": "regular"})
FULL = "--full" in sys.argv
H_MM = 133 if FULL else 86.5
fig = plt.figure(figsize=(W2, H_MM * MM))
TF0, TFH = 1 - 85.5 / H_MM, 85.5 / H_MM          # top block (panels a-c) in figure fraction
# ------------------------------------------------------------------ layout
TOP = fig.add_axes([0, TF0, 1, TFH]); TOP.set_xlim(0, 180); TOP.set_ylim(0, 85); TOP.axis("off")


def box(ax, x, y, w, h, fc, ec="none", r=1.6, lw=0.8, alpha=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, alpha=alpha))


def flat_arrow(ax, x0, y, x1, color="black", width=4.2):
    ax.add_patch(FancyArrow(x0, y, x1 - x0, 0, width=width, head_width=width * 2.3, head_length=4.0, length_includes_head=True,
                            fc=color, ec="none"))


# panel frames
box(TOP, 64, 0.6, 73, 81.4, "#EBF5FB"); box(TOP, 144.6, 2, 35.2, 80, "#FEF9E7")
TOP.text(1, 78.5, "a", fontsize=14, fontweight="bold"); TOP.text(6.5, 78.5, "Whole slides", fontsize=8, fontweight="bold")
TOP.text(66, 78.5, "b", fontsize=14, fontweight="bold"); TOP.text(71.5, 78.5, "hdbench workflow", fontsize=8, fontweight="bold")
TOP.text(145.5, 78.5, "c", fontsize=14, fontweight="bold"); TOP.text(150.0, 78.5, "Reference and metric", fontsize=8, fontweight="bold")
flat_arrow(TOP, 56.0, 42, 63.0)
# c is reference data used to score hdbench outputs: arrow points back from c into b
flat_arrow(TOP, 145.0, 42, 138.0)
TOP.text(141.5, 50.5, "score", ha="center", va="center", fontsize=7, fontweight="bold")

# ---------------------------------------------------------- a: slide thumbnails (real data)
def thumb(rect, img, cmap=None, vmin=None, vmax=None):
    ax = fig.add_axes(rect); ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest"); clean_map(ax); return ax


def frac(x, y, w, h):          # TOP data coords -> figure fraction
    return [x / 180, TF0 + TFH * y / 85, w / 180, TFH * h / 85]


ref2 = pd.read_parquet(SLIDES["CRC P2"] / "ref.parquet")
RC = {"Neoplasm": "#C0392B", "Connective Tissue": "#D5B895", "Non-neoplastic Epithelium": "#2E86C1", "Smooth Muscle": "#7D3C98",
      "Vessels": "#17A589"}
col = np.array([to_rgba(RC.get(v, "#FFFFFF")) if isinstance(v, str) else (1, 1, 1, 0) for v in ref2.truth_region])
img = grid_img(ref2.array_row8, ref2.array_col8, col, ref2.x.to_numpy(), ref2.y.to_numpy())
EPI = ListedColormap(["#E8DCC4", "#3B6FB6"])
T_ = pd.read_parquet(RUNS / "maps/maps_tonsil.parquet")
t_img = grid_img(T_.array_row, T_.array_col, T_.CD20.to_numpy(), T_.x.to_numpy(), T_.y.to_numpy())
S_ = pd.read_parquet(ROOT / "hd_spatch_coad/runs/slide_eval/maps.parquet"); sr_, sc2_ = bin_rc(S_.index)
s_img = grid_img(sr_, sc2_, S_["codex_Pan-Cytokeratin"].to_numpy(), S_.x.to_numpy(), S_.y.to_numpy())
tiles = [("CRC P1", None, "tumour_P1", None), ("CRC P2", img, None, None), ("CRC P5", None, "tumour_P5", None),
         ("Normal P5", None, "normal_P5", None), ("Tonsil", t_img, None, "magma"), ("SPATCH colon", s_img, None, "magma")]
xy = [(0.5, 52), (28, 52), (0.5, 26), (28, 26), (0.5, 0), (28, 0)]
for (name, im, mp, cm), (x0, y0) in zip(tiles, xy):
    if im is None:
        m = pd.read_parquet(RUNS / "maps" / f"maps_{mp}.parquet"); r, c = bin_rc(m.index)
        im = grid_img(r, c, m.epi.astype(float).to_numpy(), m.x.to_numpy(), m.y.to_numpy())
        thumb(frac(x0, y0 + 4.2, 26.5, 20.8), im, EPI, 0, 1)
    elif cm:
        lo, hi = np.nanpercentile(im, [2, 98]); thumb(frac(x0, y0 + 4.2, 26.5, 20.8), im, cm, lo, hi)
    else:
        thumb(frac(x0, y0 + 4.2, 26.5, 20.8), im)
    TOP.text(x0 + 13.25, y0 + 0.8, name, ha="center", fontsize=7.5, fontweight="bold", color=C_SLIDE.get(name, "k"))

# ---------------------------------------------------------- b: workflow as real-data thumbnails (CRC P2, 168 x 60 um crop)
from matplotlib.patches import Ellipse, FancyArrowPatch
from scipy.ndimage import binary_dilation
from skimage.segmentation import find_boundaries
WC = np.load(RUNS / "additions/fig1_workflow_cache.npz")
FX = slice(None)                                              # one square 60 x 60 um field used for every step
he_c, lab_c = WC["he"][:, FX].astype(float) / 255, WC["lab"][:, FX]
pale = 1 - 0.55 * (1 - he_c)                                  # faded H&E background
IMX, IMW = 87.0, 48.0                                         # image column in TOP coords
CX = 108.5; SQ, GAP_ = 22.0, 5.0                             # square tiles (bins/cells and gamma2/gamma5 side by side)
XA, XB = CX - GAP_ / 2 - SQ, CX + GAP_ / 2
TW_, GP_ = 13.5, 3.5                                          # downstream icons
rows = [76.5, 48.0, 19.8]                                     # tile tops: cells row, metaspot row, downstream row
for t, yt, hh in zip(("Bins to\ncells", "Metaspots", "Downstream\nanalyses"), rows, (SQ, SQ, TW_)):
    TOP.text(66.5, yt - hh / 2, t, fontsize=7.5, fontweight="bold", va="center", linespacing=1.05)


def brace(x0, x1, y, h=2.2, lw=0.9):
    """Horizontal curly brace over [x0, x1], ends at y, tip pointing up to y + h at the centre."""
    from matplotlib.path import Path
    from matplotlib.patches import PathPatch
    xm, q, m = (x0 + x1) / 2, min(2.5, (x1 - x0) / 8), y + h / 2
    t = y + h
    v = [(x0, y), (x0, m), (x0 + q, m), (xm - q, m), (xm, m), (xm, t),          # left half: end -> tip
         (xm, m), (xm + q, m), (x1 - q, m), (x1, m), (x1, y)]                   # right half: tip -> end
    c = [Path.MOVETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3,
         Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3]
    TOP.add_patch(PathPatch(Path(v, c), fc="none", ec="black", lw=lw, capstyle="round", joinstyle="round"))
    return y + h


# cells -> brace over gamma2 + gamma5;  metaspots -> brace over the three downstream analyses
for yt_from, yt_to, x0, x1 in ((rows[0] - SQ, rows[1], XA, XB + SQ),
                               (rows[1] - SQ, rows[2], CX - 1.5 * TW_ - GP_, CX + 1.5 * TW_ + GP_)):
    tip = brace(x0, x1, yt_to + 0.5)
    TOP.add_patch(FancyArrow(CX, yt_from - 0.4, 0, tip - (yt_from - 0.4), width=1.4, head_width=4.6, head_length=2.2,
                             length_includes_head=True, fc="black", ec="none"))
TOP.add_patch(FancyArrow(XA + SQ + 0.6, rows[0] - SQ / 2, GAP_ - 1.2, 0, width=1.4, head_width=4.6, head_length=2.0,
                         length_includes_head=True, fc="black", ec="none"))


def tile(x, yt, w, img, h=None, **kw):
    h = w if h is None else h; ax = fig.add_axes(frac(x, yt - h, w, h)); ax.imshow(img, interpolation="nearest", aspect="auto", **kw); clean_map(ax)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    return ax


def tag(ax, s, dark=False, loc=(0.04, 0.95), ha="left", va="top"):
    ax.text(*loc, s, transform=ax.transAxes, ha=ha, va=va, fontsize=6.5, fontweight="bold", color="white" if dark else "k",
            bbox=dict(boxstyle="round,pad=0.15", fc=("k" if dark else "white"), ec="none", alpha=0.8))


def nuniq(a):
    return len(np.unique(a[a >= 0]))


# bins: H&E averaged in 2 um blocks with the bin grid drawn on
b4 = he_c.reshape(30, 4, 30, 4, 3).mean((1, 3)); ax = tile(XA, rows[0], SQ, b4); tag(ax, "2 µm bins")
for k in np.arange(-0.5, 30, 1):
    ax.axvline(k, color="white", lw=0.2, alpha=0.7); ax.axhline(k, color="white", lw=0.2, alpha=0.7)
# cells: segmented outlines over H&E
UP_ = 4                                                       # upsample so outlines can be drawn at chosen widths
up = lambda a: np.kron(a, np.ones((UP_, UP_), dtype=a.dtype)) if a.ndim == 2 else np.repeat(np.repeat(a, UP_, 0), UP_, 1)
cimg = up(he_c); cimg[binary_dilation(find_boundaries(up(lab_c), mode="inner"))] = 0.05
ax = tile(XB, rows[0], SQ, cimg); tag(ax, "Cells"); tag(ax, f"n = {nuniq(lab_c - 1)}", loc=(0.96, 0.04), ha="right", va="bottom")


def ms_img(gid, base):
    """Flat colour per metaspot (two alternating shades of the level colour), faint cell lines, thick black metaspot borders."""
    g, L_ = up(gid), up(lab_c); m = g >= 0
    ids = np.unique(gid[gid >= 0]); sh = {v: (0.8 if i % 2 else 1.15) for i, v in enumerate(ids)}
    rgb = np.array(to_rgba(base)[:3]); img = up(pale).copy()
    img[m] = np.clip(1 - (1 - rgb) * np.vectorize(sh.get)(g[m])[:, None], 0, 1)
    cb = find_boundaries(L_, mode="inner") & m
    img[cb] = 0.55 * img[cb] + 0.45                                    # faint, light cell boundaries
    img[binary_dilation(find_boundaries(np.where(m, g + 1, 0).astype(int), mode="inner"), iterations=2)] = 0.0
    return img


for x_, key, lv in ((XA, "g2", "γ2"), (XB, "g5", "γ5")):
    ax = tile(x_, rows[1], SQ, ms_img(WC[key][:, FX], C_LEVEL[lv])); tag(ax, lv)
    tag(ax, f"n = {nuniq(WC[key][:, FX])}", loc=(0.96, 0.04), ha="right", va="bottom")
# outputs: TF map, domain map (whole 1.3 mm window), L-R icon
tw, gp = TW_, GP_; ox = CX - 1.5 * tw - gp                      # three square output icons, centred
myc = WC["myc_whole"]; lo, hi = np.nanpercentile(myc, [2, 98])
tile(ox, rows[2], tw, np.ma.masked_invalid(myc), h=tw, cmap="magma", vmin=lo, vmax=hi)
DPAL = ListedColormap(["#C0392B", "#D5B895", "#2E86C1", "#7D3C98", "#17A589", "#F5B041", "#5D6D7E", "#AF7AC5", "#48C9B0", "#EC7063"])
dom = np.ma.masked_less(WC["dom_whole"], 0); tile(ox + tw + gp, rows[2], tw, dom, h=tw, cmap=DPAL, vmin=0, vmax=9)
lx = ox + 2 * (tw + gp); box(TOP, lx, rows[2] - tw, tw, tw, "white", r=0.8)
for cx, fc in ((lx + 2.8, "#C0392B"), (lx + tw - 2.8, "#2E86C1")):
    TOP.add_patch(Ellipse((cx, rows[2] - tw * 0.6), 3.6, 3.1, fc=fc, ec="none"))
TOP.add_patch(FancyArrowPatch((lx + 3.6, rows[2] - tw * 0.45), (lx + tw - 3.6, rows[2] - tw * 0.45), connectionstyle="arc3,rad=-0.6",
                              arrowstyle="simple, head_width=1.0, head_length=0.9, tail_width=0.3", mutation_scale=5, fc="k", ec="none"))
for k_, lab_ in enumerate(("TF\nactivity", "Spatial\ndomains", "Ligand–\nreceptor")):
    TOP.text(ox + k_ * (tw + gp) + tw / 2, rows[2] - tw - 0.5, lab_, fontsize=6.5, ha="center", va="top", linespacing=1.0)

# ---------------------------------------------------------- c: truths (one short line each)
truths = [("Manual nuclei", "7,052 hand-drawn", "scores cells (F1)"),
          ("Pathology", "CRC P2 regions", "scores domains (NMI)"),
          ("IF", "tonsil, same section", "scores TFs (ρ)"),
          ("CODEX", "SPATCH, adjacent", "scores TFs (ρ)"),
          ("scRNA", "matched CRC Flex", "scores TF profiles (r)")]
y = 63.5
for t, d1, d2 in truths:
    box(TOP, 148, y, 29.5, 12.5, "#FCF3CF")
    TOP.text(162.75, y + 9.4, t, fontsize=7.5, fontweight="bold", color="black", ha="center", va="center")
    TOP.text(162.75, y + 4.4, d1 + "\n" + d2, fontsize=6.5, color="black", ha="center", va="center", linespacing=1.15)
    y -= 15

if FULL:
    # ---------------------------------------------------------- d-g: headline findings (real numbers)
    gs = fig.add_gridspec(1, 4, left=0.07, right=0.99, bottom=0.085, top=TF0 - 0.055, wspace=0.62)
    # d: StarDist threshold
    ax = fig.add_subplot(gs[0]); st = pd.read_csv(ROOT / "hd_spatch_coad/stardist_threshold_vs_manual.csv")
    st = st[st.expand_um == 0].groupby("prob_thresh")[["F1@0.5"]].mean().reset_index()
    ax.plot(st.prob_thresh, st["F1@0.5"], "-o", color="#1F3A5F", ms=3)
    ax.set_xscale("log"); ax.set_xlabel("StarDist probability threshold"); ax.set_ylabel("Nucleus F1 (IoU ≥ 0.5)")
    ax.axvline(0.01, color="#800000", lw=0.8, ls="--"); ax.text(0.011, st["F1@0.5"].min() + 0.005, "Bin2cell\ndefault", color="#800000", fontsize=6.5)
    letter(ax, "d", -0.42)
    # e: depth rule
    ax = fig.add_subplot(gs[1]); D = pd.read_csv(RUNS / "additions/depth_downsampling.csv")
    for p in ("CRC P2", "CRC P5"):
        q = D[(D["sample"] == p) & (D.metric == "TF_class_bal_acc") & (D.gamma == 5)].sort_values("genes")
        ax.errorbar(q.genes, q.delta, yerr=[q.delta - q.lo, q.hi - q.delta], color=C_SLIDE[p], marker="s", ms=2.8, capsize=1.2, elinewidth=0.6, label=p)
    ax.axhline(0, **ZERO); ax.set_xlabel("Median genes per cell"); ax.set_ylabel("Δ cell-type accuracy\n(SuperSpot γ5 − cells)")
    ax.legend(fontsize=6.5, loc="center right", bbox_to_anchor=(1.0, 0.72)); letter(ax, "e", -0.5)
    # f: SuperSpot vs spatial, CRC 36 tests
    ax = fig.add_subplot(gs[2]); vals = []
    for s in ("CRC P1", "CRC P2", "CRC P5"):
        d = pd.read_csv(SLIDES[s] / "bootstrap_deltas.csv")
        d = d[(d.comparison == "SuperSpot vs spatial g2") & d.metric.isin(["class_purity", "TF_class_bal_acc", "TF_scRNA_concordance"])]
        vals.append(d.assign(slide=s))
    V = pd.concat(vals).sort_values("delta").reset_index(drop=True)
    ax.errorbar(V.delta, np.arange(len(V)), xerr=[V.delta - V.lo, V.hi - V.delta], fmt="o", ms=1.8, color="#2471A3", elinewidth=0.5, capsize=0)
    ax.axvline(0, **ZERO); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlabel("SuperSpot − spatial (γ2)")
    letter(ax, "f", -0.12)
    # g: domains with BANKSY + SuperSpot, P2 vs pathologist
    ax = fig.add_subplot(gs[3]); B = pd.read_csv(SLIDES["CRC P2"] / "banksy_metrics.csv"); B = B[B.target_k == 5]
    labs = [("units", "cells"), ("superspot_g2", "γ2"), ("superspot_g5", "γ5")]
    meths = [("hdbench Leiden (smoothed PCA)", "Leiden\n(smoothed\nPCA)"), ("BANKSY", "BANKSY\n(neighbour\nfeatures)")]
    for i, (meth, _) in enumerate(meths):            # group = method, bar colour = unit set (level colours)
        for j, (s_, l) in enumerate(labs):
            v = B[(B.set == s_) & (B.method == meth)].NMI.iloc[0]
            ax.bar(i + (j - 1) * 0.27, v, 0.25, color=C_LEVEL[l], label=l if i == 0 else None)
    ax.set_xticks(range(2), [m for _, m in meths]); ax.set_xlim(-0.55, 1.55); ax.set_ylim(0, 0.97)
    ax.set_ylabel("NMI vs pathologist\n(CRC P2)")
    ax.legend(loc="upper left", ncol=3, handlelength=0.9, columnspacing=0.8, handletextpad=0.3); letter(ax, "g", -0.42)
save(fig, "Graphical_abstract" if FULL else "Fig1_overview")
print("saved")
