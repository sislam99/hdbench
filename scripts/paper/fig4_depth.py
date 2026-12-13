"""Figure 4: sequencing depth sets how much to pool (read thinning of one slide + cross-slide view + rule)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrow, FancyBboxPatch, Rectangle

from style import ZERO, C_LEVEL, C_SLIDE, MM, RUNS, SLIDES, W2, letter, save

D = pd.read_csv(RUNS / "additions/depth_downsampling.csv")
fig = plt.figure(figsize=(W2, 118 * MM))
gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.48, left=0.07, right=0.99, top=0.9, bottom=0.09)

# a: read thinning drawn on cells: same cells, fewer transcripts per cell (hand-made style, solid black arrows)
ax = fig.add_axes([0.0, 0.5, 0.315, 0.47]); ax.set_xlim(-3, 121); ax.set_ylim(6, 124); ax.set_aspect("equal"); ax.axis("off")
rng = np.random.default_rng(7)
cells = [(7.0, 25, 5.6, 7.4, 0.3), (19.0, 30, 5.2, 6.4, -0.4), (12.0, 13, 6.0, 5.0, 0.1), (21.5, 16, 4.4, 5.0, 0.6)]
shapes, dots = [], []
for cx, cy, rx, ry, rot in cells:
    th = np.linspace(0, 2 * np.pi, 60); wob = 1 + 0.07 * np.sin(3 * th + rng.uniform(0, 6)) + 0.04 * np.sin(5 * th + rng.uniform(0, 6))
    x, y = rx * wob * np.cos(th), ry * wob * np.sin(th)
    shapes.append((cx + x * np.cos(rot) - y * np.sin(rot), cy + x * np.sin(rot) + y * np.cos(rot)))
    r = np.sqrt(rng.uniform(0, 1, 34)) * 0.8; a = rng.uniform(0, 2 * np.pi, 34)
    u, v = rx * r * np.cos(a), ry * r * np.sin(a)
    dots.append(np.c_[cx + u * np.cos(rot) - v * np.sin(rot), cy + u * np.sin(rot) + v * np.cos(rot)])
D_ = np.vstack(dots); keep_u = rng.uniform(size=len(D_))
G2 = D[D["sample"] == "CRC P2"].drop_duplicates("frac").set_index("frac").genes     # real median genes per cell (CRC P2)
SC, FW, FH, FY, STEP = 1.13, 32, 42, 54, 43.0                                           # frame scale, size, bottom, pitch


def harrow(x0, x1, y, lab=None):
    ax.add_patch(FancyArrow(x0, y, x1 - x0, 0, width=1.3, head_width=4.4, head_length=2.8, length_includes_head=True, fc="k", ec="none"))
    if lab:
        ax.text((x0 + x1) / 2, FY + FH + 1.5, lab, ha="center", va="bottom", fontsize=6.5, linespacing=1.0)


for k, f in enumerate((100, 50, 25)):
    x0 = k * STEP
    ax.add_patch(FancyBboxPatch((x0, FY), FW, FH, boxstyle="round,pad=0,rounding_size=3", fc="#EBF5FB", ec="none"))
    for sx, sy in shapes:
        ax.fill(x0 + 0.8 + sx * SC, FY - 4.5 + sy * SC, fc="white", ec="#5D6D7E", lw=0.8)
    pts = D_[keep_u < f / 100]
    ax.scatter(x0 + 0.8 + pts[:, 0] * SC, FY - 4.5 + pts[:, 1] * SC, s=4.0, color="#1F3A5F", lw=0, zorder=3)
    ax.text(x0 + FW / 2, FY - 2.5, f"{f}% reads", ha="center", va="top", fontsize=7.5, fontweight="bold")
    ax.text(x0 + FW / 2, FY - 9.5, f"~{int(round(G2[f], -1))} genes\nper cell", ha="center", va="top", fontsize=6.5, linespacing=1.0)
    if k < 2:
        harrow(x0 + FW + 0.8, x0 + STEP - 0.8, FY + FH / 2, "subsample\nreads")
# final step, stacked below: re-run the whole pipeline at each depth, compare unit levels (links to b-d)
YB_ = 16
ax.plot([FW / 2, 2 * STEP + FW / 2], [YB_ + 13, YB_ + 13], color="k", lw=0.8)
for k in range(3):
    ax.plot([k * STEP + FW / 2] * 2, [YB_ + 13, YB_ + 15.5], color="k", lw=0.8)
ax.add_patch(FancyArrow(STEP + FW / 2, YB_ + 13, 0, -4.6, width=1.3, head_width=4.4, head_length=2.8, length_includes_head=True, fc="k", ec="none"))
ax.text(0, YB_ + 1.2, "re-run pipeline\nat each depth", ha="left", va="center", fontsize=7, fontweight="bold", linespacing=1.0)
for j, (lv, tc) in enumerate((("cells", "k"), ("γ2", "k"), ("γ5", "white"))):
    xx = 40 + j * 18.5
    ax.add_patch(FancyBboxPatch((xx, YB_ - 3.5), 16, 9.5, boxstyle="round,pad=0,rounding_size=2", fc=C_LEVEL[lv], ec="none"))
    ax.text(xx + 8, YB_ + 1.25, lv, ha="center", va="center", fontsize=7.5, fontweight="bold", color=tc)
harrow(40 + 3 * 18.5 - 1.5, 40 + 3 * 18.5 + 5, YB_ + 1.25)
ax.text(102, YB_ + 1.25, "compare\n(b–d)", ha="left", va="center", fontsize=6.5, linespacing=1.0)
ax.text(60, 118, "Read thinning", ha="center", fontsize=7.5, fontweight="bold")
ax.text(60, 112, "same cells, fewer reads per cell", ha="center", fontsize=6.5)
letter(ax, "a", 0.0, 0.93)


def curves(ax, metric, ylab, title, L):
    for p in ("CRC P2", "CRC P5"):
        for g, ls, mk in ((2, "--", "o"), (5, "-", "s")):
            q = D[(D["sample"] == p) & (D.metric == metric) & (D.gamma == g)].sort_values("genes")
            ax.errorbar(q.genes, q.delta, yerr=[q.delta - q.lo, q.hi - q.delta], color=C_SLIDE[p], ls=ls, marker=mk, ms=3,
                        mfc="white" if g == 2 else C_SLIDE[p], capsize=1.2, elinewidth=0.6, lw=1.1)
    if L != "c":
        ax.axhline(0, **ZERO)
    ax.set_xlabel("Median genes per cell"); ax.set_ylabel(ylab); letter(ax, L, -0.3)


curves(fig.add_subplot(gs[0, 1]), "TF_class_bal_acc", "Δ balanced accuracy\n(metaspots − cells)", "Cost: cell-type resolution", "b")
curves(fig.add_subplot(gs[0, 2]), "TF_region_bal_acc", "Δ balanced accuracy\n(metaspots − cells)", "Gain: tissue-region signal", "c")
ax = fig.axes[-1]
from matplotlib.lines import Line2D
h = [Line2D([], [], color=C_SLIDE[p], lw=1.3, label=p) for p in ("CRC P2", "CRC P5")] + \
    [Line2D([], [], color="grey", ls="--", marker="o", mfc="white", ms=3, label="SuperSpot γ2"),
     Line2D([], [], color="grey", marker="s", ms=3, label="SuperSpot γ5")]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.665, 0.965), ncol=4, columnspacing=1.6, handlelength=2.2)
curves(fig.add_subplot(gs[1, 0]), "TF_scRNA_concordance", "Δ Pearson r\n(metaspots − cells)", "Cost: fidelity to matched scRNA", "d")

# e: cross-slide view, gamma 5 cell-type cost vs depth (all five whole slides)
ax = fig.add_subplot(gs[1, 1])
for n, p in SLIDES.items():
    b = pd.read_csv(p / "bootstrap_deltas.csv"); m = pd.read_csv(p / "metrics.csv").set_index(["arm", "set"])
    q = b[(b.arm == "enact_area_exp4um") & (b.comparison == "SuperSpot g5 vs cells") & (b.metric == "TF_class_bal_acc")]
    g = m.loc[("enact_area_exp4um", "units"), "median_genes"]
    ax.errorbar(g, q.delta.iloc[0], yerr=[[q.delta.iloc[0] - q.lo.iloc[0]], [q.hi.iloc[0] - q.delta.iloc[0]]], fmt="o", ms=4,
                color=C_SLIDE[n], capsize=1.2, elinewidth=0.7)
    ax.annotate(n, (g, q.delta.iloc[0]), xytext=(4, 3), textcoords="offset points", fontsize=6.5, color=C_SLIDE[n])
ax.axhline(0, **ZERO); ax.set_xlabel("Median genes per cell"); ax.set_ylabel("Δ balanced accuracy\n(SuperSpot γ5 − cells)")
ax.set_xlim(150, 680); letter(ax, "e", -0.3)
pe = ax.get_position(); ax.set_position([pe.x0, pe.y0, pe.width * 0.84, pe.height])   # cede width to f

# f: decision guide (hand-made style; leaves coloured by unit level, C_LEVEL)
FH_ = 0.40                                                   # tree height (figure fraction) for y 12-100; top = top of d/e plots
ax = fig.add_axes([0.615, pe.y1 - FH_, 0.385, FH_]); ax.set_xlim(0, 100); ax.set_ylim(12, 100); ax.axis("off")
XL, XM, XR = 16, 50, 82                        # grid columns: left leaf, centre (cells leaf), region branch
YG, YB, YD, YLF = 91, 74, 59, 33               # grid rows: goal, branch, depth question, leaves
BW, BH, LW, LH = 38, 9, 22, 12


def node(x, y, w, h, txt, fc, bold=True, col="k", fs=7.5, ec="none", ls="-"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=2.5", fc=fc, ec=ec, lw=0.7, ls=ls))
    ax.text(x, y, txt, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color=col)


def arr(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="simple, head_width=0.9, head_length=0.8, tail_width=0.32",
                fc="k", ec="none", mutation_scale=7, shrinkA=0, shrinkB=0))


ax.text(50, YG + 8.2, "Start here", ha="center", va="center", fontsize=6.5)
node(50, YG, 34, BH, "Analysis goal", "#F2F3F4", ec="#566573")
arr(42, YG - BH / 2, (XL + XM) / 2 - 2, YB + BH / 2); arr(58, YG - BH / 2, XR - 4, YB + BH / 2 + 1.5)
node((XL + XM) / 2, YB, BW, BH, "Cell types, TFs", "#FCF3CF"); node(XR, YB, 30, BH + 3, "Regions,\ndomains", "#FCF3CF")
XC = (XL + XM) / 2
arr(XC, YB - BH / 2, XC, YD + 3.2); node(XC, YD, 34, 6.8, "Genes per cell?", "white", ec="#2C3E50")
arr(XC - 7, YD - 3.2, XL, YLF + LH / 2); arr(XC + 7, YD - 3.2, XM, YLF + LH / 2)
ax.text(XL + 2, 50.5, "< 300", ha="right", va="center", fontsize=7, fontweight="bold")
ax.text(XM - 2, 50.5, "> 400", ha="left", va="center", fontsize=7, fontweight="bold")
node(XC, 45.5, 19, 9.5, "300–400:\neither", "#F8F9F9", bold=False, fs=6.5, ec="#AAB7B8", ls=(0, (2, 1.5)))
node(XL, YLF, LW, LH, "γ2", C_LEVEL["γ2"], fs=9); node(XM, YLF, LW, LH, "cells", C_LEVEL["cells"], fs=9)
arr(XR, YB - BH / 2 - 1.5, XR, YLF + LH / 2); node(XR, YLF, LW, LH, "γ5", C_LEVEL["γ5"], col="white", fs=9)
for x, t in ((XL, "no cell-type\ncost (b)"), (XM, "pooling starts\nto cost (b)"), (XR, "largest region gain\nat any depth (c);\nblurs cell types (b, d)")):
    ax.text(x, YLF - LH / 2 - 2.5, t, ha="center", va="top", fontsize=6.5, linespacing=1.15, color="k")
fig.text(0.615 + 0.385 * 0.05 + 0.02, pe.y0 + 1.06 * pe.height, "f", fontsize=14, fontweight="bold", va="bottom", ha="left")   # same height as d/e letters
save(fig, "Fig4_depth")
print("saved")
