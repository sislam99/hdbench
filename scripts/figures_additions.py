"""Figures for the three pre-submission analyses: depth downsampling, BANKSY baseline, bootstrap intervals.

Usage:
    python scripts/figures_additions.py <out dir>
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
U = Path(os.environ.get("HDBENCH_DATA_ROOT", Path(__file__).resolve().parents[3])); H = U / "Metaspot_visium_HD/hdbench/runs"
SL = {"CRC P1": H / "crc_p1_wholeslide", "CRC P2": H / "crc_wholeslide", "CRC P5": H / "crc_p5_wholeslide",
      "Tonsil": U / "hd_tonsil_if/runs/wholeslide", "SPATCH colon": U / "hd_spatch_coad/runs"}
sys.path.insert(0, str(Path(__file__).parent))
from si_style import ZERO, BANKSY, C_LEVEL, C_SLIDE, LEIDEN, NS_LABEL, SIG_LABEL, save_png  # noqa: E402
from si_style import letter as _letter  # noqa: E402
COL = {k: C_SLIDE[k] for k in SL}
ARM = "enact_area_exp4um"
caps = {}


def letter(ax, L, x=-0.36, y=1.02):
    _letter(ax, L, x, y)


# ---------------------------------------------------------------- 1. depth downsampling
rows = []
for p, base in [("CRC P2", "crc_wholeslide"), ("CRC P5", "crc_p5_wholeslide")]:
    for f in (25, 50, 75, 100):
        d = H / (f"ds_{p[-2:]}_{f}" if f < 100 else base) / "slide_eval"
        if not (d / "bootstrap_deltas.csv").exists():
            continue
        m = pd.read_csv(d / "metrics.csv").set_index(["arm", "set"]).loc[ARM]
        b = pd.read_csv(d / "bootstrap_deltas.csv")
        b = b[(b.arm == ARM) & b.comparison.str.endswith("vs cells")]
        for _, r in b.iterrows():
            rows.append(dict(sample=p, frac=f, genes=m.loc["units", "median_genes"], gamma=int(r.comparison.split("g")[-1].split()[0]),
                             metric=r.metric, delta=r.delta, lo=r.lo, hi=r.hi))
DD = pd.DataFrame(rows); DD.to_csv(OUT / "depth_downsampling.csv", index=False)
MET = [("TF_class_bal_acc", "", "Δ cell-type accuracy"),
       ("TF_region_bal_acc", "", "Δ tissue-region accuracy"),
       ("TF_scRNA_concordance", "", "Δ scRNA fidelity (r)")]
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.5)); plt.subplots_adjust(wspace=0.5)
for ax, (m, t, yl) in zip(axs, MET):
    for p in ("CRC P2", "CRC P5"):
        for g, ls, mk in ((2, "--", "o"), (5, "-", "s")):
            q = DD[(DD["sample"] == p) & (DD.metric == m) & (DD.gamma == g)].sort_values("genes")
            if q.empty:
                continue
            ax.errorbar(q.genes, q.delta, yerr=[q.delta - q.lo, q.hi - q.delta], color=COL[p], ls=ls, marker=mk, ms=3.5, lw=1.1,
                        capsize=1.5, elinewidth=0.7, mfc="white" if g == 2 else COL[p])
    lo_, hi_ = ax.get_ylim()
    if lo_ >= -0.02 * (hi_ - lo_):
        ax.set_ylim(-0.06 * (hi_ - lo_), hi_)       # pad below 0 so the zero line and points at 0 stay visible
    ax.axhline(0, **ZERO)   # 0 = no difference
    ax.set_ylabel(yl + "\n(SuperSpot − single cells)"); ax.set_xlabel("Median genes per cell")
for ax, L in zip(axs, "abc"):
    letter(ax, L)
h = [Line2D([], [], color=COL[p], lw=1.5, label=p) for p in ("CRC P2", "CRC P5")] + \
    [Line2D([], [], color="grey", ls="--", marker="o", mfc="white", label="γ = 2"), Line2D([], [], color="grey", marker="s", label="γ = 5")]
fig.legend(handles=h, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.1))
save_png(fig, OUT / "Fig_depth_downsampling.png")
caps["Fig_depth_downsampling"] = (
    "**Figure | Thinning the reads of one slide shows that depth sets how much pooling helps.** CRC P2 and P5 were re-run "
    "with 25, 50 and 75% of their UMIs (binomial thinning; same H&E nuclei, same ENACT +4 µm cells) and compared with the "
    "full data (rightmost point). y: SuperSpot metaspots (dashed, open: γ = 2; solid: γ = 5) minus single cells. **a**, "
    "balanced accuracy of predicting the RCTD cell type from TF activity; **b**, the tissue region (P2: pathologist; P5: RCTD "
    "compartments); **c**, Pearson r of cell-type TF profiles with the matched Chromium Flex scRNA. Error bars: 95% spatial-"
    "block bootstrap intervals (500 µm blocks, 1,000 resamples, same draws for both members of each difference). As depth "
    "rises from about 120 to 350 genes per cell, γ = 5 pooling costs roughly twice as much cell-type accuracy (P5: −0.037 to "
    "−0.083; P2: −0.030 to −0.066, levelling off at full depth, −0.059) and more scRNA fidelity, while γ = 2 is free or "
    "nearly free at the lowest depth. The best pooling level therefore falls as depth rises, within the same tissue.")

# ---------------------------------------------------------------- 2. BANKSY vs hdbench domains
B = []
for n, p in SL.items():
    f = p / "slide_eval/banksy_metrics.csv"
    if f.exists():
        B.append(pd.read_csv(f).assign(sample=n))
B = pd.concat(B)
SETS = [("units", "cells"), ("superspot_g2", "γ2"), ("superspot_g5", "γ5")]
METH = [("hdbench Leiden (smoothed PCA)", LEIDEN, ""), ("BANKSY", BANKSY, "////")]
plt.rcParams["hatch.linewidth"] = 0.5
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw=dict(width_ratios=[5, 2.8])); plt.subplots_adjust(wspace=0.32)
ax = axs[0]; names = list(SL); w = 0.12
for i, n in enumerate(names):
    for k_, (meth, _, hatch) in enumerate(METH):
        for j, (s, sl) in enumerate(SETS):
            q = B[(B["sample"] == n) & (B.set == s) & (B.method == meth) & (B.target_k == 10)]
            if q.empty:
                continue
            x = i + (k_ - 0.5) * 0.42 + (j - 1) * w
            ax.bar(x, q.NMI.iloc[0], width=w, color=C_LEVEL[sl], hatch=hatch, edgecolor="k", lw=0.4)
ax.set_xticks(range(len(names)), names); ax.set_ylabel("NMI vs reference regions\n(10 domains)"); ax.set_ylim(0, 0.78)
hh = [plt.Rectangle((0, 0), 1, 1, fc=C_LEVEL[sl], ec="k", lw=0.4, label=sl) for _, sl in SETS] + \
     [plt.Rectangle((0, 0), 1, 1, fc="white", ec="k", lw=0.4, label=lab, hatch=h_) for _, lab, h_ in METH]
fig.legend(handles=hh, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.07), handlelength=1.2, columnspacing=1.2)
letter(ax, "a", -0.1, 1.02)
ax = axs[1]
q = B[(B["sample"] == "CRC P2") & (B.target_k == 5)]
for k_, (meth, lab, hatch) in enumerate(METH):
    vals = []
    for j, (s, sl) in enumerate(SETS):
        v = q[(q.set == s) & (q.method == meth)].NMI
        if len(v):
            x = k_ + (j - 1) * 0.27; vals.append(v.iloc[0])
            ax.bar(x, v.iloc[0], width=0.27, color=C_LEVEL[sl], hatch=hatch, edgecolor="k", lw=0.4)
            ax.text(x, v.iloc[0] + 0.01, f"{v.iloc[0]:.2f}", ha="center", fontsize=6.5)
    ax.text(k_, max(vals) + 0.075, f"γ5 vs cells: {vals[-1] - vals[0]:+.2f}", ha="center", fontsize=6.5, fontweight="bold")
ax.set_xticks(range(2), ["Leiden\n(smoothed\nPCA)", "BANKSY\n(neighbour\nfeatures)"]); ax.set_xlim(-0.55, 1.55)
ax.set_ylabel("NMI vs pathologist\n(CRC P2, 5 domains)"); ax.set_ylim(0, 0.92)
letter(ax, "b", -0.3, 1.02)
save_png(fig, OUT / "Fig_banksy.png")
B.to_csv(OUT / "banksy_all.csv", index=False)
caps["Fig_banksy"] = (
    "**Figure | An external domain method (BANKSY) gains from metaspots too.** Spatial domains from hdbench's default, "
    "Leiden on neighbourhood-smoothed expression PCA (plain bars), and from BANKSY, which clusters cells on their own expression "
    "plus neighbour features (official pybanksy, λ = 0.8, 15 neighbours, max_m = 1, PCA 20, Leiden on a 50-NN graph; hatched), "
    "each run on ENACT +4 µm cells (grey), SuperSpot γ = 2 (light blue) and γ = 5 metaspots (dark blue). **a**, ten domains on every "
    "whole slide; NMI against the pathologist annotation (P2), RCTD compartments (P1, P5), same-section IF regions (tonsil) and "
    "CODEX niches (SPATCH). **b**, CRC P2 with as many domains as pathologist classes; the γ = 5 gain over cells is given above "
    "each method. The point is the gain from γ = 5 within each method, not a ranking of the methods: both gain from metaspots, "
    "and BANKSY on SuperSpot γ = 5 agrees best with the pathologist (NMI 0.76 vs 0.63 on single cells).")

# ---------------------------------------------------------------- 3. bootstrap forest: SuperSpot vs spatial, gamma 2
MET2 = [("class_purity", ""), ("TF_class_bal_acc", ""), ("TF_region_bal_acc", ""), ("domain_NMI", "")]
# pp version: purity and balanced-accuracy deltas shown in percentage points (x100); NMI left as a fraction
XS = {"class_purity": (100, "Δ cell-type purity (pp)"), "TF_class_bal_acc": (100, "Δ cell-type accuracy (pp)"),
      "TF_region_bal_acc": (100, "Δ region accuracy (pp)"), "domain_NMI": (1, "Δ domain NMI")}
AR = [("grid8um", "8 µm grid"), ("bin2cell", "Bin2cell"), ("enact_area", "ENACT"), ("enact_area_exp4um", "ENACT +4 µm")]
fig, AXS = plt.subplots(2, len(MET2), figsize=(7.4, 7.6), sharey=True); plt.subplots_adjust(wspace=0.1, hspace=0.42)
for row, g in enumerate((2, 5)):   # a-d: gamma = 2; e-h: gamma = 5 (12 Dec 2026)
    axs = AXS[row]; ylab = []
    for ax, (m, t) in zip(axs, MET2):
        y = 0; k = XS[m][0]
        for n, p in SL.items():
            f = p / "slide_eval/bootstrap_deltas.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f); d = d[(d.comparison == f"SuperSpot vs spatial g{g}") & (d.metric == m)].set_index("arm")
            for a, al in AR:
                if a in d.index:
                    r = d.loc[a]; sig = r.lo > 0 or r.hi < 0
                    ax.errorbar(k * r.delta, -y, xerr=[[k * (r.delta - r.lo)], [k * (r.hi - r.delta)]], fmt="o", ms=3, color=COL[n],
                                alpha=1.0 if sig else 0.35, elinewidth=0.8, capsize=0)
                if m == MET2[0][0]:
                    ylab.append(f"{n}: {al}")
                y += 1
            y += 0.6
        ax.axvline(0, **ZERO); ax.set_xlabel(XS[m][1] + f"\nSuperSpot − spatial (γ = {g})")
        ax.xaxis.set_major_locator(plt.MaxNLocator(3 if m == "domain_NMI" else 4))     # avoid touching tick labels (ΔNMI)
    ticks = []; y = 0
    for n, p in SL.items():
        if (p / "slide_eval/bootstrap_deltas.csv").exists():
            for _ in AR:
                ticks.append(-y); y += 1
            y += 0.6
    axs[0].set_yticks(ticks, ylab[:len(ticks)])   # 7.5 pt, same as every other tick label
    for j, (ax, L) in enumerate(zip(axs, "abcd" if row == 0 else "efgh")):
        letter(ax, L, -0.06 if j else -0.95, 1.01)
axs = AXS[0]
_h1 = axs[0].errorbar([], [], xerr=[], fmt="o", ms=3, color="#2C3E50", elinewidth=0.8, capsize=0)
_h2 = axs[0].errorbar([], [], xerr=[], fmt="o", ms=3, color="#2C3E50", alpha=0.35, elinewidth=0.8, capsize=0)
fig.legend([_h1, _h2], [SIG_LABEL, NS_LABEL], loc="upper center", ncol=2, bbox_to_anchor=(0.55, 0.93))
save_png(fig, OUT / "S_bootstrap_superspot.png")
caps["S_bootstrap_superspot"] = (
    "**Supplementary Figure | SuperSpot versus spatial pooling with 95% intervals.** Difference SuperSpot minus spatial "
    "pooling at the same mean metaspot size, γ = 2 (a–d) and γ = 5 (e–h), for every slide and segmentation strategy. Error bars: spatial-block "
    "bootstrap (500 µm blocks, 1,000 resamples, paired draws). Solid symbols: the 95% interval excludes zero (significant); faded: it includes zero. Purity and accuracy differences in percentage points. In the CRC slides "
    "SuperSpot gives purer metaspots and better TF → cell type prediction; in tonsil and SPATCH the differences are near "
    "zero; domain agreement is not improved.")
with open(OUT / "captions.md", "w") as fh:
    fh.write("\n\n".join(f"`{k}.png` — {v}" for k, v in caps.items()) + "\n")
print(DD[DD.metric == "TF_class_bal_acc"].round(3).to_string())
