"""Tumour vs matched-normal colon: profiles across the epithelium-stroma edge (same definition for all slides).

Usage:
    python scripts/figures_tumour_normal.py runs/edge <out dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ED = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
P = pd.concat([pd.read_parquet(f) for f in sorted(ED.glob("edge_*.parquet"))], ignore_index=True)
S = pd.concat([pd.read_csv(f) for f in sorted(ED.glob("edge_*_summary.csv"))], ignore_index=True)
sys.path.insert(0, str(Path(__file__).parent))
from si_style import ZERO, C_LEVEL, C_SLIDE, GAP, letter, save_png  # noqa: E402  (Arial, main-figure type scale)
import matplotlib.patheffects as pe  # noqa: E402
COL = {"tumour_P1": C_SLIDE["CRC P1"], "tumour_P2": C_SLIDE["CRC P2"], "tumour_P5": C_SLIDE["CRC P5"], "normal_P5": C_SLIDE["Normal P5"]}
LAB = {"tumour_P2": "CRC P2", "tumour_P1": "CRC P1", "tumour_P5": "CRC P5", "normal_P5": "Normal colon P5"}
samples = [s for s in COL if s in set(P["sample"])]
FEATS = [("IRF1", "IRF1 (interferon)"), ("SPI1", "SPI1 (macrophage)"), ("NFKB1", "NF-κB1"), ("SPP1^CD44", "SPP1" + GAP + "CD44"),
         ("MYC", "MYC (proliferation)"), ("E2F1", "E2F1 (cell cycle)"), ("TWIST1", "TWIST1 (fibroblast)"), ("ASCL2", "ASCL2 (crypt stem)")]
XL = "Distance to edge (µm)"
fig, axs = plt.subplots(3, 4, figsize=(7.6, 6.4), gridspec_kw=dict(height_ratios=[1, 1, 1.05]))
plt.subplots_adjust(wspace=0.6, hspace=0.6)
for ax, (f, t) in zip(axs[:2].ravel(), FEATS):
    for s in samples:
        q = P[(P["sample"] == s) & (P["set"] == "units")].set_index("dist_um")[f]
        ax.plot(q.index, q.values, color=COL[s], lw=1.3, label=LAB[s])
    ax.axvline(0, color="k", lw=0.6); ax.axvspan(0, 40, color="#ffe9a8", alpha=0.6, lw=0)
    ax.set_xlabel(XL); ax.set_ylabel(t + "\nmean activity" if "^" not in f else "Mean LR score")
    if "^" in f:
        ax.set_ylim(0, 0.078); ax.text(0.98, 0.98, t, transform=ax.transAxes, ha="right", va="top", fontsize=7.5, fontweight="bold")
h, l = axs[0, 0].get_legend_handles_labels()
h.append(plt.Rectangle((0, 0), 1, 1, color="#ffe9a8", alpha=0.6, lw=0)); l.append("0–40 µm rim")
fig.legend(h, l, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 0.965))
for k, L in enumerate("abcdefgh"):
    letter(axs.ravel()[k], L, -0.42, 1.03)
# i: rim contrast per sample for inflammatory features
ax = axs[2, 0]; fr = ["IRF1", "SPI1", "NFKB1", "STAT1", "SPP1^CD44"]
R = S[(S["set"] == "units") & S.feature.isin(fr)].pivot(index="feature", columns="sample", values="rim_contrast").reindex(fr)
w = 0.8 / len(samples)
for i, s in enumerate(samples):
    ax.bar(np.arange(len(fr)) + (i - (len(samples) - 1) / 2) * w, R[s], width=w, color=COL[s], label=LAB[s])
ax.axhline(0, **ZERO); ax.set_xticks(range(len(fr)), [{"NFKB1": "NF-κB1"}.get(x, x).replace("^", GAP) for x in fr], rotation=90)
ax.set_ylabel("Rim contrast (SD)\n0–40 µm vs far stroma")
letter(ax, "i", -0.42, 1.03)
# j: epithelial programs
ax = axs[2, 1]; fe = ["MYC", "E2F1", "ASCL2"]
E2 = S[(S["set"] == "units") & S.feature.isin(fe)].pivot(index="feature", columns="sample", values="epithelium_mean").reindex(fe)
for i, s in enumerate(samples):
    ax.bar(np.arange(len(fe)) + (i - (len(samples) - 1) / 2) * w, E2[s], width=w, color=COL[s])
ax.set_xticks(range(len(fe)), fe); ax.set_ylabel("Mean activity\nin epithelium")
letter(ax, "j", -0.42, 1.03)
# k-l: graining effect on the IRF1 rim, tumour P5 vs normal; colour = unit level
for j, s in enumerate(["tumour_P5", "normal_P5"]):
    ax = axs[2, 2 + j]
    for st, lab in [("units", "cells"), ("superspot_g2", "γ2"), ("superspot_g5", "γ5")]:
        q = P[(P["sample"] == s) & (P["set"] == st)].set_index("dist_um")["IRF1"]
        ax.plot(q.index, q.values, color=C_LEVEL[lab], lw=1.3, label=lab)   # plain lines, same weight as a-h
    ax.axvline(0, color="k", lw=0.6); ax.axvspan(0, 40, color="#ffe9a8", alpha=0.6, lw=0)
    ax.set_xlabel(XL); ax.set_ylabel("IRF1 mean activity")
    ax.text(0.98, 1.0, LAB[s], transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, fontweight="bold", color=COL[s])
    letter(ax, "kl"[j], -0.42, 1.03)
    if j == 0:
        ax.legend(loc="lower right", handlelength=1.5)
save_png(fig, OUT / "Fig_tumour_vs_normal.png")
cap = ("**Figure | Tumour versus matched normal colon across the epithelial edge.** One epithelial-edge definition is applied to all three "
       "Visium HD slides from the same 10x study (epithelium = 8 µm bins with high EPCAM/KRT8/KRT20/CDH17; signed distance, < 0 inside epithelium): colorectal "
       "tumours P1, P2 and P5 and normal colon from patient P5 (a same-patient tumour/normal pair). **a–h**, Mean TF activity (CollecTRI + ULM, ENACT +4 µm cells) or "
       "local ligand–receptor score versus distance to the epithelial edge; shaded, 0–40 µm rim. **i**, Rim contrast (rim minus far stroma, "
       "in s.d.) for inflammatory/myeloid features. **j**, Mean activity of tumour/stem programs inside epithelium. **k,l**, IRF1 profile for "
       "cells (grey) and SuperSpot γ = 2 (light blue) and γ = 5 metaspots (dark blue) in the P5 tumour/normal pair. SPP1→CD44 is testable in tumours P2 and P5 only (too sparse in P1 and normal colon). In "
       "normal colon IRF1 is high inside the epithelium and falls into the lamina propria (no outer peak). Toroidal-shift permutation "
       "tests (1,000 shifts; Supplementary Table) show that raised IRF1/NF-κB1 next to the epithelium also occurs in normal colon "
       "(p = 0.001), whereas the macrophage (SPI1) rim and SPP1 → CD44 are tumour-specific: SPI1 p = 0.016 and SPP1 → CD44 p = 0.001 in "
       "P2, SPP1 → CD44 p = 0.038 in P5, none significant in P1 or normal colon. The tumour-specific rim therefore varies between patients.")
(OUT / "Fig_tumour_vs_normal_caption.md").write_text(cap + "\n")
print(S[S["set"] == "units"].pivot(index="feature", columns="sample", values="rim_contrast").round(2))
print(S[S["set"] == "units"].pivot(index="feature", columns="sample", values="epithelium_mean").round(2))
