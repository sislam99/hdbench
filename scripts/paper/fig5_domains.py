"""Figure 5: expression-aware metaspots beat spatial pooling and sharpen tissue domains, also for BANKSY."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
from sklearn.metrics import normalized_mutual_info_score as nmi

from style import ZERO, ARMS, C_ARM, C_SLIDE, MM, SLIDES, W2, clean_map, grid_img, letter, save

fig = plt.figure(figsize=(W2, 145 * MM))
gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.0], hspace=0.22, left=0.03, right=0.99, top=0.95, bottom=0.07)
top = gs[0].subgridspec(1, 3, width_ratios=[0.32, 1.25, 1], wspace=0.3)
bot = gs[1].subgridspec(1, 4, wspace=0.04)

# a: SuperSpot - spatial (gamma 2), every slide x arm, three metrics
MET = [("class_purity", "Cell-type purity"), ("TF_class_bal_acc", "TF → cell type"), ("TF_scRNA_concordance", "TF vs scRNA")]
ax = fig.add_subplot(top[1]); names = list(SLIDES); y = 0; ticks = []; npos = ntot = 0
for n in names:
    d = pd.read_csv(SLIDES[n] / "bootstrap_deltas.csv"); d = d[d.comparison == "SuperSpot vs spatial g2"]
    for k, (m, ml) in enumerate(MET):
        q = d[d.metric == m]
        if q.empty:
            continue
        for j, (a, al) in enumerate(ARMS):
            r = q[q.arm == a]
            if r.empty:
                continue
            r = r.iloc[0]; sig = r.lo > 0
            ax.errorbar(r.delta, -(y + j * 0.18), xerr=[[r.delta - r.lo], [r.hi - r.delta]], fmt="o", ms=2.4, color=C_SLIDE[n],
                        alpha=1.0 if sig else 0.35, elinewidth=0.6, capsize=0)
            if n.startswith("CRC"):
                npos += sig; ntot += 1
        ticks.append((-(y + 0.27), f"{n.replace(' colon', '')}: {ml}"))
        y += 1
    y += 0.4
ax.axvline(0, **ZERO); ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks])
ax.set_xlabel("SuperSpot − spatial (γ2)"); ax.tick_params(axis="y", length=0)
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerErrorbar
_h1 = ax.errorbar([], [], xerr=[], fmt="o", ms=3, color="#2C3E50", elinewidth=0.8, capsize=0)
_h2 = ax.errorbar([], [], xerr=[], fmt="o", ms=3, color="#2C3E50", alpha=0.35, elinewidth=0.8, capsize=0)
ax.legend([_h1, _h2], ["95% CI excludes 0\n(significant)", "95% CI includes 0"], loc="lower right", frameon=False,
          handlelength=2.2, labelspacing=0.8, handler_map={type(_h1): HandlerErrorbar(xerr_size=0.6)})
letter(ax, "a", -0.42)

# b: NMI, hdbench Leiden vs BANKSY, cells / g2 / g5, every slide (10 domains)
ax = fig.add_subplot(top[2]); B = []
for n, p in SLIDES.items():
    B.append(pd.read_csv(p / "banksy_metrics.csv").assign(sample=n))
B = pd.concat(B); B = B[B.target_k == 10]
SETS = [("units", "cells"), ("superspot_g2", "γ2"), ("superspot_g5", "γ5")]
for i, n in enumerate(names):
    for k_, (meth, mk, fill) in enumerate((("hdbench Leiden (smoothed PCA)", "^", False), ("BANKSY", "D", True))):
        v = [B[(B["sample"] == n) & (B.set == s) & (B.method == meth)].NMI for s, _ in SETS]
        v = [x.iloc[0] if len(x) else np.nan for x in v]
        xs = i + np.array([-0.25, 0, 0.25]) + (k_ - 0.5) * 0.06
        ax.plot(xs, v, "-" + mk, color=C_SLIDE[n], ms=2.8, lw=0.8, mfc=C_SLIDE[n] if fill else "white", alpha=0.95)
ax.set_xticks(range(len(names)), [n.replace(" colon", "")for n in names]); ax.set_ylabel("NMI (vs reference)")
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], color="grey", marker="^", mfc="white", ms=3, label="Leiden (smoothed PCA):\ncells, γ2, γ5"),
                   Line2D([], [], color="grey", marker="D", ms=3, label="BANKSY (neighbour features):\ncells, γ2, γ5")], loc="center left", bbox_to_anchor=(0.0, 0.3), handlelength=1.6)
letter(ax, "b", -0.22); ax.tick_params(axis="x", labelsize=7)   # 7 pt: slide names would touch

# c-e: CRC P2 maps, pathologist vs BANKSY cells vs BANKSY + SuperSpot g5 (five domains)
E = SLIDES["CRC P2"]; ref = pd.read_parquet(E / "ref.parquet")
RC = {"Neoplasm": "#C0392B", "Connective Tissue": "#D5B895", "Non-neoplastic Epithelium": "#2E86C1", "Smooth Muscle": "#7D3C98", "Vessels": "#17A589"}
tr = ref.truth_region.astype(object).to_numpy(); ok = pd.notna(tr)
panels = [("Pathologist", None), ("BANKSY, cells", "units"), ("BANKSY, γ2", "superspot_g2"), ("BANKSY, γ5", "superspot_g5")]
for j, (t, s) in enumerate(panels):
    ax = fig.add_subplot(bot[j])
    if s is None:
        lab = np.array([RC[v] if isinstance(v, str) else "#FFFFFF" for v in tr]); sub = f"{t}\nannotation"
    else:
        d = pd.read_parquet(E / f"banksy_dom_{s}_k5.parquet")["dom"].astype(object).to_numpy()
        o = ok & (d != "nan") & pd.notna(d)
        ct = pd.crosstab(d[o], tr[o]); mp = {i: RC[ct.loc[i].idxmax()] for i in ct.index}
        lab = np.array([mp.get(v, "#FFFFFF") if okk else "#FFFFFF" for v, okk in zip(d, ok)]); BM = pd.read_csv(E / "banksy_metrics.csv"); v = BM[(BM.target_k == 5) & (BM.method == "BANKSY") & (BM.set == s)].NMI.iloc[0]
        sub = f"{t}\nNMI = {v:.2f}"  # same value as Fig. 1g / panel b
    img = grid_img(ref.array_row8, ref.array_col8, np.array([to_rgba(c) for c in lab]), ref.x.to_numpy(), ref.y.to_numpy())
    ax.imshow(img, interpolation="nearest"); clean_map(ax); ax.set_title(sub, va="bottom")
    if j == 0:
        letter(ax, "c", -0.08, 1.03)
        n_ = 1000 / 8; ax.plot([10, 10 + n_], [img.shape[0] - 10] * 2, color="k", lw=2)
        ax.text(10 + n_ / 2, img.shape[0] - 30, "1 mm", ha="center", va="bottom", fontsize=6.5)
fig.legend(handles=[Patch(color=c, label=k.replace("Neoplasm", "Tumour")) for k, c in RC.items()], ncol=5, loc="lower center",
           bbox_to_anchor=(0.5, 0.03), fontsize=6.5)
save(fig, "Fig5_domains")
print("saved", npos, ntot)
