"""Cross-patient replication (whole slides): P2 (pathologist reference) vs P1 (RCTD-compartment reference).

Usage:
    python scripts/figures_patients.py <out dir> P2=<slide_eval dir> P1=<slide_eval dir> [P5=...]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
PAT = dict(a.split("=", 1) for a in sys.argv[2:])
M = pd.concat([pd.read_csv(Path(p) / "metrics.csv").assign(patient=k) for k, p in PAT.items()], ignore_index=True)
M.to_csv(OUT / "metrics_by_patient.csv", index=False)
sys.path.insert(0, str(Path(__file__).parent))
from si_style import ZERO, C_ARM, C_LEVEL, C_PAT, letter, save_png  # noqa: E402

PCOL = {p: C_PAT[p] for p in PAT}
PLAB = {p: f"CRC {p}" for p in PAT}
ARM = {"grid8um": "8 µm grid", "bin2cell": "Bin2cell", "enact_area": "ENACT", "enact_area_exp4um": "ENACT +4 µm"}
arms = [a for a in ARM if a in set(M.arm)]

fig, axs = plt.subplots(2, 4, figsize=(7.6, 4.9))
# a-d: cells per segmentation arm, per patient
specs = [("median_genes", "Genes per cell"), ("TF_class_bal_acc", "Cell-type accuracy\n(from TF activity)"),
         ("TF_scRNA_concordance", "TF fidelity vs\nmatched scRNA (r)"), ("median_marker_TF_AUROC", "Marker-TF AUROC")]
for ax, (m, yl), L in zip(axs[0], specs, "abcd"):
    U = M[M.set == "units"]
    w = 0.8 / len(PAT)
    for i, p in enumerate(PAT):
        v = U[U.patient == p].set_index("arm").reindex(arms)[m]
        ax.bar(np.arange(len(arms)) + (i - (len(PAT) - 1) / 2) * w, v, width=w, color=PCOL[p], label=PLAB[p])
    ax.set_xticks(range(len(arms)), [ARM[a] for a in arms], rotation=40, ha="right")
    lo, hi = np.nanmin(U[m]), np.nanmax(U[m]); ax.set_ylim(max(0, lo - 0.25 * (hi - lo)), hi + 0.1 * (hi - lo))
    ax.set_ylabel(yl); letter(ax, L, -0.42, 1.02)
axs[0, 0].set_ylim(0, 680); axs[0, 0].legend(loc="upper left", handlelength=1)
# e-g: SuperSpot minus spatial at gamma 2 and 5, each dot one arm, per patient
for ax, (m, t), L in zip(axs[1, :3], [("class_purity", "Δ cell-type purity"), ("TF_class_bal_acc", "Δ cell-type accuracy"),
                                      ("TF_scRNA_concordance", "Δ scRNA fidelity (r)")], "efg"):
    for i, p in enumerate(PAT):
        for j, g in enumerate((2, 5)):
            Q = M[M.patient == p].set_index(["arm", "set"])[m]
            d = [Q.get((a, f"superspot_g{g}")) - Q.get((a, f"spatial_g{g}")) for a in arms]
            x = j * 1.2 + (i - (len(PAT) - 1) / 2) * 0.3
            ax.scatter(np.full(len(d), x), d, color=PCOL[p], s=14, edgecolor="k", linewidths=0.3, zorder=3)
            ax.hlines(np.nanmean(d), x - 0.12, x + 0.12, color=PCOL[p], lw=2)
    lo_, hi_ = ax.get_ylim()
    if lo_ >= -0.02 * (hi_ - lo_):
        ax.set_ylim(-0.06 * (hi_ - lo_), hi_)       # pad below 0 so the zero line and points at 0 stay visible
    ax.axhline(0, **ZERO)   # 0 = no difference
    ax.set_xticks([0, 1.2], ["γ = 2", "γ = 5"]); ax.set_xlim(-0.6, 1.8)
    ax.set_ylabel(t + "\nSuperSpot − spatial"); letter(ax, L, -0.42, 1.02)
# h: depth-fidelity trade-off, ENACT +4 um, per patient; marker colour = unit level
ax = axs[1, 3]
xs, LV = ["units", "superspot_g2", "superspot_g5"], ["cells", "γ2", "γ5"]
for p in PAT:
    Q = M[(M.patient == p) & (M.arm == "enact_area_exp4um")].set_index("set")
    ax.plot(Q.loc[xs, "median_genes"], Q.loc[xs, "TF_scRNA_concordance"], "-", color=PCOL[p], lw=1.2, zorder=2)
    for s, lv in zip(xs, LV):
        ax.scatter(Q.loc[s, "median_genes"], Q.loc[s, "TF_scRNA_concordance"], s=22, color=C_LEVEL[lv], edgecolor=PCOL[p],
                   linewidths=1.0, zorder=3)
ax.set_xscale("log"); ax.set_xlabel("Genes per unit (ENACT +4 µm)")
ax.set_xticks([200, 500, 1000, 2000], ["200", "500", "1000", "2000"]); ax.minorticks_off(); ax.set_ylabel("scRNA fidelity (r)"); ax.set_ylim(0.81, 0.965)
from matplotlib.lines import Line2D as _L  # noqa: E402
hl = [_L([], [], color=PCOL[p], lw=1.2, label=PLAB[p]) for p in PAT] + \
     [_L([], [], ls="", marker="o", ms=4.5, mfc=C_LEVEL[lv], mec="k", mew=0.5, label=lv) for lv in LV]
ax.legend(handles=hl, loc="upper left", bbox_to_anchor=(1.02, 1.0), ncol=1, handlelength=1.2, borderaxespad=0)
letter(ax, "h", -0.42, 1.02)
fig.tight_layout(w_pad=1.0, h_pad=1.4)
# shared key for e-g, centred under those three panels
x0, x1 = axs[1, 0].get_position().x0, axs[1, 2].get_position().x1
fig.subplots_adjust(bottom=fig.subplotpars.bottom + 0.045)
kh = [_L([], [], ls="", marker="o", ms=4.5, mfc="white", mec="k", mew=0.6, label="reconstruction strategy"),
      _L([], [], color="k", lw=2, label="patient mean")]
fig.legend(handles=kh, loc="lower center", bbox_to_anchor=((x0 + x1) / 2, 0.0), ncol=2, frameon=False,
           handlelength=1.4, columnspacing=1.5)
save_png(fig, OUT / "Fig_patients.png")
print("saved", OUT / "Fig_patients.png")
