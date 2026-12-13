"""Supplementary figures for the three-patient replication (10x CRC P1, P2, P5): per-arm deltas and domain maps.

Usage:
    python scripts/figures_supp_patients.py <out dir>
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
from sklearn.metrics import normalized_mutual_info_score as nmi

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
PAT = {"P1": Path("runs/crc_p1_wholeslide/slide_eval"), "P2": Path("runs/crc_wholeslide/slide_eval"),
       "P5": Path("runs/crc_p5_wholeslide/slide_eval")}
TRUTH = {"P2": "pathologist annotation (SpaceHack)", "P1": "10x RCTD compartments", "P5": "10x RCTD compartments"}
ARMS = [("grid8um", "8 µm grid"), ("bin2cell", "Bin2cell"), ("enact_area", "ENACT"), ("enact_area_exp4um", "ENACT +4 µm")]
MET = [("class_purity", "Cell-type purity"), ("TF_class_bal_acc", "Cell-type accuracy"), ("TF_scRNA_concordance", "scRNA fidelity (r)"),
       ("median_marker_TF_AUROC", "Marker-TF AUROC"), ("domain_NMI", "Domain NMI")]
caps = {}
sys.path.insert(0, str(Path(__file__).parent))
from si_style import C_LEVEL, letter, save_png  # noqa: E402  (Arial, main-figure type scale)
from _gridimg import imshow_bins, snap_to_grid
from matplotlib.colors import to_rgba

# ---- 1. heatmap of SuperSpot - spatial per arm x patient x gamma
M = {p: pd.read_csv(d / "metrics.csv").set_index(["arm", "set"]) for p, d in PAT.items()}
fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.7), sharey=True); plt.subplots_adjust(wspace=0.05)
for ax, g in zip(axs, [2, 5]):
    cols, H = [], []
    for p in PAT:
        for a, al in ARMS:
            cols.append(f"CRC {p}: {al}")
            H.append([M[p].loc[(a, f"superspot_g{g}"), m] - M[p].loc[(a, f"spatial_g{g}"), m] for m, _ in MET])
    H = np.array(H).T
    im = ax.imshow(H, cmap="RdBu_r", vmin=-0.06, vmax=0.06, aspect="auto")
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            ax.text(j, i, f"{H[i, j]:+.3f}".replace("+0.", "+.").replace("-0.", "−."), ha="center", va="center", fontsize=5,
                    color="white" if abs(H[i, j]) > 0.04 else "black")
    ax.set_xticks(range(len(cols)), cols, rotation=55, ha="right", rotation_mode="anchor", fontsize=6.5)
    ax.set_yticks(range(len(MET)), [t for _, t in MET])
    for k in (3.5, 7.5):
        ax.axvline(k, color="k", lw=0.8)
    ax.text(0.5, 1.02, f"γ = {g}", transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
    letter(ax, "ab"[g == 5], -0.02 if g == 5 else -0.27, 1.02)
cb = fig.colorbar(im, ax=axs, fraction=0.02, pad=0.01); cb.set_label("SuperSpot − spatial pooling")
save_png(fig, OUT / "S_patients_delta_heatmap.png", dpi=250)
caps["S_patients_delta_heatmap"] = (
    "**Supplementary Figure | SuperSpot versus spatial pooling in every patient and segmentation arm.** Each cell is the "
    "difference SuperSpot minus spatial pooling (same γ, so the same mean metaspot size) for one whole slide (10x colorectal "
    "cancer patients P1, P2, P5) and one segmentation strategy. Rows: cell-type purity of metaspots (RCTD labels), balanced "
    "accuracy of predicting cell type from TF activity (spatial-block cross-validation), Pearson r of cell-type TF profiles with "
    "the matched Chromium Flex scRNA, median marker-TF AUROC, and NMI of Leiden domains with the reference regions. **a**, γ = 2; **b**, γ = 5. Red = "
    "SuperSpot better. At γ = 2 purity and scRNA fidelity favour SuperSpot in all 12 patient × arm combinations and "
    "cell-type accuracy in 11 of 12 (P1 8 µm grid −0.003); P5 shows the largest gains. At γ = 5 the gains shrink. Domain NMI is "
    "not consistently changed by SuperSpot relative to spatial pooling.")

# ---- 2. domain maps vs reference
ALLN = ["Neoplasm", "Tumor", "Non-neoplastic Epithelium", "Intestinal Epithelial", "Connective Tissue", "Fibroblast",
        "Smooth Muscle", "Vessels", "Endothelial", "B cells", "T cells", "Myeloid", "Neuronal"]
NC = dict(zip(ALLN, ["#b2182b", "#ef8a62", "#2166ac", "#67a9cf", "#d9c38c", "#a6761d", "#7b3294", "#1b9e77", "#66c2a5",
                     "#e7298a", "#fdb4e0", "#ffd92f", "#666666"]))
fig, axs = plt.subplots(3, 3, figsize=(7.6, 7.9)); plt.subplots_adjust(wspace=0.04, hspace=0.24)
def clean(ax):
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
LEG = []
for r, (p, d) in enumerate(PAT.items()):
    ref = pd.read_parquet(d / "ref.parquet")
    ref = snap_to_grid(ref, ref.array_row8.to_numpy(), ref.array_col8.to_numpy(), ref.x.to_numpy(), ref.y.to_numpy(), 1.0)
    xy = ref[["x", "y"]].to_numpy()
    tr = ref.truth_region.astype(object).to_numpy(); ok = pd.notna(tr)
    present = set(pd.Series(tr[ok]).unique()); names = [n for n in ALLN if n in present]   # one fixed category order for every legend
    sub = np.arange(len(ref))[ok]
    imshow_bins(axs[r, 0], xy[sub, 0], xy[sub, 1], np.array([to_rgba(NC[n]) for n in tr[sub]]), 1.0)
    clean(axs[r, 0]); axs[r, 0].text(-0.03, 0.5, f"CRC {p}", transform=axs[r, 0].transAxes, rotation=90, ha="right",
                                     va="center", fontsize=8, fontweight="bold")
    axs[r, 0].set_title(f"Reference:\n{TRUTH[p]}", fontsize=7.5, fontweight="bold", color="k", pad=12)   # same style and height as the column headers
    for c, (s, t) in enumerate([("units", "Leiden (smoothed PCA):\nENACT +4 µm cells"), ("superspot_g2", "Leiden (smoothed PCA):\nSuperSpot γ2")], 1):
        dm = pd.read_parquet(d / f"dom_enact_area_exp4um__{s}.parquet")["dom"].astype(object).to_numpy()
        o = ok & pd.notna(dm)
        ct = pd.crosstab(dm[o], tr[o])
        mp = {i: NC[ct.loc[i].idxmax()] for i in ct.index}          # each domain -> its majority reference region
        s3 = np.arange(len(ref))[o]
        imshow_bins(axs[r, c], xy[s3, 0], xy[s3, 1], np.array([to_rgba(mp.get(x, "#c8c8c8")) for x in dm[s3]]), 1.0)
        clean(axs[r, c]); axs[r, c].set_title(t if r == 0 else "", fontsize=7.5, fontweight="bold", color="k", pad=12)
        axs[r, c].text(0.5, -0.02, f"NMI = {nmi(tr[o].astype(str), dm[o].astype(str)):.2f}", transform=axs[r, c].transAxes,
                       ha="center", va="top", fontsize=6.5)
    DISP = {"Neoplasm": "Tumour region (annotated)", "Tumor": "Tumour-cell rich (RCTD)"}
    LEG.append([Patch(color=NC[n], label=DISP.get(n, n)) for n in names])
# all three legends start at the same x (right of the widest map) and at the top of their row
for ax in axs.ravel():
    ax.apply_aspect()
X = max(ax.get_position().x1 for ax in axs[:, 2]) + 0.012
for r, h in enumerate(LEG):
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(X, axs[r, 2].get_position().y1), borderaxespad=0, fontsize=6.5,
               handlelength=1, handleheight=1)
save_png(fig, OUT / "S_patients_domains.png", dpi=250)
caps["S_patients_domains"] = (
    "**Supplementary Figure | Whole-slide spatial domains in three colorectal tumours.** Left, reference regions: the "
    "pathologist annotation for P2; for P1 and P5 (no pathologist annotation) compartments derived from 10x's RCTD "
    "deconvolution. Middle and right, ten Leiden domains (neighbourhood-smoothed expression PCA) on ENACT +4 µm cells "
    "and on SuperSpot γ = 2 metaspots; each domain is coloured by the reference region holding most of its bins (several "
    "domains can share a colour). For P1/P5, 'Tumour region' is 10x's annotated tumour area and other compartments are the "
    "majority RCTD cell type within 50 µm. NMI against the reference under each map. Every patient's domain maps recover the tumour, epithelium, "
    "stroma and muscle layers; the RCTD-derived references for P1/P5 are partly circular with the expression used for domains, "
    "so only P2 is an independent test. In P2 SuperSpot recovers the non-neoplastic mucosa as one clean domain, whereas at "
    "cell level it fragments into epithelium and stroma.")
with open(OUT / "captions.md", "a") as fh:
    fh.write("\n\n" + "\n\n".join(f"`{k}.png` — {v}" for k, v in caps.items()) + "\n")
print("done")
