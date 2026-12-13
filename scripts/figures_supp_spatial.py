"""Supplementary spatial figures: feature maps per segmentation method x graining, with references.

Usage:
    python scripts/figures_supp_spatial.py <out dir>
"""
import os
import sys
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score as nmi

from hdbench import evaluate as E
from hdbench import find_domains
from hdbench.lr import local_lr

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
TON = Path(os.environ.get("HDBENCH_DATA_ROOT", Path(__file__).resolve().parents[3])) / "hd_tonsil_if/runs/windows"; CRC = Path("runs/windows")
PXT, PXC = 1 / 0.32518150224620584, 1 / 0.2737012522439323
SEGS = [("grid8um", "8 µm grid"), ("bin2cell", "Bin2cell"), ("enact_area", "ENACT"), ("enact_area_exp4um", "ENACT +4 µm")]
SETS = [("units", "Cells / bins"), ("superspot_g2", "SuperSpot γ2"), ("superspot_g5", "SuperSpot γ5")]
sys.path.insert(0, str(Path(__file__).parent))
from si_style import C_LEVEL, GAP, save_png  # noqa: E402  (Arial, 8 / 7.5 / 6.5 pt type scale of the main figures)

LEVEL_TAG = {"units": ("Cells / bins", C_LEVEL["cells"], "k"), "superspot_g2": ("SuperSpot γ2", C_LEVEL["γ2"], "k"),
             "superspot_g5": ("SuperSpot γ5", C_LEVEL["γ5"], "white")}


def row_tag(ax, s):
    # plain black row label just left of the first data column (the reference panel is shifted left to make room)
    ax.text(-0.05, 0.5, LEVEL_TAG[s][0], transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=7.5,
            fontweight="bold", color="k")
caps = {}
_cache = {}


def load(win_dir, seg, s):
    key = (str(win_dir), seg, s)
    if key not in _cache:
        units = ad.read_h5ad(win_dir / seg / "units.h5ad")
        u = units if s == "units" else ad.read_h5ad(win_dir / seg / f"{s}.h5ad")
        _cache[key] = (units, u)
    return _cache[key]


def on_ref(win_dir, seg, s, xy, px, feat=None, lr=None, values=None):
    units, u = load(win_dir, seg, s)
    uidx, unear = E.nearest_unit(np.asarray(units.obsm["spatial"])[:, :2], xy, 15 * px)
    idx = uidx if s == "units" else units.obs[f"ms_{s}"].astype(int).to_numpy()[uidx]
    if values is not None:
        v = values
    elif lr:
        v = local_lr(u, [lr])[lr].to_numpy()
    else:
        v = pd.DataFrame(np.asarray(u.obsm["tf_ulm"], float), columns=u.uns["tf_ulm_names"])[feat].to_numpy()
    out = np.asarray(v)[idx].astype(object if values is not None and np.asarray(v).dtype.kind in "OUS" else float)
    if out.dtype != object:
        out[~unear] = np.nan
    return out


def clean(ax):
    ax.set_aspect("equal"); ax.invert_yaxis(); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def grid_figure(name, title, win, ref, px, truth_panel, feats, cap):
    """rows = features, columns = truth + 4 methods x (cells, SS g2, SS g5) -> one figure per feature."""
    xy = ref[["x", "y"]].to_numpy()
    for fname, kind, label, cmap in feats:
        fig, axs = plt.subplots(len(SETS), len(SEGS) + 1, figsize=(8.2, 5.6))
        plt.subplots_adjust(wspace=0.12, hspace=0.12)
        for r in range(len(SETS)):
            axs[r, 0].set_axis_off()
            b_ = axs[r, 0].get_position(); axs[r, 0].set_position([b_.x0 - 0.045, b_.y0, b_.width, b_.height])  # room for row labels
        truth_panel(axs[0, 0])
        vals = {}
        for (seg, sl) in SEGS:
            for (s, setl) in SETS:
                vals[(seg, s)] = on_ref(win, seg, s, xy, px, **({"lr": fname} if kind == "lr" else {"feat": fname}))
        allv = np.concatenate([v[np.isfinite(v)] for v in vals.values()])
        if kind == "lr":
            vmin, vmax = 0, np.percentile(allv, 99)
        else:
            vmax = np.percentile(np.abs(allv), 98); vmin = -vmax
        for c, (seg, sl) in enumerate(SEGS, 1):
            for r, (s, setl) in enumerate(SETS):
                ax = axs[r, c]; v = vals[(seg, s)]
                sc_ = ax.scatter(xy[:, 0], xy[:, 1], c=v, s=0.75, marker="s", linewidths=0, cmap=cmap, vmin=vmin, vmax=vmax,
                                 rasterized=True)
                clean(ax)
                if r == 0:
                    ax.set_title(sl, fontweight="bold", fontsize=7.5)
                if c == 1:
                    row_tag(ax, s)
        cb = fig.colorbar(sc_, ax=axs[:, 1:], fraction=0.015, pad=0.01)
        cb.set_label(label.replace("→", GAP) + (" (LR score)" if kind == "lr" else ""))
        fn = f"{name}_{fname.replace('^', '-')}"
        save_png(fig, OUT / f"{fn}.png", dpi=250)
        caps[fn] = cap.format(label=label)
        print("saved", fn, flush=True)


# ------------------------------------------------------------------------------- tonsil
ref_t = pd.read_parquet(TON / "eval/ref_follicle_rich.parquet")


def tonsil_truth(ax):
    xy = ref_t[["x", "y"]].to_numpy(); v = ref_t.CD20.to_numpy(); lo, hi = np.percentile(v, [2, 98])
    ax.set_axis_on(); ax.scatter(xy[:, 0], xy[:, 1], c=v, s=0.75, marker="s", linewidths=0, cmap="magma", vmin=lo, vmax=hi,
                                 rasterized=True); clean(ax)
    ax.text(0.5, -0.06, "CD20 protein (IF)", transform=ax.transAxes, ha="center", va="top", fontsize=6.5)


grid_figure("S_tonsil", "Tonsil, follicle-rich window", TON / "follicle_rich", ref_t, PXT, tonsil_truth,
            [("PAX5", "tf", "PAX5 activity", "RdBu_r"), ("SPIB", "tf", "SPIB activity", "RdBu_r"),
             ("CXCL13^CXCR5", "lr", "CXCL13→CXCR5", "Reds")],
            "**Supplementary Figure | Tonsil (10x Visium HD, fresh frozen) follicle-rich window: {label}.** Left, CD20 "
            "immunofluorescence on the same section. Columns: 8 µm grid, Bin2cell, ENACT (area-weighted) and ENACT with 4 µm "
            "nuclear expansion; rows: cells (or 8 µm bins), SuperSpot γ = 2 and γ = 5 metaspots. All maps are drawn on the same "
            "8 µm reference bins with a shared colour scale. Pooling (γ = 5) sharpens B-cell programs and follicle signalling "
            "in this sparse tissue.")

# ------------------------------------------------------------------------------- CRC P2
ref_c = pd.read_parquet(CRC / "eval/ref_tumor_boundary.parquet"); ref_c = ref_c[ref_c.patho.notna()]
PC = {"Neoplasm": "#d62728", "Connective Tissue": "#8c564b", "Non-neoplastic Epithelium": "#ff9896", "Smooth Muscle": "#bcbd22",
      "Vessels": "#e377c2"}
PNAME = {"Neoplasm": "Tumour", "Connective Tissue": "Connective tissue", "Non-neoplastic Epithelium": "Normal epithelium",
         "Smooth Muscle": "Smooth muscle", "Vessels": "Vessels"}


def crc_truth(ax):
    xy = ref_c[["x", "y"]].to_numpy()
    ax.set_axis_on(); ax.scatter(xy[:, 0], xy[:, 1], c=[PC.get(p, "#fff") for p in ref_c.patho.astype(str)], s=0.75, marker="s",
                                 linewidths=0, rasterized=True); clean(ax)
    ax.text(0.5, -0.06, "Pathologist-annotated regions", transform=ax.transAxes, ha="center", va="top", fontsize=6.5)
    present = [k for k in PC if k in set(ref_c.patho.astype(str))]
    ax.legend(handles=[Patch(color=PC[k], label=PNAME.get(k, k)) for k in present], loc="upper center", bbox_to_anchor=(0.5, -0.16),
              fontsize=6.5, handlelength=1, handleheight=1, frameon=False)


grid_figure("S_crc", "CRC P2, tumour-edge window", CRC / "tumor_boundary", ref_c, PXC, crc_truth,
            [("MYC", "tf", "MYC activity", "RdBu_r"), ("IRF1", "tf", "IRF1 activity", "RdBu_r"),
             ("SPI1", "tf", "SPI1 activity", "RdBu_r"), ("TWIST1", "tf", "TWIST1 activity", "RdBu_r"),
             ("SPP1^CD44", "lr", "SPP1→CD44", "Reds")],
            "**Supplementary Figure | Colorectal cancer P2 (10x Visium HD, FFPE) tumour-edge window: {label}.** Left, the "
            "pathologist annotation (SpaceHack 2023). Columns and rows as for the tonsil figures; shared colour scale per figure. "
            "Tumour programs (MYC) follow the pathologist's tumour, stromal programs (TWIST1) the connective tissue, and the "
            "inflammatory/myeloid rim (IRF1, SPI1, SPP1→CD44) the tumour boundary; the rim is sharpest for cells and SuperSpot γ = 2.")

# ------------------------------------------------------------------------------- domains, all windows
DOMS = [("Tonsil: follicle-rich", TON / "follicle_rich", TON / "eval/ref_follicle_rich.parquet", PXT, "region"),
        ("Tonsil: epithelium + follicles", TON / "epithelium_follicles", TON / "eval/ref_epithelium_follicles.parquet", PXT, "region"),
        ("CRC: tumour edge 1", CRC / "tumor_boundary", CRC / "eval/ref_tumor_boundary.parquet", PXC, "patho"),
        ("CRC: tumour edge 2", CRC / "tumor_boundary_2", CRC / "eval/ref_tumor_boundary_2.parquet", PXC, "patho"),
        ("CRC: mucosa / stroma", CRC / "mucosa_stroma", CRC / "eval/ref_mucosa_stroma.parquet", PXC, "patho"),
        ("CRC: tumour / mucosa", CRC / "tumor_mucosa", CRC / "eval/ref_tumor_mucosa.parquet", PXC, "patho")]
TC = {**PC, "Follicle": "#1f77b4", "Interfollicular": "#2ca02c", "Vessel / stroma": "#17becf", "Epithelium / CD45-": "#c5b0d5"}
fig, axs = plt.subplots(len(DOMS), 4, figsize=(7.0, 10.6))
plt.subplots_adjust(wspace=0.05, hspace=0.25)
for r, (lab, wd, rp, px, col) in enumerate(DOMS):
    ref = pd.read_parquet(rp); ref = ref[ref[col].notna() & (ref[col].astype(str) != "None")]
    xy = ref[["x", "y"]].to_numpy(); truth = ref[col].astype(str).to_numpy()
    if col == "patho":
        truth = np.where(np.isin(truth, ["Vessel", "Veins"]), "Vessels", truth)
    vc = pd.Series(truth).value_counts(normalize=True); k = int((vc >= 0.02).sum())
    axs[r, 0].scatter(xy[:, 0], xy[:, 1], c=[TC.get(t, "#cccccc") for t in truth], s=0.55, marker="s", linewidths=0, rasterized=True)
    clean(axs[r, 0]); axs[r, 0].text(-0.08, 0.5, lab, transform=axs[r, 0].transAxes, rotation=90, ha="right", va="center", fontweight="bold", fontsize=7.5)
    for c, (seg, s, t) in enumerate([("grid8um", "units", "8 µm grid"), ("enact_area_exp4um", "units", "ENACT +4 µm cells"),
                                     ("enact_area_exp4um", "superspot_g5", "SuperSpot γ5")], 1):
        units, u = load(wd, seg, s)
        find_domains(u, method="leiden", n_domains=k, k=15, key_added="dom_k")
        dom = on_ref(wd, seg, s, xy, px, values=u.obs["dom_k"].astype(str).to_numpy())
        ok = pd.notna(dom)
        ct = pd.crosstab(dom[ok], truth[ok]); rr, cc = linear_sum_assignment(-ct.to_numpy())
        mp = {ct.index[a]: TC.get(ct.columns[b], "#999") for a, b in zip(rr, cc)}
        axs[r, c].scatter(xy[:, 0], xy[:, 1], c=[mp.get(d, "#d0d0d0") for d in dom], s=0.55, marker="s", linewidths=0, rasterized=True)
        clean(axs[r, c]); axs[r, c].text(0.5, -0.03, f"NMI {nmi(truth[ok], dom[ok].astype(str)):.2f}", transform=axs[r, c].transAxes,
                                         ha="center", va="top", fontsize=6.5)
        if r == 0:
            axs[r, c].set_title(t, fontweight="bold", fontsize=7.5)
lc = fig.legend(handles=[Patch(color=PC[k], label=PNAME[k]) for k in PC], title="CRC (pathologist)", loc="lower left",
                ncol=3, bbox_to_anchor=(0.06, 0.045), fontsize=6.5, title_fontsize=7.5, handlelength=1, handleheight=1, alignment="left")
fig.legend(handles=[Patch(color=TC[k], label=k.replace("-", "−")) for k in ["Follicle", "Interfollicular", "Vessel / stroma", "Epithelium / CD45-"]],
           title="Tonsil (immunofluorescence)", loc="lower left", ncol=2, bbox_to_anchor=(0.6, 0.045), fontsize=6.5, title_fontsize=7.5,
           handlelength=1, handleheight=1, alignment="left")
save_png(fig, OUT / "S_domains_all_windows.png", dpi=250)
caps["S_domains_all_windows"] = ("**Supplementary Figure | Spatial domains against ground truth in every multi-region window.** Rows: "
                                 "two tonsil windows (reference: regions from same-section immunofluorescence) and four CRC P2 windows (reference: "
                                 "pathologist annotation). Columns: reference; Leiden (smoothed PCA) domains for the 8 µm grid, ENACT +4 µm cells and SuperSpot "
                                 "γ = 5 metaspots, each run with as many domains as reference regions (≥ 2% of bins) and coloured by its best-matching "
                                 "region (Hungarian assignment); NMI against the reference under each map. In these 1.2 mm windows the 8 µm grid often matches "
                                 "coarse regions as well as or better than cells, while SuperSpot γ = 5 gives the smoothest and, in 3 of 6 windows, the most accurate maps.")
print("saved domains")
(OUT / "captions.md").write_text("# Supplementary spatial figures\n\n" + "\n\n".join(f"`{k}.png` — {v}" for k, v in caps.items()) + "\n")
