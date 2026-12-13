"""Figure 6: biological application - tumour vs matched normal colon, and a tumour-specific SPP1->CD44 / macrophage rim."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from style import ZERO, GAP, C_SLIDE, MM, ROOT, RUNS, W2, bin_rc, clean_map, draw_gap_arrows, grid_img, letter, save

LAB = {"tumour_P1": "CRC P1", "tumour_P2": "CRC P2", "tumour_P5": "CRC P5", "normal_P5": "Normal P5"}
COL = {k: C_SLIDE[v] for k, v in LAB.items()}
M = {k: pd.read_parquet(RUNS / f"maps/maps_{k}.parquet") for k in LAB}
for m in M.values():
    m["r"], m["c"] = bin_rc(m.index)
fig = plt.figure(figsize=(W2, 150 * MM))
gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1], hspace=0.36, left=0.05, right=0.99, top=0.95, bottom=0.06)
top = gs[0].subgridspec(1, 2, width_ratios=[1, 1.6], wspace=0.17)
ta = top[0].subgridspec(2, 2, wspace=0.03, hspace=0.12)
tb = top[1].subgridspec(1, 2, wspace=0.32)
bot = gs[1].subgridspec(1, 4, width_ratios=[1, 1, 1, 1.6], wspace=0.08)


def show(ax, m, col, cmap, lo, hi, mask=None):
    q = m if mask is None else m[mask]
    im = ax.imshow(grid_img(q.r, q.c, q[col].to_numpy(float), q.x.to_numpy(), q.y.to_numpy()), cmap=cmap, vmin=lo, vmax=hi,
                   interpolation="nearest")
    clean_map(ax); return im


# a: P5 tumour vs matched normal, MYC and E2F1, shared scales. One grid: every map sits top-left in an identical cell,
# the colour bars are insets (they no longer shrink the bottom row), and both row labels share one x.
AXA = {}
for j, tf in enumerate(("MYC", "E2F1")):
    col = f"superspot_g2__{tf}"
    v = np.concatenate([M[k][col].dropna().to_numpy() for k in ("tumour_P5", "normal_P5")]); lo, hi = np.percentile(v, [2, 99])
    for i, k in enumerate(("tumour_P5", "normal_P5")):
        ax = fig.add_subplot(ta[i, j]); im = show(ax, M[k], col, "magma", lo, hi); ax.set_anchor("N"); AXA[i, j] = ax
        if i == 0:
            ax.set_title(f"{tf} activity")
        if i == 1:
            cax = ax.inset_axes([0.05, -0.16, 0.9, 0.07])
            cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.ax.tick_params(labelsize=6.5)


# b: edge profiles for all four slides (single cells), SPI1 and SPP1->CD44
P = pd.concat([pd.read_parquet(f) for f in sorted((RUNS / "edge").glob("edge_*.parquet"))])
for j, (f, t, yl) in enumerate((("SPI1", "", "SPI1 activity"), ("SPP1^CD44", "", "SPP1" + GAP + "CD44 (LR score)"))):
    ax = fig.add_subplot(tb[j])
    for k in LAB:
        q = P[(P["sample"] == k) & (P["set"] == "units")].set_index("dist_um")
        if f in q and q[f].notna().any():
            ax.plot(q.index, q[f], color=COL[k], lw=1.3, label=LAB[k])
    ax.axvline(0, color="k", lw=0.5); ax.axvspan(0, 40, color="#FCF3CF", lw=0)
    ax.set_xlabel("Distance to epithelial edge (µm)"); ax.set_ylabel(yl)
    for x0, x1, lab_, ha in ((-6, -95, "epithelium", "right"), (6, 200, "stroma", "left")):
        ax.annotate("", xy=(x1, 1.03), xytext=(x0, 1.03), xycoords=("data", "axes fraction"), annotation_clip=False,
                    arrowprops=dict(arrowstyle="simple, head_width=1.0, head_length=0.8, tail_width=0.3", fc="k", ec="none", mutation_scale=6, shrinkA=0, shrinkB=0))
        ax.text((x0 + x1) / 2, 1.055, lab_, transform=ax.get_xaxis_transform(), ha="center", va="bottom", color="k")
    if j == 0:
        ax.legend(fontsize=6.5, loc="lower right"); letter(ax, "b", -0.28)

# c: CRC P2 edge field, epithelium / SPI1 / SPP1->CD44 (SuperSpot g2), same neutral field rule as SI
m = M["tumour_P2"]; px = 8 / m.um_per_px.iloc[0]
w = 800 / m.um_per_px.iloc[0]
gx = ((m.x - m.x.min()) // (w / 2)).astype(int); gy = ((m.y - m.y.min()) // (w / 2)).astype(int); edge = m.dist_um.abs() < 12
best, sel = None, None
for (i, j), _ in m.groupby([gx, gy]).size().items():
    s = gx.between(i, i + 1) & gy.between(j, j + 1); fe = m.epi[s].mean()
    if s.sum() > 0.8 * (w / px) ** 2 and 0.35 < fe < 0.65:
        n = int((edge & s).sum())
        if best is None or n < best:
            best, sel = n, s
EPI = ListedColormap(["#E8DCC4", "#3B6FB6"])
q = m[sel]; ed = q[(q.dist_um > -1) & (q.dist_um < 9)]
r0, c0 = q.r.min(), q.c.min()
# cell types of the same bins (10x RCTD first label, grouped; colours as in the SI cell-type maps)
CT = [("Tumour", "#ef8a62"), ("Epithelium", "#67a9cf"), ("Fibroblast", "#a6761d"), ("Vascular", "#66c2a5"),
      ("Myeloid", "#ffd92f"), ("Lymphoid", "#e7298a")]
GRP = {"Tumor": 0, "Goblet": 1, "Enterocyte": 1, "Epithelial": 1, "Tuft": 1, "Neuroendocrine": 1, "CAF": 2, "Fibroblast": 2,
       "Myofibroblast": 2, "Proliferating Fibroblast": 2, "Vascular Fibroblast": 2, "Endothelial": 3, "Lymphatic Endothelial": 3,
       "vSM": 3, "Pericytes": 3, "Smooth Muscle": 3, "Macrophage": 4, "Proliferating Macrophages": 4, "Neutrophil": 4, "cDC I": 4,
       "mRegDC": 4, "Mast": 4, "pDC": 4, "CD4 T cell": 5, "CD8 T cell": 5, "Plasma": 5, "Mature B": 5, "Memory B": 5, "NK": 5,
       "Proliferating Immune II": 5}
R10 = pd.read_parquet(ROOT / "Metaspot_visium_HD/crc_data/reference_10x/P2CRC_ref_8um_intissue.parquet",
                      columns=["barcode", "DeconvolutionClass", "DeconvolutionLabel1"]).set_index("barcode")
R10 = R10[R10.DeconvolutionClass != "reject"].DeconvolutionLabel1.astype(str)
ctv = R10.map(lambda v: 0 if v.startswith("Tumor") else GRP.get(v, np.nan))
q = q.assign(ct=ctv.reindex(q.index).to_numpy(float))
CAXS = []
CTM = ListedColormap([c for _, c in CT]); CTM.set_bad("white")
for j, (col, t, cm) in enumerate((("ct", "Cell types (CRC P2)", CTM), ("superspot_g2__SPI1", "SPI1 activity", "magma"),
                                  ("superspot_g2__SPP1^CD44", "SPP1" + GAP + "CD44", "viridis"))):
    ax = fig.add_subplot(bot[j]); CAXS.append(ax)
    if col == "ct":
        show(ax, q, "ct", cm, -0.5, len(CT) - 0.5)
        from matplotlib.patches import Patch
        fr_ = q.ct.value_counts(normalize=True)
        ax.legend(handles=[Patch(color=c, label=n) for k_, (n, c) in enumerate(CT) if fr_.get(k_, 0) > 0.005], loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3,
                  handlelength=0.9, handletextpad=0.3, columnspacing=0.7, borderaxespad=0, frameon=False)
    else:
        lo, hi = np.nanpercentile(q[col], [2, 99]); show(ax, q, col, cm, lo, hi)
    img = grid_img(q.r, q.c, np.ones(len(q)), q.x.to_numpy(), q.y.to_numpy())
    rr = q.r.to_numpy(); cc = q.c.to_numpy()
    flip_r = np.corrcoef(rr, q.y)[0, 1] < 0; flip_c = np.corrcoef(cc, q.x)[0, 1] < 0
    er = (-ed.r if flip_r else ed.r); ec = (-ed.c if flip_c else ed.c)
    er = er - (-rr if flip_r else rr).min(); ec = ec - (-cc if flip_c else cc).min()
    ax.scatter(ec, er, s=0.4, c="#00E5FF", marker="s", lw=0)
    ax.set_title(t)
    if j == 0:
        AXC = ax; n_ = 200 / 8
        yb = img.shape[0] + 4      # scale bar under the panel, right-aligned, clear of tissue and of the cell-type key
        ax.plot([img.shape[1] - n_, img.shape[1]], [yb] * 2, color="k", lw=2, clip_on=False, solid_capstyle="butt")
        ax.text(img.shape[1] - n_ - 3, yb, "200 µm", ha="right", va="center", fontsize=6.5, clip_on=False)
        ax.set_xlim(-0.5, img.shape[1] - 0.5); ax.set_ylim(img.shape[0] - 0.5, -0.5)   # keep the bar from widening the panel

# d: permutation test (toroidal shifts) of the rim contrast
R = pd.read_csv(RUNS / "additions/perm_rim.csv"); R = R[R.set == "units"]
ax = fig.add_subplot(bot[3]); feats = [("IRF1", "IRF1"), ("NFKB1", "NF-κB1"), ("SPI1", "SPI1"), ("SPP1^CD44", "SPP1" + GAP + "CD44")]
order = ["tumour_P1", "tumour_P2", "tumour_P5", "normal_P5"]; wd = 0.2
for i, (f, fl) in enumerate(feats):
    for j, k in enumerate(order):
        r = R[(R["sample"] == k) & (R.feature == f)]
        x = i + (j - 1.5) * wd
        if r.empty or not np.isfinite(r.rim_contrast.iloc[0]):
            ax.plot(x, 0, "x", color="k", ms=4, mew=0.8, zorder=5, clip_on=False); continue
        r = r.iloc[0]
        ax.bar(x, r.rim_contrast, wd * 0.9, color=COL[k], label=LAB[k] if i == 0 else None)
        ax.plot([x - wd * 0.45, x + wd * 0.45], [r.null_q95] * 2, color="k", lw=0.7)
        if r.p_perm < 0.05:
            ax.text(x, max(r.rim_contrast, r.null_q95) + 0.03, "*" if r.p_perm >= 0.01 else "**", ha="center", fontsize=7)
ax.axhline(0, **ZERO); ax.set_xticks(range(len(feats)), [l for _, l in feats]); ax.yaxis.tick_right(); ax.yaxis.set_label_position("right")
ax.spines["right"].set_visible(True); ax.spines["left"].set_visible(False)
ax.set_ylabel("Rim contrast (SD), 0–40 µm vs far stroma")
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=COL[k], label=LAB[k]) for k in order] +
          [Line2D([], [], color="k", lw=1, label="Null 95th pct"), Line2D([], [], ls="", marker="x", color="k", ms=4, mew=0.8, label="Not testable")],
          loc="lower left", ncol=3, frameon=False, handlelength=1.2, columnspacing=0.8)
ax.set_ylim(-0.72, ax.get_ylim()[1])
AXD = ax; ax.tick_params(axis="x", labelsize=7)   # 7 pt: SPI1 / SPP1-CD44 would touch
fig.text(0.01, 0.965, "a", fontsize=14, fontweight="bold")
fig.canvas.draw()                                            # c and d letters on one shared baseline (midway between their old heights)
pc, pd_ = AXC.get_position(), AXD.get_position()
yl = ((pc.y0 + 1.04 * pc.height) + (pd_.y0 + 1.0 * pd_.height)) / 2
fig.text(pc.x0 - 0.08 * pc.width, yl, "c", fontsize=14, fontweight="bold", va="bottom", ha="left")
fig.text(pd_.x0 - 0.05 * pd_.width, yl, "d", fontsize=14, fontweight="bold", va="bottom", ha="left")
draw_gap_arrows(fig)
fig.canvas.draw()
XL = min(AXA[i, 0].get_position().x0 for i in (0, 1)) - 0.008
for i, k in enumerate(("tumour_P5", "normal_P5")):
    b = AXA[i, 0].get_position()
    fig.text(XL, (b.y0 + b.y1) / 2, LAB[k], rotation=90, ha="right", va="center", fontsize=7.5, fontweight="bold", color=COL[k])
save(fig, "Fig6_biology")
print("saved")
