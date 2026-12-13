"""Figure 3: pooling recovers tissue structure and protein signals (tonsil IF, SPATCH CODEX, all slides)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from style import C_SLIDE, MM, ROOT, RUNS, SLIDES, W2, bin_rc, clean_map, grid_img, letter, save

fig = plt.figure(figsize=(W2, 150 * MM))
gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.25], hspace=0.38, wspace=0.08, left=0.06, right=0.98, top=0.95, bottom=0.07)


def window(r, c, score, size):
    """size x size bin window whose high-score fraction is closest to 0.4 (neutral, data-driven); integral images."""
    r = np.asarray(r) - np.min(r); c = np.asarray(c) - np.min(c)
    hi = (score > np.nanquantile(score, 0.7)).astype(float)
    O = np.zeros((r.max() + 2, c.max() + 2)); Hh = np.zeros_like(O)
    np.add.at(O, (r + 1, c + 1), 1); np.add.at(Hh, (r + 1, c + 1), hi)
    IO, IH = O.cumsum(0).cumsum(1), Hh.cumsum(0).cumsum(1)
    def box(I, a, b):
        return I[a + size, b + size] - I[a, b + size] - I[a + size, b] + I[a, b]
    best, arg = 9, None
    for a in range(0, O.shape[0] - size - 1, 10):
        for b in range(0, O.shape[1] - size - 1, 10):
            n = box(IO, a, b)
            if n < 0.85 * size * size:
                continue
            d = abs(box(IH, a, b) / n - 0.4)
            if d < best:
                best, arg = d, (a, b)
    a, b = arg
    return (r >= a) & (r < a + size) & (c >= b) & (c < b + size)


def maprow(row, r, c, x, y, cols, titles, cmaps, rowlab, L, scale_um=500):
    for j, (v, t, cm) in enumerate(zip(cols, titles, cmaps)):
        ax = fig.add_subplot(gs[row, j]); img = grid_img(r, c, v, x, y)
        lo, hi = np.nanpercentile(v, [2, 98])
        ax.imshow(img, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest"); clean_map(ax); ax.set_title(t, va="bottom" if "\n" in t else "bottom")
        if j == 0:
            ax.text(-0.06, 0.5, rowlab, transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=7.5, fontweight="bold")
            letter(ax, L, -0.3, 1.0)
            n = scale_um / 8; ax.plot([4, 4 + n], [img.shape[0] - 5] * 2, color="white", lw=2)
            ax.text(4 + n / 2, img.shape[0] - 9, f"{scale_um} µm", color="white", ha="center", fontsize=6.5)


# a: tonsil
T = pd.read_parquet(RUNS / "maps/maps_tonsil.parquet")
w = window(T.array_row.to_numpy(), T.array_col.to_numpy(), T.CD20.to_numpy(), 250)
t = T[w]; r, c = t.array_row.to_numpy(), t.array_col.to_numpy()
def rho(a, b):
    d = pd.concat([pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))], axis=1).dropna()
    return d.iloc[:, 0].rank().corr(d.iloc[:, 1].rank())
maprow(0, r, c, t.x.to_numpy(), t.y.to_numpy(),
       [t.CD20.to_numpy(), t["units__PAX5"].to_numpy(), t["superspot_g2__PAX5"].to_numpy(), t["superspot_g5__PAX5"].to_numpy()],
       ["CD20 (IF)", f"PAX5, cells\nρ = {rho(T.units__PAX5, T.CD20):.2f}",
        f"PAX5, γ2\nρ = {rho(T.superspot_g2__PAX5, T.CD20):.2f}", f"PAX5, γ5\nρ = {rho(T.superspot_g5__PAX5, T.CD20):.2f}"],
       ["magma", "viridis", "viridis", "viridis"], "Tonsil", "a")
# b: SPATCH
S = pd.read_parquet(ROOT / "hd_spatch_coad/runs/slide_eval/maps.parquet"); sr, sc_ = bin_rc(S.index)
w = window(sr, sc_, S["codex_Pan-Cytokeratin"].to_numpy(), 250)
s = S[w]; r, c = sr[w], sc_[w]; A = "enact_area_exp4um"
maprow(1, r, c, s.x.to_numpy(), s.y.to_numpy(),
       [s["codex_Pan-Cytokeratin"].to_numpy(), s[f"{A}__units__CDX2"].to_numpy(), s[f"{A}__superspot_g2__CDX2"].to_numpy(), s[f"{A}__superspot_g5__CDX2"].to_numpy()],
       ["PanCK (CODEX)", f"CDX2, cells\nρ = {rho(S[f'{A}__units__CDX2'], S['codex_Pan-Cytokeratin']):.2f}",
        f"CDX2, γ2\nρ = {rho(S[f'{A}__superspot_g2__CDX2'], S['codex_Pan-Cytokeratin']):.2f}",
        f"CDX2, γ5\nρ = {rho(S[f'{A}__superspot_g5__CDX2'], S['codex_Pan-Cytokeratin']):.2f}"],
       ["magma", "viridis", "viridis", "viridis"], "SPATCH", "b")

# c: region gains, all slides (95% CI)
gb = gs[2, :].subgridspec(1, 5, width_ratios=[0.12, 1, 0.42, 0.85, 0.08], wspace=0)
ax = fig.add_subplot(gb[1]); names = list(SLIDES)
for i, n in enumerate(names):
    b = pd.read_csv(SLIDES[n] / "bootstrap_deltas.csv")
    for j, (g, mk) in enumerate(((2, "o"), (5, "s"))):
        q = b[(b.arm == "enact_area_exp4um") & (b.comparison == f"SuperSpot g{g} vs cells") & (b.metric == "TF_region_bal_acc")].iloc[0]
        ax.errorbar(i + (j - 0.5) * 0.25, q.delta, yerr=[[q.delta - q.lo], [q.hi - q.delta]], fmt=mk, ms=3.5, color=C_SLIDE[n],
                    mfc="white" if g == 2 else C_SLIDE[n], capsize=1.2, elinewidth=0.7)
ax.set_xticks(range(len(names)), [n.replace(" colon", "") for n in names]); ax.set_xlim(-0.5, len(names) - 0.5)
ax.set_ylabel("Δ balanced accuracy\n(SuperSpot − cells)")
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], ls="", marker="o", mfc="white", mec="grey", ms=4, label="SuperSpot γ2"), Line2D([], [], ls="", marker="s", color="grey", ms=4, label="SuperSpot γ5")], loc="upper left", ncol=1, frameon=False, handletextpad=0.2, borderaxespad=0.2); ax.set_ylim(0, 0.15)
letter(ax, "c", -0.2)
# d: protein agreement vs pooling
ax = fig.add_subplot(gb[3])
sets = [("units", "cells"), ("superspot_g2", "γ2"), ("superspot_g5", "γ5")]
lines = [("PAX5–CD20 (tonsil)", T, "{s}__PAX5", "CD20", C_SLIDE["Tonsil"]),
         ("CDX2–PanCK (SPATCH)", S, f"{A}__" + "{s}__CDX2", "codex_Pan-Cytokeratin", C_SLIDE["SPATCH colon"]),
         ("TWIST1–SMA (SPATCH)", S, f"{A}__" + "{s}__TWIST1", "codex_SMA", "#7DCEA0")]
for lab, df, colt, prot, col in lines:
    v = [rho(df[colt.format(s=s)], df[prot]) for s, _ in sets]
    ax.plot(range(3), v, "-o", color=col, ms=3.5, label=lab)
ax.set_xticks(range(3), [l for _, l in sets]); ax.set_xlim(-0.3, 2.3); ax.set_ylabel("Spearman ρ (TF vs protein)")
ax.set_ylim(0.24, 0.58); ax.legend(fontsize=6.5, loc="lower right", frameon=False); letter(ax, "d", -0.26)
save(fig, "Fig3_pooling")
print("saved")
