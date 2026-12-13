import os
"""One visual style for every manuscript figure (fonts, sizes, colours, helpers)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HDBENCH_DATA_ROOT", Path(__file__).resolve().parents[4]))
HB = ROOT / "Metaspot_visium_HD/hdbench"
RUNS = HB / "runs"
OUT = HB / "paper/figures"; OUT.mkdir(parents=True, exist_ok=True)
SLIDES = {  # label: slide_eval dir (natural order: CRC P1, P2, P5, then non-CRC)
    "CRC P1": RUNS / "crc_p1_wholeslide/slide_eval", "CRC P2": RUNS / "crc_wholeslide/slide_eval",
    "CRC P5": RUNS / "crc_p5_wholeslide/slide_eval", "Tonsil": ROOT / "hd_tonsil_if/runs/wholeslide/slide_eval",
    "SPATCH colon": ROOT / "hd_spatch_coad/runs/slide_eval"}
C_SLIDE = {"CRC P1": "#E67E22", "CRC P2": "#C0392B", "CRC P5": "#8E44AD", "Normal P5": "#27AE60",
           "Tonsil": "#2E86C1", "SPATCH colon": "#16A085"}
ARMS = [("grid8um", "8 µm grid"), ("bin2cell", "Bin2cell"), ("enact_area", "ENACT"), ("enact_area_exp4um", "ENACT +4 µm")]
C_ARM = {"grid8um": "#B0B7BD", "bin2cell": "#7F8C8D", "enact_area": "#5D6D7E", "enact_area_exp4um": "#1F3A5F"}
C_LEVEL = {"cells": "#D5D8DC", "γ2": "#85C1E9", "γ5": "#1F618D"}   # unit level: single cells / SuperSpot γ2 / γ5
MK_LEVEL = {"γ2": dict(marker="o", mfc="white"), "γ5": dict(marker="s")}   # open circle = γ2, filled square = γ5
C_POOL = {"units": "#BDC3C7", "spatial": "#E59866", "superspot": "#2471A3"}
C_POS, C_NEG, C_GREY = "#2471A3", "#C0392B", "#95A5A6"
MM = 1 / 25.4
W2, W1 = 180 * MM, 88 * MM          # double / single column (Elsevier)

plt.rcParams.update({
    "font.family": "Arial", "mathtext.default": "regular", "font.size": 7, "axes.titlesize": 7.5, "axes.titleweight": "bold", "axes.titlepad": 4,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 6.5, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.2,
    "savefig.dpi": 400, "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 150})


def letter(ax, L, x=-0.16, y=1.06):
    ax.text(x, y, L, transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left")


def audit_text(fig, name):
    """If HDB_AUDIT is set, append every visible text element's font, size, weight and colour to that file (TSV)."""
    import os
    from matplotlib.colors import to_hex
    from matplotlib.text import Text
    out = os.environ.get("HDB_AUDIT")
    if not out:
        return
    with open(out, "a") as fh:
        for t in fig.findobj(Text):
            s = t.get_text().strip()
            if not s or not t.get_visible():
                continue
            fh.write("\t".join([str(name), s.replace("\n", " / ")[:60], ",".join(t.get_fontfamily()), t.get_fontname(),
                                 f"{t.get_fontsize():.2f}", str(t.get_fontweight()), to_hex(t.get_color())]) + "\n")


def save(fig, name):
    audit_text(fig, name)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def clean_map(ax):
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def grid_img(rows, cols, values, x=None, y=None):
    """values on the 8 um bin grid -> 2-D image (orientation follows full-res x right, y down when x/y given)."""
    rows = np.asarray(rows, np.int64); cols = np.asarray(cols, np.int64)
    if x is not None:
        if np.corrcoef(rows, y)[0, 1] < 0: rows = -rows
        if np.corrcoef(cols, x)[0, 1] < 0: cols = -cols
    r = rows - rows.min(); c = cols - cols.min()
    v = np.asarray(values)
    img = np.full((r.max() + 1, c.max() + 1) + ((v.shape[1],) if v.ndim == 2 else ()), np.nan if v.ndim == 1 else 0.0)
    img[r, c] = v
    return img


def bin_rc(index):
    rc = pd.Index(index).str.extract(r"s_008um_(\d+)_(\d+)").astype(int)
    return rc[0].to_numpy(), rc[1].to_numpy()


GAP = "  "   # placeholder in labels where a drawn arrow goes (Arial has no heavy arrow glyph)


# shared zero-reference line: mid-grey dashed, thin, behind the data
ZERO = dict(color="#808080", lw=0.7, ls="--", zorder=0.5)


def draw_gap_arrows(fig, gap=GAP):
    """Replace the GAP placeholder in any visible text (titles, axis labels, tick labels) with a drawn solid black arrow."""
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.text import Text
    fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    for t in fig.findobj(Text):
        s = t.get_text()
        if gap not in s or not t.get_visible():
            continue
        fp = t.get_fontproperties(); pre, post = s.split(gap, 1)
        W = lambda q: r.get_text_width_height_descent(q, fp, ismath=False)[0] if q else 0.0
        d = r.get_text_width_height_descent("lp", fp, ismath=False)[2]   # matplotlib places the baseline d("lp") above the box edge
        bb = t.get_window_extent(r); rot = t.get_rotation() % 360
        L = bb.height if abs(rot - 90) < 1 else bb.width
        g0, g1 = W(pre), L - W(post)                    # free span between the two words, measured from both ends
        pad = 0.2 * (g1 - g0)                           # same clearance on both sides
        mid = 0.36 * fp.get_size_in_points() * fig.dpi / 72     # half the cap height of Arial above the baseline
        # anchor the arrow to the text itself (fractions of its box), so it follows the text if it moves at save time
        if abs(rot - 90) < 1:      # reads bottom-to-top: baseline on the right, glyphs grow leftwards
            fx = 1 - (d + mid) / bb.width; A, B = (fx, (g0 + pad) / L), (fx, (g1 - pad) / L)
        else:
            fy = (d + mid) / bb.height; A, B = ((g0 + pad) / L, fy), ((g1 - pad) / L, fy)
        bold = fp.get_weight() in ("bold", 700)
        from matplotlib.text import Annotation
        fig.add_artist(Annotation("", xy=B, xycoords=t, xytext=A, textcoords=t,
                                  arrowprops=dict(arrowstyle=f"simple, head_width={0.85 if bold else 0.75}, head_length=0.7, tail_width={0.32 if bold else 0.26}",
                                                  mutation_scale=fp.get_size_in_points() * 0.8, fc="k", ec="none", shrinkA=0, shrinkB=0)))
