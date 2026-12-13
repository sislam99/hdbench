"""Figure 2: cell reconstruction - StarDist threshold against hand-drawn nuclei; nuclear expansion gives the best cells."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
EBAR = "#800000"   # error bars on bar charts
from scipy.stats import rankdata
from scipy.stats import spearmanr
from skimage.draw import polygon as draw_polygon
from skimage.segmentation import find_boundaries

from style import ARMS, C_ARM, C_SLIDE, MM, ROOT, SLIDES, W2, bin_rc, letter, save

SP = ROOT / "hd_spatch_coad"
fig = plt.figure(figsize=(W2, 128 * MM))
gs = fig.add_gridspec(2, 6, height_ratios=[1, 1], hspace=0.45, wspace=1.2, left=0.06, right=0.99, top=0.95, bottom=0.08)
gs2 = fig.add_gridspec(2, 6, height_ratios=[1, 1], hspace=0.45, wspace=1.2, left=0.085, right=1.035, top=0.95, bottom=0.08)   # bottom row shifted right into the free margin

# ---------------------------------------------------------------- a: H&E field with outlines (real StarDist run)
cache = SP / "runs/fig2_field1_labels.npz"
t = json.loads((SP / "manual_tiles_in_HE.json").read_text())["tile1"]
MPP_FULL, MPP = 0.26194, 0.5; SC = MPP_FULL / MPP
sys.path.insert(0, str(ROOT / "Metaspot_visium_HD/hdbench"))
from hdbench.io import read_image_region
img, _ = read_image_region(str(SP / "HE.tif"), t["y0"], t["y0"] + t["size"], t["x0"], t["x0"] + t["size"])
img = cv2.resize(img, (int(img.shape[1] * SC), int(img.shape[0] * SC)), interpolation=cv2.INTER_AREA)
gt = np.zeros(img.shape[:2], np.int32)
for i, shp in enumerate(json.loads((SP / "manual_segmentation" / t["json"]).read_text())["shapes"], 1):
    pts = np.asarray(shp["points"], float) * SC
    rr, cc = draw_polygon(pts[:, 1], pts[:, 0], shape=gt.shape); gt[rr, cc] = i
if cache.exists():
    z = np.load(cache); L = {0.01: z["t001"], 0.3: z["t03"]}
else:
    from csbdeep.utils import normalize
    from stardist.models import StarDist2D
    model = StarDist2D.from_pretrained("2D_versatile_he")
    x = normalize(img.astype(np.float32), 3, 99.8, axis=(0, 1, 2))
    L = {th: model.predict_instances(x, prob_thresh=th)[0] for th in (0.01, 0.3)}
    np.savez_compressed(cache, t001=L[0.01], t03=L[0.3])
c0, n = 300, 300                                          # 150 um crop (0.5 um/px)
sl = (slice(c0, c0 + n), slice(c0, c0 + n))
for k, (th, col, title) in enumerate(((0.01, "#FF3B30", "0.01"), (0.3, "#FFD60A", "0.3"))):
    ax = fig.add_subplot(gs[0, 2 * k:2 * k + 2]); rgb = img[sl].copy()
    rgb[find_boundaries(gt[sl], mode="outer")] = (255, 255, 255)
    rgb[find_boundaries(L[th][sl], mode="inner")] = tuple(int(col[i:i + 2], 16) for i in (1, 3, 5))
    ax.imshow(rgb); ax.set_xticks([]); ax.set_yticks([])
    npred = len(np.unique(L[th][sl])) - 1; nman = len(np.unique(gt[sl])) - 1
    ax.set_title(f"Threshold {title}: {npred} vs {nman}")
    ax.plot([10, 10 + 100], [n - 14, n - 14], color="white", lw=2); ax.text(60, n - 20, "50 µm", color="white", ha="center", fontsize=6.5)
    if k == 0:
        AXA = ax
# ---------------------------------------------------------------- b: F1 and count ratio vs threshold
st = pd.read_csv(SP / "stardist_threshold_vs_manual.csv"); st = st[st.expand_um == 0]
st["ratio"] = st.n_pred / st.n_manual
ax = fig.add_subplot(gs[0, 4:6])
for f_, g in st.groupby("field"):
    ax.plot(g.prob_thresh, g["F1@0.5"], color="#AAB7B8", lw=0.6, label="F1, each field" if f_ == st.field.iloc[0] else None)
m = st.groupby("prob_thresh")[["F1@0.5", "ratio"]].mean().reset_index()
ax.plot(m.prob_thresh, m["F1@0.5"], "-o", color="#1F3A5F", ms=3, lw=1.4, label="F1, mean")
ax.set_xscale("log"); ax.set_xlabel("StarDist probability threshold"); ax.set_ylabel("Nucleus F1", color="#1F3A5F")
ax2 = ax.twinx(); ax2.plot(m.prob_thresh, m.ratio, "--s", color="#800000", ms=2.5, lw=1, label="Object ratio"); ax2.axhline(1, color="#800000", lw=0.4, ls=":")
ax2.set_ylabel("Objects found / hand-drawn", color="#800000"); ax2.spines["right"].set_visible(True); ax2.spines["top"].set_visible(False)
letter(ax, "b", -0.3)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="lower left", handlelength=1.6, frameon=False)

# ---------------------------------------------------------------- c-e: arms across slides
BM = {n: pd.read_csv(p / "bootstrap_metrics.csv") for n, p in SLIDES.items()}
MT = {n: pd.read_csv(p / "metrics.csv").set_index(["arm", "set"]) for n, p in SLIDES.items()}
names = list(SLIDES)
w = 0.19


def armbars(ax, getter, ylabel, title, ylim=None):
    for i, n in enumerate(names):
        for j, (a, al) in enumerate(ARMS):
            v = getter(n, a)
            if v is None:
                continue
            val, lo, hi = v
            x = i + (j - 1.5) * w
            ax.bar(x, val, w * 0.92, color=C_ARM[a], label=al if i == 0 else None)
            if lo is not None:
                ax.errorbar(x, val, yerr=[[val - lo], [hi - val]], color=EBAR, lw=0.7, capsize=0)
    ax.set_xticks(range(len(names)), [n.replace(" colon", "").replace("CRC ", "") for n in names], rotation=0)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)


ax = fig.add_subplot(gs2[1, 0:2])
armbars(ax, lambda n, a: (MT[n].loc[(a, "units"), "median_genes"], None, None), "Median genes per cell", "Transcript capture")
ax.set_ylim(0, 760); ax.legend(ncol=2, loc="upper center", handlelength=1, columnspacing=0.8); AXC = ax; letter(ax, "c", -0.3); ax.tick_params(axis="x", labelsize=7)   # 7 pt: Tonsil/SPATCH would touch


def bm(n, a, metric):
    q = BM[n]; q = q[(q.arm == a) & (q.set == "units") & (q.metric == metric)]
    return (q.value.iloc[0], q.lo.iloc[0], q.hi.iloc[0]) if len(q) else None


ax = fig.add_subplot(gs2[1, 2:4])
armbars(ax, lambda n, a: bm(n, a, "TF_class_bal_acc"), "Balanced accuracy", "Cell type from TF activity", (0.25, 0.8))
letter(ax, "d", -0.3); ax.tick_params(axis="x", labelsize=7)

def block_rho(df, ca, cb, block_um=500.0, nboot=1000, seed=0):
    """Spearman rho with a 500 um spatial-block bootstrap (same scheme as bootstrap_slide.py)."""
    q = df[[ca, cb]].dropna(); r, c = bin_rc(q.index)
    blk = pd.factorize(list(zip((r * 8 // block_um).astype(int), (c * 8 // block_um).astype(int))))[0]; nb = blk.max() + 1
    a = rankdata(q[ca].to_numpy()); b = rankdata(q[cb].to_numpy())
    st = np.stack([np.bincount(blk, w, nb) for w in (np.ones_like(a), a, b, a * a, b * b, a * b)], 1)
    def rho(t):
        n, sa, sb, saa, sbb, sab = t
        return (sab / n - sa * sb / n ** 2) / np.sqrt((saa / n - (sa / n) ** 2) * (sbb / n - (sb / n) ** 2))
    W = np.random.default_rng(seed).multinomial(nb, np.full(nb, 1 / nb), size=nboot)
    bs = np.array([rho((st * w[:, None]).sum(0)) for w in W])
    return rho(st.sum(0)), *np.percentile(bs, [2.5, 97.5])


# e: TF-protein agreement (tonsil PAX5-CD20 with CI; SPATCH CDX2-PanCK and TWIST1-SMA)
ax = fig.add_subplot(gs2[1, 4:6])
mp = pd.read_parquet(SP / "runs/slide_eval/maps.parquet")
SPATCH_CI = []
pairs = [("Tonsil", "PAX5–CD20"), ("SPATCH colon", "CDX2–PanCK"), ("SPATCH colon", "TWIST1–SMA")]
for i, (n, lab) in enumerate(pairs):
    for j, (a, al) in enumerate(ARMS):
        if n == "Tonsil":
            v = bm(n, a, "rho_PAX5_CD20"); val, lo, hi = v
        else:
            tf, prot = ("CDX2", "codex_Pan-Cytokeratin") if "CDX2" in lab else ("TWIST1", "codex_SMA")
            val, lo, hi = block_rho(mp, f"{a}__units__{tf}", prot); SPATCH_CI.append((lab, a, round(val, 3), round(lo, 3), round(hi, 3)))
        x = i + (j - 1.5) * w
        ax.bar(x, val, w * 0.92, color=C_ARM[a])
        if lo is not None:
            ax.errorbar(x, val, yerr=[[val - lo], [hi - val]], color=EBAR, lw=0.7)
ax.set_xticks(range(3), [l.replace("–", "–\n") + f"\n({n.replace(' colon', '').replace('SPATCH', 'SPATCH')})" for n, l in pairs]); ax.set_ylabel("Spearman ρ (TF activity vs protein)")
ax.set_ylim(0, 0.55); letter(ax, "e", -0.3)
pa, pc = AXA.get_position(), AXC.get_position()            # "a" directly above "c"
fig.text(pc.x0 - 0.3 * pc.width, pa.y0 + 1.02 * pa.height, "a", fontsize=14, fontweight="bold", va="bottom", ha="left")
save(fig, "Fig2_segmentation")
print(m.round(3).to_string()); print(SPATCH_CI)
