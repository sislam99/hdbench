"""Paired spatial-block bootstrap confidence intervals for whole-slide comparisons.

    python scripts/bootstrap_slide.py <wholeslide config> <crc|tonsil|spatch> [n_boot=1000] [block_um=500]

Needs <workdir>/slide_eval/ref.parquet and dom_*.parquet from evaluate_slide.py.  For every arm x unit set it
records, per reference 8 um bin, the out-of-fold TF -> cell type and TF -> region predictions (same CV as
evaluate_slide: logistic regression, 5-fold GroupKFold over 200 um blocks, same fixed bin sample for every
condition), the metaspot-purity indicator, the domain label and (CRC) TF activity for the scRNA concordance.
These are reduced to sufficient statistics per 500 um block; blocks are then resampled with replacement
(the SAME draw for both members of a comparison), giving a 95 % percentile interval for each metric and for
each paired difference.  Writes <workdir>/slide_eval/bootstrap_metrics.csv and bootstrap_deltas.csv.
"""
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hdbench import evaluate as E

cfg = yaml.safe_load(open(sys.argv[1])); KIND = sys.argv[2]
NB = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
BLOCK_UM = float(sys.argv[4]) if len(sys.argv) > 4 else 500.0
WD = Path(cfg["workdir"]); SL = WD / "slide"; EV = WD / "slide_eval"
D = Path(cfg["data"]["path"]); ROOT = D.parent
import json
PX = 1 / json.loads((D / "binned_outputs/square_002um/spatial/scalefactors_json.json").read_text())["microns_per_pixel"]
ARMS = [a["name"] for a in cfg["segmentation_arms"]]
SETS = ["units"] + [f"{m}_g{g}" for g in cfg["metaspot"]["gammas"] for m in cfg["metaspot"]["methods"]]
t0 = time.time()

ref = pd.read_parquet(EV / "ref.parquet")
rxy = ref[["x", "y"]].to_numpy()
CLS = ref["truth_class"].to_numpy(dtype=object); REG = ref["truth_region"].to_numpy(dtype=object)
cv_block = np.floor(rxy[:, 0] / (200 * PX)).astype(int) * 10000 + np.floor(rxy[:, 1] / (200 * PX)).astype(int)
bb = np.floor(rxy[:, 0] / (BLOCK_UM * PX)).astype(int) * 10000 + np.floor(rxy[:, 1] / (BLOCK_UM * PX)).astype(int)
BIDS, BLK = np.unique(bb, return_inverse=True); NBLK = len(BIDS)
rng = np.random.default_rng(0)


def keep_classes(lab, min_n=30):
    ok = pd.notna(lab); vc = pd.Series(lab[ok]).value_counts()
    return np.array(sorted(vc[vc >= min_n].index))


CL_CATS = keep_classes(CLS); RG_CATS = keep_classes(REG)
sub_c = np.sort(rng.choice(np.where(np.isin(CLS, CL_CATS))[0], min(40000, int(np.isin(CLS, CL_CATS).sum())), replace=False))
sub_r = np.sort(rng.choice(np.where(np.isin(REG, RG_CATS))[0], min(40000, int(np.isin(REG, RG_CATS).sum())), replace=False))
SC = None
if KIND == "crc":
    SC = pd.read_csv(ROOT / "reference_10x/sc_tf_by_type.csv", index_col=0)
    sc_types = [t for t in pd.Series(CLS).value_counts().index if t in SC.columns and (CLS == t).sum() >= 20]
    SC_TFS = list(SC.loc[:, sc_types].var(axis=1).sort_values(ascending=False).index)
print("reference", len(ref), "blocks", NBLK, f"{time.time() - t0:.0f}s", flush=True)


def oof(X, y, groups):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=0.1))
    return cross_val_predict(clf, X, y, cv=GroupKFold(5), groups=groups)


def conf_stats(true, pred, ok, cats, idx):
    """per-block confusion counts [NBLK, k, k] for bins idx (ok: unit near and prediction present)."""
    k = len(cats); ti = np.searchsorted(cats, true.astype(str)); pi = np.searchsorted(cats, pred.astype(str))
    M = np.zeros((NBLK, k, k), np.float32)
    np.add.at(M, (BLK[idx][ok], ti[ok], pi[ok]), 1)
    return M


def bal_acc(M):
    c = M.sum(0); tot = c.sum(1); good = tot > 0
    return float(np.mean(np.diag(c)[good] / tot[good]))


def nmi_from(C):
    n = C.sum()
    if n == 0:
        return np.nan
    p = C / n; pi = p.sum(1); pj = p.sum(0); nz = p > 0
    mi = (p[nz] * np.log(p[nz] / np.outer(pi, pj)[nz])).sum()
    hi = -(pi[pi > 0] * np.log(pi[pi > 0])).sum(); hj = -(pj[pj > 0] * np.log(pj[pj > 0])).sum()
    return float(mi / ((hi + hj) / 2)) if hi + hj > 0 else np.nan


STATS = {}       # (arm, set) -> dict of per-block arrays
for arm in ARMS:
    up = SL / f"{arm}__units.h5ad"
    if not up.exists():
        continue
    units = ad.read_h5ad(up)
    uxy = np.asarray(units.obsm["spatial"])[:, :2]
    uidx, unear = E.nearest_unit(uxy, rxy, 15 * PX)
    bidx, close = E.nearest_unit(rxy, uxy, 6 * PX)
    unit_cls = np.where(close, CLS[bidx], None); unit_blk = BLK[bidx]
    tile = pd.Index(units.obs_names).str.extract(r"^(t\d{3})_")[0].to_numpy()
    for s in SETS:
        p = SL / f"{arm}__{s}.h5ad"
        if not p.exists():
            continue
        u = units if s == "units" else ad.read_h5ad(p)
        if s == "units":
            idx = uidx; memb = None
        else:
            loc = units.obs[f"ms_{s}"].astype(int).to_numpy()
            memb = pd.Index(u.obs_names).get_indexer(pd.Index([f"{t}_MS{i:07d}" for t, i in zip(tile, loc)]))
            idx = memb[uidx]
        tf = pd.DataFrame(np.asarray(u.obsm["tf_ulm"], np.float32), columns=u.uns["tf_ulm_names"])
        top = tf.var().sort_values(ascending=False).index[:200]
        T = tf[top].to_numpy()[idx]
        st = {}
        for key, lab, sub, cats in (("cls", CLS, sub_c, CL_CATS), ("reg", REG, sub_r, RG_CATS)):
            ok = unear[sub]
            pred = np.empty(len(sub), dtype=object)
            pred[ok] = oof(T[sub][ok], lab[sub][ok].astype(str), cv_block[sub][ok])
            st[key] = conf_stats(lab[sub], pred, ok, cats, sub)
        if memb is not None:     # purity: per unit, does its class equal its metaspot's majority class?
            df = pd.DataFrame({"ms": memb, "lab": unit_cls, "blk": unit_blk}).dropna()
            maj = df.groupby("ms")["lab"].agg(lambda x_: x_.value_counts().index[0])
            hit = (df["lab"].to_numpy() == maj.reindex(df["ms"]).to_numpy()).astype(float)
            st["pur"] = np.stack([np.bincount(df["blk"].to_numpy().astype(int), hit, NBLK),
                                  np.bincount(df["blk"].to_numpy().astype(int), None, NBLK)], 1)
        dom = pd.read_parquet(EV / f"dom_{arm}__{s}.parquet")["dom"].astype(str).to_numpy()
        okd = pd.notna(REG) & unear
        dcat, di = np.unique(dom[okd], return_inverse=True); rcat, ri = np.unique(REG[okd].astype(str), return_inverse=True)
        C = np.zeros((NBLK, len(dcat), len(rcat)), np.float32); np.add.at(C, (BLK[okd], di, ri), 1)
        st["dom"] = C
        if SC is not None:
            tfs = [t for t in SC_TFS if t in tf][:100]
            V = tf[tfs].to_numpy()[idx]
            okc = unear & np.isin(CLS, sc_types)
            ci = pd.Index(sc_types).get_indexer(CLS[okc])
            S = np.zeros((NBLK, len(sc_types), len(tfs)), np.float32); N = np.zeros((NBLK, len(sc_types)), np.float32)
            np.add.at(S, (BLK[okc], ci), V[okc]); np.add.at(N, (BLK[okc], ci), 1)
            st["sc"] = (S, N, SC.loc[tfs, sc_types].to_numpy().T)        # ref: [types, tfs]
        if KIND == "tonsil" and "PAX5" in tf:
            ok = unear & np.isfinite(ref["CD20"].to_numpy())
            a = rankdata(tf["PAX5"].to_numpy()[idx][ok]); b = rankdata(ref["CD20"].to_numpy()[ok])
            st["rho"] = np.stack([np.bincount(BLK[ok], w, NBLK) for w in (np.ones_like(a), a, b, a * a, b * b, a * b)], 1)
        STATS[(arm, s)] = st
        print(arm, s, f"{time.time() - t0:.0f}s", flush=True)
        if s != "units":
            del u


def metrics(st, w):
    """metrics from per-block stats with block weights w (bootstrap counts)."""
    out = {"TF_class_bal_acc": bal_acc(st["cls"] * w[:, None, None]), "TF_region_bal_acc": bal_acc(st["reg"] * w[:, None, None]),
           "domain_NMI": nmi_from((st["dom"] * w[:, None, None]).sum(0))}
    if "pur" in st:
        pp = (st["pur"] * w[:, None]).sum(0); out["class_purity"] = pp[0] / pp[1]
    if "sc" in st:
        S, N, R = st["sc"]; m = (S * w[:, None, None]).sum(0) / np.maximum((N * w[:, None]).sum(0), 1)[:, None]
        r = [np.corrcoef(m[:, j], R[:, j])[0, 1] for j in range(R.shape[1])]
        out["TF_scRNA_concordance"] = float(np.nanmedian(r))
    if "rho" in st:
        n, sa, sb, saa, sbb, sab = (st["rho"] * w[:, None]).sum(0)
        out["rho_PAX5_CD20"] = (sab / n - sa * sb / n ** 2) / np.sqrt((saa / n - (sa / n) ** 2) * (sbb / n - (sb / n) ** 2))
    return out


W = rng.multinomial(NBLK, np.full(NBLK, 1 / NBLK), size=NB).astype(np.float32)     # same draws for every condition
one = np.ones(NBLK, np.float32)
point = {k: metrics(v, one) for k, v in STATS.items()}
boot = {k: [metrics(v, W[b]) for b in range(NB)] for k, v in STATS.items()}
print("bootstrap done", f"{time.time() - t0:.0f}s", flush=True)
rows = []
for (arm, s), pt in point.items():
    for m, v in pt.items():
        bs = np.array([b[m] for b in boot[(arm, s)]])
        rows.append(dict(arm=arm, set=s, metric=m, value=v, lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5)))
pd.DataFrame(rows).to_csv(EV / "bootstrap_metrics.csv", index=False)
COMP = []
for arm in ARMS:
    for g in cfg["metaspot"]["gammas"]:
        COMP.append((f"SuperSpot vs spatial g{g}", (arm, f"superspot_g{g}"), (arm, f"spatial_g{g}")))
        COMP.append((f"SuperSpot g{g} vs cells", (arm, f"superspot_g{g}"), (arm, "units")))
for arm in ARMS[1:]:
    for s in SETS:
        COMP.append((f"{ARMS[0]} vs {arm}", (ARMS[0], s), (arm, s)))
rows = []
for name, a, b in COMP:
    if a not in point or b not in point:
        continue
    for m in point[a]:
        if m not in point[b]:
            continue
        d = np.array([x[m] - y[m] for x, y in zip(boot[a], boot[b])])
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        rows.append(dict(comparison=name, arm=a[0], set=a[1], vs_arm=b[0], vs_set=b[1], metric=m, delta=point[a][m] - point[b][m],
                         lo=lo, hi=hi, excludes_zero=bool(lo > 0 or hi < 0), p_boot=float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())))))
pd.DataFrame(rows).to_csv(EV / "bootstrap_deltas.csv", index=False)
print("done", f"{time.time() - t0:.0f}s")
