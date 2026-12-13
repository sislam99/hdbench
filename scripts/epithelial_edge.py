"""Epithelium-stroma edge profiles with ONE definition for tumour and normal slides (fair comparison).

python scripts/epithelial_edge.py <wholeslide config> <label> <out parquet>

Epithelium = 8 um bins whose epithelial marker score (EPCAM, KRT8, KRT20, CDH17; log-CP10k, mean, smoothed over
~16 um) exceeds an Otsu threshold.  Signed distance of every 8 um bin to the epithelial boundary (< 0 inside
epithelium).  TF activity (ENACT +4 um cells, SuperSpot g2 / g5) and local LR scores are averaged in 20 um
distance bins; also epithelial means of tumour programs (MYC, E2F1, ASCL2) and rim contrasts.
"""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import yaml
from skimage.filters import threshold_otsu
from sklearn.neighbors import NearestNeighbors

from hdbench import evaluate as E
from hdbench.lr import local_lr

cfg = yaml.safe_load(open(sys.argv[1])); LABEL = sys.argv[2]; OUT = Path(sys.argv[3])
D = Path(cfg["data"]["path"]); SL = Path(cfg["workdir"]) / "slide"
import json
PX = 1 / json.loads((D / "binned_outputs/square_002um/spatial/scalefactors_json.json").read_text())["microns_per_pixel"]
b = sc.read_10x_h5(D / "binned_outputs/square_008um/filtered_feature_bc_matrix.h5"); b.var_names_make_unique()
pos = pd.read_parquet(D / "binned_outputs/square_008um/spatial/tissue_positions.parquet").set_index("barcode").loc[b.obs_names]
b = b[pos.in_tissue.to_numpy() == 1]; pos = pos.loc[b.obs_names]
sc.pp.normalize_total(b, 1e4); sc.pp.log1p(b)
genes = [g for g in ["EPCAM", "KRT8", "KRT20", "CDH17"] if g in b.var_names]
score = np.asarray(b[:, genes].X.mean(axis=1)).ravel()
xy = pos[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy()
nn = NearestNeighbors(radius=16 * PX).fit(xy)
nb = nn.radius_neighbors(xy, return_distance=False)
sm = np.array([score[i].mean() for i in nb])
epi = sm > threshold_otsu(sm)
de = NearestNeighbors(n_neighbors=1).fit(xy[epi]).kneighbors(xy)[0][:, 0]
ds = NearestNeighbors(n_neighbors=1).fit(xy[~epi]).kneighbors(xy)[0][:, 0]
dist = np.where(epi, -ds, de) / PX
EDGES = np.arange(-100, 221, 20); DB = pd.cut(dist, EDGES, labels=EDGES[:-1] + 10).astype(float)
TF = ["MYC", "E2F1", "ASCL2", "KLF4", "NFKB1", "RELA", "IRF1", "STAT1", "SPI1", "SMAD3", "TWIST1", "SNAI2"]
LR = ["SPP1^CD44", "EREG^EGFR", "AREG^EGFR", "TNC^ITGA5", "CXCL12^CXCR4", "MIF^CD74"]
units = ad.read_h5ad(SL / "enact_area_exp4um__units.h5ad")
uxy = np.asarray(units.obsm["spatial"])[:, :2]
uidx, unear = E.nearest_unit(uxy, xy, 15 * PX)
tile = pd.Index(units.obs_names).str.extract(r"^(t\d{3})_")[0].to_numpy()
rows, summ = [], []
for s in ["units", "superspot_g2", "superspot_g5"]:
    u = units if s == "units" else ad.read_h5ad(SL / f"enact_area_exp4um__{s}.h5ad")
    if s == "units":
        idx = uidx
    else:
        loc = units.obs[f"ms_{s}"].astype(int).to_numpy()
        memb = pd.Index(u.obs_names).get_indexer(pd.Index([f"{t}_MS{i:07d}" for t, i in zip(tile, loc)]))
        idx = memb[uidx]
    T = pd.DataFrame(np.asarray(u.obsm["tf_ulm"], np.float32), columns=u.uns["tf_ulm_names"])
    T = T[[f for f in TF if f in T]].iloc[idx].reset_index(drop=True)
    L = local_lr(u, LR).iloc[idx].reset_index(drop=True)
    F = pd.concat([T, L], axis=1)
    ok = unear & np.isfinite(DB)
    prof = F[ok].groupby(DB[ok]).mean(); prof["n_bins"] = pd.Series(DB[ok]).value_counts().reindex(prof.index).to_numpy()
    rows.append(prof.reset_index(names="dist_um").assign(sample=LABEL, set=s))
    sd = F[ok].std()
    for f in F.columns:
        p = prof[f]
        summ.append(dict(sample=LABEL, set=s, feature=f, rim_contrast=float((p.loc[[10, 30]].mean() - p.loc[110:].mean()) / sd[f]),
                         epithelium_mean=float(F.loc[ok & (dist < -10), f].mean()), stroma_mean=float(F.loc[ok & (dist > 50), f].mean())))
pd.concat(rows, ignore_index=True).to_parquet(OUT)
pd.DataFrame(summ).to_csv(str(OUT).replace(".parquet", "_summary.csv"), index=False)
print("epithelial bins", int(epi.sum()), "of", len(epi)); print(pd.DataFrame(summ).query("set=='units'").round(2).to_string())
