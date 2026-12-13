"""Cluster-side extraction of whole-slide feature maps on the 8 um bin grid (small parquet to plot locally).

python scripts/slide_maps_extract.py <wholeslide config> <out.parquet>
Columns: barcode index, x, y (full-res px), um_per_px, epithelial score / mask / signed distance to the epithelial
edge (same definition as epithelial_edge.py), TF activity (ENACT +4 um cells and SuperSpot g2/g5) and local
SPP1->CD44 score.
"""
import json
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

cfg = yaml.safe_load(open(sys.argv[1])); OUT = sys.argv[2]
D = Path(cfg["data"]["path"]); SL = Path(cfg["workdir"]) / "slide"
MPP = json.loads((D / "binned_outputs/square_002um/spatial/scalefactors_json.json").read_text())["microns_per_pixel"]; PX = 1 / MPP
b = sc.read_10x_h5(D / "binned_outputs/square_008um/filtered_feature_bc_matrix.h5"); b.var_names_make_unique()
pos = pd.read_parquet(D / "binned_outputs/square_008um/spatial/tissue_positions.parquet").set_index("barcode").loc[b.obs_names]
b = b[pos.in_tissue.to_numpy() == 1]; pos = pos.loc[b.obs_names]
sc.pp.normalize_total(b, 1e4); sc.pp.log1p(b)
genes = [g for g in ["EPCAM", "KRT8", "KRT20", "CDH17"] if g in b.var_names]
score = np.asarray(b[:, genes].X.mean(axis=1)).ravel()
xy = pos[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy()
nb = NearestNeighbors(radius=16 * PX).fit(xy).radius_neighbors(xy, return_distance=False)
sm = np.array([score[i].mean() for i in nb]); epi = sm > threshold_otsu(sm)
de = NearestNeighbors(n_neighbors=1).fit(xy[epi]).kneighbors(xy)[0][:, 0]
ds = NearestNeighbors(n_neighbors=1).fit(xy[~epi]).kneighbors(xy)[0][:, 0]
out = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "epi_score": sm.astype(np.float32), "epi": epi,
                    "dist_um": (np.where(epi, -ds, de) / PX).astype(np.float32)}, index=b.obs_names)
out["um_per_px"] = MPP
del b
TFS = ["MYC", "E2F1", "IRF1", "SPI1", "NFKB1", "RELA", "TWIST1", "CDX2", "ASCL2"]
units = ad.read_h5ad(SL / "enact_area_exp4um__units.h5ad")
uidx, unear = E.nearest_unit(np.asarray(units.obsm["spatial"])[:, :2], xy, 15 * PX)
tile = pd.Index(units.obs_names).str.extract(r"^(t\d{3})_")[0].to_numpy()
for s in ["units", "superspot_g2", "superspot_g5"]:
    u = units if s == "units" else ad.read_h5ad(SL / f"enact_area_exp4um__{s}.h5ad")
    if s == "units":
        idx = uidx
    else:
        loc = units.obs[f"ms_{s}"].astype(int).to_numpy()
        idx = pd.Index(u.obs_names).get_indexer(pd.Index([f"{t}_MS{i:07d}" for t, i in zip(tile, loc)]))[uidx]
    T = pd.DataFrame(np.asarray(u.obsm["tf_ulm"], np.float32), columns=u.uns["tf_ulm_names"])
    for f in TFS:
        if f in T:
            v = T[f].to_numpy()[idx].astype(np.float32); v[~unear] = np.nan; out[f"{s}__{f}"] = v
    L = local_lr(u, ["SPP1^CD44"])
    if "SPP1^CD44" in L:
        v = L["SPP1^CD44"].to_numpy()[idx].astype(np.float32); v[~unear] = np.nan; out[f"{s}__SPP1^CD44"] = v
    print(s, flush=True)
    if s != "units":
        del u
out.to_parquet(OUT)
print("done", out.shape)
