"""Cluster-side extraction of SPATCH whole-slide values onto the reference 8 um bins (small parquet to plot locally).

python scripts/spatch_maps_extract.py cluster/spatch_coad_wholeslide.yaml <out.parquet>
Columns: x, y, truth_class, truth_region, CODEX protein means (8 um radius) for PanCK/SMA/CD68/CD20/CD3e,
TF activity of CDX2/ELF3/TWIST1/SPI1/PAX5/MYC per arm x unit set, and domains re-run with n = #niches.
"""
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import yaml
from sklearn.neighbors import NearestNeighbors

from hdbench import evaluate as E
from hdbench import find_domains

cfg = yaml.safe_load(open(sys.argv[1])); OUT = sys.argv[2]
WD = Path(cfg["workdir"]); D = Path(cfg["data"]["path"]); ROOT = D.parent
PX = 1 / json.loads((D / "binned_outputs/square_002um/spatial/scalefactors_json.json").read_text())["microns_per_pixel"]
ref = pd.read_parquet(WD / "slide_eval/ref.parquet")
xy = ref[["x", "y"]].to_numpy()
out = ref[["x", "y", "truth_class", "truth_region"]].copy()
# CODEX protein around each bin (registered frame)
tr = json.loads((ROOT / "he_to_codex.json").read_text()); A3 = np.asarray(tr["he_to_codex_affine_3x2"])
cod = ad.read_h5ad(ROOT / "proteome/adata_codex.h5ad")
C = np.asarray(cod.X.todense() if hasattr(cod.X, "todense") else cod.X)
cxy = np.column_stack([xy, np.ones(len(xy))]) @ A3
ind = NearestNeighbors().fit(np.asarray(cod.obsm["spatial"])).radius_neighbors(cxy, radius=8 / tr["codex_um_per_px"], return_distance=False)
for prot in ["Pan-Cytokeratin", "SMA", "CD68", "CD20", "CD3e"]:
    j = list(cod.var_names).index(prot)
    out[f"codex_{prot}"] = np.array([C[i, j].mean() if len(i) else np.nan for i in ind], dtype=np.float32)
k = int(pd.Series(ref.truth_region.dropna()).nunique())
TFS = ["CDX2", "ELF3", "TWIST1", "SPI1", "PAX5", "MYC"]
for arm in ["grid8um", "bin2cell", "enact_area", "enact_area_exp4um"]:
    units = ad.read_h5ad(WD / "slide" / f"{arm}__units.h5ad")
    uidx, unear = E.nearest_unit(np.asarray(units.obsm["spatial"])[:, :2], xy, 15 * PX)
    tile = pd.Index(units.obs_names).str.extract(r"^(t\d{3})_")[0].to_numpy()
    for s in ["units", "superspot_g2", "superspot_g5"]:
        u = units if s == "units" else ad.read_h5ad(WD / "slide" / f"{arm}__{s}.h5ad")
        if s == "units":
            idx = uidx
        else:
            loc = units.obs[f"ms_{s}"].astype(int).to_numpy()
            idx = pd.Index(u.obs_names).get_indexer(pd.Index([f"{t}_MS{i:07d}" for t, i in zip(tile, loc)]))[uidx]
        T = pd.DataFrame(np.asarray(u.obsm["tf_ulm"], np.float32), columns=u.uns["tf_ulm_names"])
        for f in TFS:
            if f in T:
                v = T[f].to_numpy()[idx].astype(np.float32); v[~unear] = np.nan
                out[f"{arm}__{s}__{f}"] = v
        if arm == "enact_area_exp4um" and s in ("units", "superspot_g5"):
            find_domains(u, method="leiden", n_domains=k, k=15, key_added="dom_k")
            d = u.obs["dom_k"].astype(str).to_numpy()[idx].astype(object); d[~unear] = None
            out[f"{arm}__{s}__domain_k"] = d
        print(arm, s, flush=True)
        del u
out.to_parquet(OUT)
print("done", out.shape)
