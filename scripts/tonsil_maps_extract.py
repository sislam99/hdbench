"""Tonsil: TF activity (ENACT +4 um cells, SuperSpot g2/g5) on the reference 8 um bins, for figure maps.

Usage:
    python scripts/tonsil_maps_extract.py cluster/tonsil_wholeslide.yaml <out.parquet>
"""
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import yaml

from hdbench import evaluate as E

cfg = yaml.safe_load(open(sys.argv[1])); WD = Path(cfg["workdir"]); D = Path(cfg["data"]["path"])
PX = 1 / json.loads((D / "binned_outputs/square_002um/spatial/scalefactors_json.json").read_text())["microns_per_pixel"]
ref = pd.read_parquet(WD / "slide_eval/ref.parquet"); xy = ref[["x", "y"]].to_numpy()
out = ref[["x", "y", "array_row", "array_col", "CD20", "CD45", "aSMA", "truth_class", "truth_region"]].copy()
units = ad.read_h5ad(WD / "slide/enact_area_exp4um__units.h5ad")
uidx, unear = E.nearest_unit(np.asarray(units.obsm["spatial"])[:, :2], xy, 15 * PX)
tile = pd.Index(units.obs_names).str.extract(r"^(t\d{3})_")[0].to_numpy()
for s in ["units", "superspot_g2", "superspot_g5"]:
    u = units if s == "units" else ad.read_h5ad(WD / f"slide/enact_area_exp4um__{s}.h5ad")
    idx = uidx if s == "units" else pd.Index(u.obs_names).get_indexer(
        pd.Index([f"{t}_MS{i:07d}" for t, i in zip(tile, units.obs[f"ms_{s}"].astype(int).to_numpy())]))[uidx]
    T = pd.DataFrame(np.asarray(u.obsm["tf_ulm"], np.float32), columns=u.uns["tf_ulm_names"])
    for f in ["PAX5", "SPIB", "EBF1", "MYOCD"]:
        if f in T:
            v = T[f].to_numpy()[idx].astype(np.float32); v[~unear] = np.nan; out[f"{s}__{f}"] = v
    print(s, flush=True)
out.to_parquet(sys.argv[2]); print("done")
