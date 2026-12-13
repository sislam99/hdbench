"""External spatial-domain baseline: BANKSY (Singhal et al. 2024, pybanksy) on the same units as hdbench.

    python scripts/banksy_slide.py <wholeslide config> <crc|tonsil|spatch>

For ENACT +4 um cells and SuperSpot g2 / g5 metaspots: log-normalised counts, 2,000 HVGs, BANKSY matrix
(official pybanksy: scaled-Gaussian neighbour weights, 15 neighbours, max_m = 1, lambda = 0.8 "domain" setting),
PCA 20, Leiden on a 50-NN graph with the resolution searched to give the target number of domains (BANKSY's own
clustering recipe).  Targets: 10 domains (as in hdbench runs) and as many domains as truth regions; hdbench's
Leiden-on-smoothed-PCA is re-run at the second target too so both methods are compared at equal k.
Scored on the reference 8 um bins exactly like evaluate_slide.py.  Writes <workdir>/slide_eval/banksy_metrics.csv
and banksy_dom_<set>_k<k>.parquet.
"""
import json
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import yaml
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from banksy.embed_banksy import generate_banksy_matrix
from banksy.initialize_banksy import initialize_banksy
from hdbench import evaluate as E
from hdbench import find_domains
from hdbench.utils import get_counts

cfg = yaml.safe_load(open(sys.argv[1])); KIND = sys.argv[2]
WD = Path(cfg["workdir"]); SL = WD / "slide"; EV = WD / "slide_eval"
D = Path(cfg["data"]["path"])
PX = 1 / json.loads((D / "binned_outputs/square_002um/spatial/scalefactors_json.json").read_text())["microns_per_pixel"]
ARM = "enact_area_exp4um"
t0 = time.time()
ref = pd.read_parquet(EV / "ref.parquet"); rxy = ref[["x", "y"]].to_numpy()
REG = ref["truth_region"].to_numpy(dtype=object); okr = pd.notna(REG)
K_TRUTH = int(pd.Series(REG[okr]).nunique())
units = ad.read_h5ad(SL / f"{ARM}__units.h5ad")
uidx, unear = E.nearest_unit(np.asarray(units.obsm["spatial"])[:, :2], rxy, 15 * PX)
tile = pd.Index(units.obs_names).str.extract(r"^(t\d{3})_")[0].to_numpy()


def knn_graph(Z, k=50):
    """symmetrised kNN graph (as in BANKSY's Leiden recipe) as an igraph Graph."""
    import igraph as ig
    from sklearn.neighbors import NearestNeighbors
    ind = NearestNeighbors(n_neighbors=k).fit(Z).kneighbors(Z, return_distance=False)
    src = np.repeat(np.arange(len(Z)), k); dst = ind.ravel()
    e = np.unique(np.sort(np.column_stack([src, dst]), 1), axis=0); e = e[e[:, 0] != e[:, 1]]
    return ig.Graph(n=len(Z), edges=e.tolist())


def leiden_k(g, a, target, key, seed=0):
    import random
    lo, hi = 0.01, 3.0
    best = None
    for _ in range(20):
        r = (lo + hi) / 2
        random.seed(seed)
        lab = np.array(g.community_leiden(objective_function="modularity", resolution=r, n_iterations=2).membership)
        n = len(np.unique(lab))
        if best is None or abs(n - target) < best[0]:
            best = (abs(n - target), r, lab)
        if n == target:
            break
        lo, hi = (r, hi) if n < target else (lo, r)
    a.obs[key] = best[2].astype(str)
    return len(np.unique(best[2]))


def score(labels, idx):
    d = np.asarray(labels).astype(str)[idx]; ok = okr & unear
    return normalized_mutual_info_score(REG[ok].astype(str), d[ok]), adjusted_rand_score(REG[ok].astype(str), d[ok])


rows = []
for s in ["units", "superspot_g2", "superspot_g5"]:
    u = units if s == "units" else ad.read_h5ad(SL / f"{ARM}__{s}.h5ad")
    if s == "units":
        idx = uidx
    else:
        loc = units.obs[f"ms_{s}"].astype(int).to_numpy()
        idx = pd.Index(u.obs_names).get_indexer(pd.Index([f"{t}_MS{i:07d}" for t, i in zip(tile, loc)]))[uidx]
    a = ad.AnnData(get_counts(u).astype(np.float32), obs=pd.DataFrame(index=u.obs_names), var=pd.DataFrame(index=u.var_names))
    sc.pp.filter_genes(a, min_cells=10)
    sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=2000)
    a = a[:, a.var.highly_variable].copy()
    xy = np.asarray(u.obsm["spatial"], float)[:, :2]
    a.obs["x"], a.obs["y"] = xy[:, 0], xy[:, 1]; a.obsm["coord_xy"] = xy
    t1 = time.time()
    bd = initialize_banksy(a, ("x", "y", "coord_xy"), num_neighbours=15, nbr_weight_decay="scaled_gaussian", max_m=1,
                           plt_edge_hist=False, plt_nbr_weights=False, plt_agf_angles=False, plt_theta=False)
    bd, bm = generate_banksy_matrix(a, bd, [0.8], 1, verbose=False)
    Xb = bm.X.toarray() if hasattr(bm.X, "toarray") else np.asarray(bm.X)
    Z = PCA(20, random_state=0).fit_transform(Xb.astype(np.float32)); del Xb, bm, bd
    b = ad.AnnData(np.zeros((a.n_obs, 1), np.float32)); g = knn_graph(Z, 50)
    t_emb = time.time() - t1
    for k in sorted({10, K_TRUTH}):
        n = leiden_k(g, b, k, f"banksy_k{k}")
        nmi, ari = score(b.obs[f"banksy_k{k}"], idx)
        rows.append(dict(set=s, method="BANKSY", target_k=k, n_domains=n, NMI=nmi, ARI=ari, seconds=round(time.time() - t1)))
        pd.DataFrame({"dom": np.asarray(b.obs[f"banksy_k{k}"]).astype(str)[idx]}).to_parquet(EV / f"banksy_dom_{s}_k{k}.parquet")
        print(s, "BANKSY", k, n, round(nmi, 3), f"{time.time() - t0:.0f}s", flush=True)
    # hdbench domains at the same targets
    nmi, ari = score(u.obs["domain"], idx)
    rows.append(dict(set=s, method="hdbench Leiden (smoothed PCA)", target_k=10, n_domains=u.obs["domain"].nunique(), NMI=nmi, ARI=ari))
    if K_TRUTH != 10:
        t2 = time.time()
        find_domains(u, method="leiden", n_domains=K_TRUTH, k=15, key_added="dom_kt")
        nmi, ari = score(u.obs["dom_kt"], idx)
        rows.append(dict(set=s, method="hdbench Leiden (smoothed PCA)", target_k=K_TRUTH, n_domains=u.obs["dom_kt"].nunique(),
                         NMI=nmi, ARI=ari, seconds=round(time.time() - t2)))
    pd.DataFrame(rows).to_csv(EV / "banksy_metrics.csv", index=False)
    print(pd.DataFrame(rows).tail(4).to_string(), flush=True)
    if s != "units":
        del u
print("done", f"{time.time() - t0:.0f}s")
