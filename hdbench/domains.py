"""Spatial-domain head.

    find_domains(adata, method="leiden", n_domains=8)

Recipe (deliberately simple, so differences between arms of a benchmark come from the
*units*, not from a clever domain algorithm):

  1. embedding Z : PCA of log-CP10k counts (or your `use_rep`), optionally + H&E features
  2. spatial smoothing:  Z <- (1-alpha) Z + alpha * W Z   (n_smooth times), W = row-normalised
     spatial kNN graph with long edges removed (does not bridge tissue gaps)
  3. clustering of the smoothed embedding into `n_domains`:
       "leiden"  kNN graph on Z, Leiden, resolution searched to hit n_domains   (needs igraph + leidenalg)
       "ward"    Ward agglomeration constrained to the spatial graph (contiguous domains)
       "kmeans"  k-means (not spatially constrained; reference)

Works on any unit type (cells, metaspots, 8 um bins).  Because units differ in size,
`k` should be comparable in *physical* radius across arms - see README (benchmark notes).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.neighbors import NearestNeighbors

from .utils import get_counts, get_pcs, spatial_weights

METHODS = ("leiden", "ward", "kmeans")


# ----------------------------------------------------------------------------
def smooth_embedding(Z: np.ndarray, W: sp.csr_matrix, alpha: float = 0.5, n_iter: int = 2) -> np.ndarray:
    out = np.asarray(Z, dtype=np.float64)
    for _ in range(n_iter):
        out = (1 - alpha) * out + alpha * (W @ out)
    return out


def search_resolution(fn, target: int, lo: float = 0.01, hi: float = 5.0, iters: int = 12):
    """fn(res) -> labels. Bisect resolution so that #clusters ~ target (monotone assumption)."""
    best = None
    for _ in range(iters):
        mid = (lo * hi) ** 0.5
        lab = fn(mid)
        k = len(np.unique(lab))
        if best is None or abs(k - target) < abs(len(np.unique(best[1])) - target):
            best = (mid, lab)
        if k == target:
            break
        lo, hi = (mid, hi) if k < target else (lo, mid)
    return best


def _leiden(Z, k, seed, n_domains, resolution):
    import igraph as ig
    import leidenalg

    nn = NearestNeighbors(n_neighbors=k + 1).fit(Z)
    d, idx = nn.kneighbors(Z)
    n = len(Z)
    i = np.repeat(np.arange(n), k)
    j = idx[:, 1:].ravel()
    m = i != j
    e = np.unique(np.sort(np.column_stack([i[m], j[m]]), axis=1), axis=0)
    g = ig.Graph(n=n, edges=e.tolist(), directed=False)

    def run(res):
        part = leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition, resolution_parameter=res,
                                        seed=seed)
        return np.asarray(part.membership)

    if n_domains is None:
        return run(resolution if resolution is not None else 1.0)
    return search_resolution(run, n_domains)[1]


def cluster_embedding(Z, W, method, n_domains, resolution=None, k_expr=15, seed=0):
    if method == "kmeans":
        return KMeans(n_domains, n_init=10, random_state=seed).fit_predict(Z)
    if method == "ward":
        return AgglomerativeClustering(n_clusters=n_domains, connectivity=(W + W.T).tocsr(),
                                       linkage="ward").fit_predict(Z)
    if method == "leiden":
        return _leiden(Z, k_expr, seed, n_domains, resolution)
    raise ValueError(f"method must be one of {METHODS}")


# ----------------------------------------------------------------------------
def find_domains(
    adata,
    method: str = "leiden",
    n_domains: int | None = 8,
    *,
    resolution: float | None = None,
    k: int = 15,
    alpha: float = 0.5,
    n_smooth: int = 2,
    max_dist_factor: float | None = 3.0,
    n_pcs: int = 30,
    use_rep: str | None = None,
    morph_key: str | None = None,
    morph_weight: float = 0.5,
    layer: str | None = None,
    coord_key: str = "spatial",
    key_added: str = "domain",
    seed: int = 0,
):
    """Assign each unit to a spatial domain; result in `adata.obs[key_added]`.

    morph_key : e.g. 'pixel_feat' to append standardised H&E features (weight `morph_weight`,
                relative to the PC block's total standard deviation).
    n_domains : target number of domains. For method='leiden' the resolution is searched;
                pass n_domains=None and a `resolution` to fix it instead.
    """
    coords = np.asarray(adata.obsm[coord_key], float)[:, :2]
    Z = np.asarray(adata.obsm[use_rep]) if use_rep else get_pcs(get_counts(adata, layer), n_pcs=n_pcs, seed=seed)
    if morph_key is not None:
        M = np.asarray(adata.obsm[morph_key], float)
        M = (M - M.mean(0)) / np.where(M.std(0) == 0, 1, M.std(0))
        Z = np.column_stack([Z / max(Z.std(), 1e-12), morph_weight * M / np.sqrt(M.shape[1])])
    W = spatial_weights(coords, k=k, max_dist_factor=max_dist_factor, row_normalize=True)
    Zs = smooth_embedding(Z, W, alpha=alpha, n_iter=n_smooth)
    lab = cluster_embedding(Zs, W, method, n_domains, resolution, seed=seed)
    adata.obs[key_added] = pd.Categorical(np.asarray(lab).astype(str))
    adata.obsm[f"X_{key_added}_emb"] = Zs.astype(np.float32)
    adata.uns[key_added] = dict(method=method, n_domains_requested=n_domains, n_domains_found=int(len(np.unique(lab))),
                                k=k, alpha=alpha, n_smooth=n_smooth, morph_key=morph_key, morph_weight=morph_weight)
    return adata
