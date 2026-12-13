"""Shared low-level helpers (numpy/scipy/sklearn only, no AnnData needed)."""
from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.neighbors import NearestNeighbors


# ----------------------------------------------------------------------------
# counts / normalisation
# ----------------------------------------------------------------------------
def get_counts(adata, layer: str | None = None) -> sp.csr_matrix:
    """Return RAW counts as CSR. Order: explicit `layer` > layers['counts'] > X."""
    if layer is not None:
        X = adata.layers[layer]
    elif "counts" in adata.layers:
        X = adata.layers["counts"]
    else:
        X = adata.X
    X = X.tocsr() if sp.issparse(X) else sp.csr_matrix(np.asarray(X))
    if X.nnz:
        if not np.isfinite(X.data).all() or X.data.min() < 0:
            raise ValueError("Counts contain negative / non-finite values; pass raw counts.")
        frac = np.abs(X.data - np.round(X.data)) > 1e-6
        if X.data.max() < 15 and frac.mean() > 0.5:
            warnings.warn(
                "X looks log-normalised (small, mostly non-integer values). "
                "hdbench aggregates and re-normalises RAW counts; set layers['counts'].",
                stacklevel=2,
            )
    return X


def log_normalize(X: sp.spmatrix, target_sum: float = 1e4) -> sp.csr_matrix:
    """CP10k + log1p on a sparse matrix (returns a new float32 CSR)."""
    X = X.tocsr().astype(np.float32, copy=True)
    s = np.asarray(X.sum(axis=1)).ravel()
    s[s == 0] = 1.0
    X = sp.diags((target_sum / s).astype(np.float32)) @ X
    X = X.tocsr()
    X.data = np.log1p(X.data)
    return X


def get_pcs(X_counts: sp.spmatrix, n_pcs: int = 30, n_hvg: int = 2000, seed: int = 0) -> np.ndarray:
    """Counts -> log-CP10k -> top-variance genes -> scale -> PCA.

    Deliberately simple and identical for every arm of a benchmark. To use your
    own embedding (e.g. scanpy HVGs, Harmony) put it in `adata.obsm[<key>]` and
    pass `use_rep=<key>` to the high-level functions.
    """
    Xl = log_normalize(X_counts)
    n, g = Xl.shape
    n_pcs = int(min(n_pcs, n - 1, g - 1))
    mean = np.asarray(Xl.mean(axis=0)).ravel()
    sq = np.asarray(Xl.multiply(Xl).mean(axis=0)).ravel()
    var = np.maximum(sq - mean**2, 0)
    idx = np.argsort(var)[::-1][: min(n_hvg, g)]
    Xh = Xl[:, idx]
    if n * len(idx) <= 4e8:  # dense path (~1.6 GB float32 max)
        Xd = Xh.toarray()
        Xd -= Xd.mean(axis=0)
        sd = Xd.std(axis=0)
        sd[sd == 0] = 1.0
        Xd /= sd
        np.clip(Xd, -10, 10, out=Xd)
        return PCA(n_components=n_pcs, svd_solver="randomized", random_state=seed).fit_transform(Xd).astype(np.float32)
    # very large: sparse truncated SVD without centring (first PC ~ mean)
    return TruncatedSVD(n_components=n_pcs, random_state=seed).fit_transform(Xh).astype(np.float32)


# ----------------------------------------------------------------------------
# spatial graphs
# ----------------------------------------------------------------------------
def knn_edges(coords: np.ndarray, k: int, return_nn1: bool = False):
    """Undirected, de-duplicated kNN edge list (a<b) with Euclidean lengths."""
    coords = np.asarray(coords, dtype=float)
    n = coords.shape[0]
    k = int(min(k, n - 1))
    d, idx = NearestNeighbors(n_neighbors=k + 1).fit(coords).kneighbors(coords)
    i = np.repeat(np.arange(n), k)
    j = idx[:, 1:].ravel()
    dd = d[:, 1:].ravel()
    m = i != j
    a = np.minimum(i[m], j[m])
    b = np.maximum(i[m], j[m])
    dd = dd[m]
    key = a.astype(np.int64) * n + b
    _, first = np.unique(key, return_index=True)
    out = (a[first], b[first], dd[first])
    if return_nn1:
        return out + (float(np.median(d[:, 1])),)
    return out


def spatial_weights(coords, k: int = 15, max_dist_factor: float | None = 3.0, row_normalize: bool = True) -> sp.csr_matrix:
    """Symmetric spatial kNN adjacency. Edges longer than `max_dist_factor` x the
    median nearest-neighbour distance are removed (do not bridge tissue gaps)."""
    a, b, d, nn1 = knn_edges(coords, k, return_nn1=True)
    if max_dist_factor:
        keep = d <= max_dist_factor * max(nn1, 1e-12)
        a, b = a[keep], b[keep]
    n = len(coords)
    W = sp.coo_matrix((np.ones(len(a) * 2), (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    W.data[:] = 1.0
    if row_normalize:
        s = np.asarray(W.sum(axis=1)).ravel()
        s[s == 0] = 1.0
        W = sp.diags(1.0 / s) @ W
    return W.tocsr()


def aggregate_rows(X: sp.spmatrix, labels: np.ndarray):
    """Sum rows of X by integer labels -> (csr [n_groups x genes], group sizes)."""
    labels = np.asarray(labels)
    uniq, inv = np.unique(labels, return_inverse=True)
    n = len(inv)
    M = sp.csr_matrix((np.ones(n, dtype=np.float32), (inv, np.arange(n))), shape=(len(uniq), n))
    return (M @ X.tocsr()).tocsr(), inv, np.bincount(inv)
