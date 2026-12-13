"""TF-activity head.

    tf = infer_tf_activity(adata, net="collectri")      # -> AnnData [units x TFs]

Default backend 'native' = univariate linear model (ULM) identical in statistic to
decoupler's `ulm`: for each unit, the t-value of the correlation between the
unit's expression vector and the TF's signed target-weight vector across all genes
that are targets in the network.  Implemented with sparse matrix algebra, so it
scales to 1e5-1e6 units.  `backend="decoupler"` calls decoupler itself (use it to
verify the native numbers on one dataset: they should correlate ~1).

Input is RAW counts; this head normalises (CP10k + log1p) internally, so it is
safe to call on cells, 8 um bins and metaspots alike.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .utils import get_counts, log_normalize, spatial_weights


# ----------------------------------------------------------------------------
def load_net(net="collectri", organism: str = "human") -> pd.DataFrame:
    """Return a DataFrame[source, target, weight].  `net` may be a DataFrame, a
    csv/tsv path, or 'collectri' (needs decoupler and, on first use, internet)."""
    if isinstance(net, pd.DataFrame):
        df = net
    elif isinstance(net, str) and net.lower() == "collectri":
        import decoupler as dc

        if hasattr(dc, "op") and hasattr(dc.op, "collectri"):          # decoupler >= 2
            df = dc.op.collectri(organism=organism)
        else:                                                         # decoupler 1.x
            df = dc.get_collectri(organism=organism, split_complexes=False)
    else:
        df = pd.read_csv(net, sep=None, engine="python")
    df = df[["source", "target", "weight"]].dropna().copy()
    df["weight"] = df["weight"].astype(float)
    return df.drop_duplicates(["source", "target"])


def ulm_scores(X: sp.spmatrix, genes, net: pd.DataFrame, min_n: int = 5, chunk: int = 50_000,
               universe: str = "all"):
    """Native ULM.  X: units x genes (normalised); returns (scores [units x TFs], tf names, n_targets).

    universe="all" (default) regresses over every gene that is non-zero in at least one
    unit, with weight 0 for non-targets - exactly what decoupler>=2 `dc.mt.ulm` does
    (it drops empty features, then builds a features x sources adjacency).
    universe="targets" restricts the regression to genes that are targets of some TF
    (the earlier hdbench behaviour; NOT decoupler-equivalent).
    """
    X = X.tocsr()
    nonempty = np.asarray(X.getnnz(axis=0)).ravel() > 0
    genes = pd.Index(genes)[nonempty]
    X = X[:, np.where(nonempty)[0]]
    net = net[net["target"].isin(genes)]
    cnt = net.groupby("source")["target"].transform("size")
    net = net[cnt >= min_n]
    if net.empty:
        raise ValueError("No TF has >= min_n targets among the measured genes.")
    tfs = pd.Index(net["source"].unique())
    if universe == "all":
        used = genes
    elif universe == "targets":
        used = pd.Index(net["target"].unique())
    else:
        raise ValueError("universe must be 'all' or 'targets'")
    gi = used.get_indexer(net["target"])
    ti = tfs.get_indexer(net["source"])
    W = sp.csr_matrix((net["weight"].to_numpy(float), (gi, ti)), shape=(len(used), len(tfs)))
    cols = genes.get_indexer(used)
    Xu = X[:, cols].astype(np.float64)
    G = len(used)
    sw, sww = np.asarray(W.sum(axis=0)).ravel(), np.asarray(W.multiply(W).sum(axis=0)).ravel()
    wvar = sww - sw**2 / G                       # ||w - mean||^2
    out = np.zeros((Xu.shape[0], len(tfs)), dtype=np.float32)
    for s in range(0, Xu.shape[0], chunk):
        xc = Xu[s:s + chunk]
        sx = np.asarray(xc.sum(axis=1)).ravel()
        sxx = np.asarray(xc.multiply(xc).sum(axis=1)).ravel()
        xvar = sxx - sx**2 / G                   # ||x - mean||^2
        sxw = (xc @ W).toarray()                 # sum_g x_g w_g
        cov = sxw - np.outer(sx, sw) / G
        with np.errstate(divide="ignore", invalid="ignore"):
            r = cov / np.sqrt(np.outer(xvar, wvar))
            r = np.clip(np.nan_to_num(r), -0.999999, 0.999999)
            t = r * np.sqrt((G - 2) / (1.0 - r**2))
        out[s:s + chunk] = t
    n_targets = np.asarray((W != 0).sum(axis=0)).ravel()
    return out, tfs, n_targets


def infer_tf_activity(adata, net="collectri", organism: str = "human", method: str = "ulm", min_n: int = 5,
                      layer: str | None = None, backend: str = "native", log_normalized: bool = False,
                      key_added: str = "tf_ulm", universe: str = "all"):
    """TF activity per unit.  Returns AnnData(X = scores, var = TFs) that shares
    obs / obsm['spatial'] / uns['spatial'] with `adata`; scores are also stored in
    `adata.obsm[key_added]`.

    Set log_normalized=True only if `adata.X` already holds log-normalised data.
    """
    import anndata as ad

    netdf = load_net(net, organism)
    if backend == "native":
        if method != "ulm":
            raise ValueError("native backend implements method='ulm' only; use backend='decoupler' for others")
        Xn = adata.X if log_normalized else log_normalize(get_counts(adata, layer))
        S, tfs, nt = ulm_scores(Xn, adata.var_names, netdf, min_n=min_n, universe=universe)
    elif backend == "decoupler":
        S, tfs, nt = _decoupler_scores(adata, netdf, method, min_n, layer, log_normalized)
    else:
        raise ValueError("backend must be 'native' or 'decoupler'")
    tf = ad.AnnData(X=S, obs=adata.obs.copy(), var=pd.DataFrame({"n_targets": nt}, index=list(tfs)))
    for key in ("spatial",):
        if key in adata.obsm:
            tf.obsm[key] = np.asarray(adata.obsm[key])
    if "spatial" in adata.uns:
        tf.uns["spatial"] = adata.uns["spatial"]
    tf.uns["tf"] = dict(method=method, backend=backend, min_n=min_n, net_size=int(len(netdf)), universe=universe)
    adata.obsm[key_added] = S
    adata.uns[f"{key_added}_names"] = list(tfs)
    return tf


def _decoupler_scores(adata, netdf, method, min_n, layer, log_normalized):  # pragma: no cover (needs decoupler)
    import anndata as ad
    import decoupler as dc

    X = adata.X if log_normalized else log_normalize(get_counts(adata, layer))
    tmp = ad.AnnData(X=X, obs=pd.DataFrame(index=adata.obs_names), var=pd.DataFrame(index=adata.var_names))
    if hasattr(dc, "mt"):                                               # decoupler >= 2
        getattr(dc.mt, method)(data=tmp, net=netdf, tmin=min_n)
        sc_ = tmp.obsm[f"score_{method}"]
        cols = list(sc_.columns) if hasattr(sc_, "columns") else list(range(sc_.shape[1]))
        vals = np.asarray(sc_, dtype=np.float32)
    else:                                                               # decoupler 1.x
        getattr(dc, f"run_{method}")(mat=tmp, net=netdf, source="source", target="target", weight="weight",
                                      min_n=min_n, verbose=False, use_raw=False)
        est = tmp.obsm[f"{method}_estimate"]
        cols, vals = list(est.columns), est.to_numpy(np.float32)
    nt = netdf.groupby("source").size().reindex(cols).fillna(0).to_numpy()
    return vals, pd.Index(cols), nt


# ----------------------------------------------------------------------------
# small analysis helpers used by the benchmark
# ----------------------------------------------------------------------------
def tf_by_group(tf, groupby: str) -> pd.DataFrame:
    """Mean TF activity per category of obs[groupby] -> DataFrame [TFs x groups]."""
    g = tf.obs[groupby].astype(str).to_numpy()
    X = np.asarray(tf.X)
    df = pd.DataFrame(X, columns=tf.var_names)
    return df.groupby(g).mean().T


def morans_i(values: np.ndarray, coords: np.ndarray, k: int = 8, max_dist_factor: float | None = 3.0) -> np.ndarray:
    """Global Moran's I for every column of `values` (units x features), kNN weights."""
    V = np.asarray(values, float)
    W = spatial_weights(coords, k=k, max_dist_factor=max_dist_factor, row_normalize=False)
    z = V - V.mean(0)
    den = (z * z).sum(0)
    num = np.einsum("ij,ij->j", z, W @ z)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num((len(V) / W.sum()) * num / den)
