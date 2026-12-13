"""Metaspot formation (SuperSpot-style) - one function, several variants.

    make_metaspots(adata, method="superspot", gamma=5, ...)

method
  "spatial"    spatial proximity only (baseline; no expression, no image)
  "superspot"  spatial kNN graph, edge weight = transcriptomic similarity (PCs)   [Teleman et al. 2025]
  "morph"      as superspot, but the edge distance also includes H&E appearance features

clustering (how the graph is cut into n/gamma groups)
  "walktrap"   igraph walktrap (SuperSpot default, O(n^2)-ish: fine up to ~1e5 units)
  "greedy"     igraph fast-greedy (SuperSpot's choice for very large data)
  "ward"       scikit-learn Ward agglomeration constrained to the spatial graph
               (always returns exactly n/gamma groups; needs no igraph)

Differences from the previous `spatial_metaspot_clustering` (all deliberate):
  * input is never modified (no in-place log1p)
  * RAW counts are summed, and the result is returned as raw counts (re-normalise
    downstream) - summing log-normalised values is not a count aggregation
  * top-F longest edges are dropped as in SuperSpot (default 0.4 for graph methods)
  * optional purity split by an annotation + connected-component split
  * sparse, vectorised aggregation (no per-group python loops / X.nonzero() misalignment)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import AgglomerativeClustering

from .utils import aggregate_rows, get_counts, get_pcs, knn_edges

METHODS = ("spatial", "superspot", "morph")
CLUSTERINGS = ("walktrap", "greedy", "ward")


# ----------------------------------------------------------------------------
# core (array level, no AnnData) - unit-tested
# ----------------------------------------------------------------------------
def _edge_dist(F: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(F[a] - F[b], axis=1)


def edge_weights(a, b, pcs=None, morph=None, morph_weight: float = 1.0) -> np.ndarray:
    """Similarity in (0,1]: 1 - d/max(d).  Each modality's distance is divided by its
    median edge distance so that `morph_weight` = 1 means 'equal influence'."""
    d2 = np.zeros(len(a))
    if pcs is not None:
        d = _edge_dist(pcs, a, b)
        d2 += (d / max(np.median(d), 1e-12)) ** 2
    if morph is not None:
        d = _edge_dist(morph, a, b)
        d2 += morph_weight**2 * (d / max(np.median(d), 1e-12)) ** 2
    d = np.sqrt(d2)
    w = 1.0 - d / max(d.max(), 1e-12)
    return np.maximum(w, 1e-3)


def drop_longest(a, b, d, frac: float):
    if frac <= 0:
        return np.ones(len(a), bool)
    return d <= np.quantile(d, 1.0 - frac)


def _n_target(n: int, gamma: float) -> int:
    return int(max(2, round(n / gamma)))


def merge_small(labels: np.ndarray, a: np.ndarray, b: np.ndarray, w: np.ndarray, min_size: int) -> np.ndarray:
    """Merge every group smaller than `min_size` into the adjacent group it is most strongly
    similar to (mean edge weight over the graph a-b; near-ties go to the smallest neighbour).  Groups are processed smallest
    first and sizes are updated as they merge (so two singletons become one pair rather than
    chaining into a large blob).  Groups with no neighbour stay as they are."""
    lab = np.unique(labels, return_inverse=True)[1]
    size = np.bincount(lab).astype(np.int64)
    K = len(size)
    if not (size < min_size).any():
        return lab
    la, lb = lab[a], lab[b]
    m = la != lb
    C = sp.coo_matrix((np.r_[w[m], w[m]], (np.r_[la[m], lb[m]], np.r_[lb[m], la[m]])), shape=(K, K)).tocsr()
    C.sum_duplicates()
    parent = np.arange(K)

    def find(x):
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            parent[x], x = r, parent[x]
        return r

    for s_ in np.argsort(size, kind="stable"):
        r = find(s_)
        if size[r] >= min_size:
            continue
        nb, wt = C.indices[C.indptr[s_]:C.indptr[s_ + 1]], C.data[C.indptr[s_]:C.indptr[s_ + 1]]
        if len(nb) == 0:
            continue
        roots = np.array([find(x) for x in nb])
        ok = roots != r
        if not ok.any():
            continue
        acc, cnt = {}, {}
        for rt, ww in zip(roots[ok], wt[ok]):
            acc[rt] = acc.get(rt, 0.0) + ww
            cnt[rt] = cnt.get(rt, 0) + 1
        mean = {k: acc[k] / cnt[k] for k in acc}          # mean similarity: no snowballing into big groups
        top = max(mean.values())
        cand = [k for k in mean if mean[k] >= 0.95 * top]
        t = min(cand, key=lambda k: (size[k], -mean[k]))  # among near-ties prefer the smallest group
        parent[r] = t
        size[t] += size[r]
    roots = np.array([find(x) for x in range(K)])
    return np.unique(roots[lab], return_inverse=True)[1]


def _cut_dendrogram(dendro, n, n_target, a, b, w, min_size, n_min):
    """Cut a walktrap/fast-greedy dendrogram so that, AFTER merging groups < min_size,
    the number of groups is ~n_target (bisection on the cut level)."""
    if min_size <= 1:
        return np.asarray(dendro.as_clustering(n_target).membership)
    lo, hi, best = max(n_target, n_min), n, None
    for _ in range(25):
        k = (lo + hi) // 2
        lab = merge_small(np.asarray(dendro.as_clustering(k).membership), a, b, w, min_size)
        cnt = lab.max() + 1
        if best is None or abs(cnt - n_target) < abs(best.max() + 1 - n_target):
            best = lab
        if cnt == n_target or hi - lo <= 1:
            break
        lo, hi = (k, hi) if cnt < n_target else (lo, k)
    return best


def cluster_graph(n, a, b, w, n_target, clustering="walktrap", feats=None, seed=0, min_size: int = 1,
                  merge_edges=None) -> np.ndarray:
    """Cut the graph into `n_target` groups (fewer if the graph has more components).

    min_size > 1 (walktrap/greedy): groups smaller than min_size are merged into their most
    similar spatial neighbour (over `merge_edges`=(a,b,w), default the clustering graph) and the
    dendrogram cut is moved so the final count still matches n_target.  Without this a
    walktrap cut at n/gamma leaves ~50 % singletons at gamma=2 on cells."""
    n_comp, comp = connected_components(sp.coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)
    n_target = max(n_target, n_comp)
    if clustering in ("walktrap", "greedy"):
        try:
            import igraph as ig
        except ImportError as e:  # pragma: no cover
            raise ImportError("clustering='walktrap'/'greedy' needs python-igraph (pip install igraph); "
                              "or use clustering='ward'.") from e
        g = ig.Graph(n=n, edges=list(zip(a.tolist(), b.tolist())), directed=False)
        g.es["weight"] = w.tolist()
        dendro = g.community_walktrap(weights="weight", steps=4) if clustering == "walktrap" \
            else g.community_fastgreedy(weights="weight")
        ma, mb, mw = merge_edges if merge_edges is not None else (a, b, w)
        return _cut_dendrogram(dendro, n, n_target, ma, mb, mw, min_size, n_comp)
    if clustering == "ward":
        if n_comp > 1:  # sklearn would silently add long links; cluster components independently instead
            out = np.zeros(n, dtype=int)
            nxt = 0
            sizes = np.bincount(comp)
            quota = np.maximum(1, np.round(sizes / sizes.sum() * n_target).astype(int))
            for c in range(n_comp):
                idx = np.where(comp == c)[0]
                if len(idx) <= quota[c]:
                    out[idx] = nxt + np.arange(len(idx))
                    nxt += len(idx)
                    continue
                remap = -np.ones(n, int)
                remap[idx] = np.arange(len(idx))
                m = comp[a] == c
                lab = _ward(len(idx), remap[a[m]], remap[b[m]], feats[idx], quota[c])
                out[idx] = lab + nxt
                nxt += lab.max() + 1
            return out
        return _ward(n, a, b, feats, n_target)
    raise ValueError(f"clustering must be one of {CLUSTERINGS}")


def _ward(n, a, b, feats, k):
    A = sp.coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    A = (A + A.T).tocsr()
    return AgglomerativeClustering(n_clusters=int(k), connectivity=A, linkage="ward").fit_predict(feats)


def split_by_annotation(labels: np.ndarray, annot: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Make metaspots pure w.r.t. `annot`, then spatially connected (SuperSpot Fig. 1B)."""
    n = len(labels)
    codes = pd.factorize(annot, use_na_sentinel=False)[0].astype(np.int64)
    pair = labels.astype(np.int64) * (codes.max() + 1) + codes
    same = pair[a] == pair[b]
    G = sp.coo_matrix((np.ones(same.sum()), (a[same], b[same])), shape=(n, n))
    _, comp = connected_components(G, directed=False)
    return comp


# ----------------------------------------------------------------------------
# public AnnData function
# ----------------------------------------------------------------------------
def make_metaspots(
    adata,
    method: str = "superspot",
    gamma: float = 5,
    *,
    clustering: str = "walktrap",
    k: int = 8,
    drop_long_edges: float | None = None,
    n_pcs: int = 30,
    use_rep: str | None = None,
    morph_key: str = "pixel_feat",
    morph_weight: float = 1.0,
    split_by: str | None = None,
    layer: str | None = None,
    coord_key: str = "spatial",
    key_added: str = "metaspot",
    min_size: int | None = None,
    seed: int = 0,
):
    """Merge neighbouring, transcriptionally (and visually) similar units.

    Parameters
    ----------
    adata : units to merge (cells, 8 um bins, 2 um bins ...). Raw counts in
        layers['counts'] (or X).  `adata` is not modified except that the
        membership is written to `adata.obs[key_added]`.
    gamma : graining level; target number of metaspots = n_units / gamma.
    k : spatial kNN (SuperSpot: 6 for Visium, 8 for Visium HD bins; cells: 6-10).
    drop_long_edges : fraction of the longest spatial edges removed (SuperSpot F=0.4).
        None -> 0.4 for walktrap/greedy, 0 for ward.
    use_rep : name of an `obsm` embedding to use instead of the built-in PCA.
    split_by : obs column; metaspots are split so each contains one category, then
        split into spatially connected components => final gamma < requested.
    Returns
    -------
    AnnData of metaspots: X = summed raw counts; layers['counts'] same;
    obsm['spatial'] = centroid; obs['n_units'], obs['n_bins'] (if present);
    obsm[morph_key] = mean of unit features (method='morph');
    uns['metaspot'] = parameters + effective gamma.
    """
    import anndata as ad

    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if drop_long_edges is None:
        drop_long_edges = 0.0 if clustering == "ward" else 0.4
    n = adata.n_obs
    coords = np.asarray(adata.obsm[coord_key], float)[:, :2]
    X = get_counts(adata, layer)

    a0, b0, d0 = knn_edges(coords, k)
    keep = drop_longest(a0, b0, d0, drop_long_edges)
    a, b = a0[keep], b0[keep]

    pcs = morph = None
    if method in ("superspot", "morph"):
        pcs = np.asarray(adata.obsm[use_rep]) if use_rep else get_pcs(X, n_pcs=n_pcs, seed=seed)
    if method == "morph":
        if morph_key not in adata.obsm:
            raise KeyError(f"obsm['{morph_key}'] missing - run hdbench.morph.add_morphology_features first")
        morph = np.asarray(adata.obsm[morph_key], float)
        morph = (morph - morph.mean(0)) / np.where(morph.std(0) == 0, 1, morph.std(0))
    w0 = edge_weights(a0, b0, pcs, morph, morph_weight) if method != "spatial" else np.ones(len(a0))
    w = w0[keep]
    if min_size is None:
        min_size = max(2, int(round(gamma / 2))) if clustering in ("walktrap", "greedy") else 1

    # features used only by clustering='ward'
    if clustering == "ward":
        if method == "spatial":
            feats = (coords - coords.mean(0)) / coords.std(0)
        else:
            feats = pcs / max(pcs.std(), 1e-12)
            if morph is not None:
                feats = np.column_stack([feats, morph_weight * morph])
    else:
        feats = None

    labels = cluster_graph(n, a, b, w, _n_target(n, gamma), clustering, feats, seed, min_size=min_size,
                           merge_edges=(a0, b0, w0))
    if split_by is not None:
        labels = split_by_annotation(labels, adata.obs[split_by].to_numpy(), a, b)

    Xms, inv, size = aggregate_rows(X, labels)
    n_ms = Xms.shape[0]
    xy = np.zeros((n_ms, 2))
    np.add.at(xy, inv, coords)
    xy /= size[:, None]

    obs = pd.DataFrame({"n_units": size}, index=[f"MS{i:07d}" for i in range(n_ms)])
    if "n_bins" in adata.obs and adata.obs["n_bins"].notna().any():
        obs["n_bins"] = np.bincount(inv, weights=adata.obs["n_bins"].fillna(0).to_numpy(), minlength=n_ms)
    ms = ad.AnnData(X=Xms.astype(np.float32), obs=obs, var=adata.var.copy())
    ms.layers["counts"] = ms.X.copy()
    ms.obsm["spatial"] = xy
    if morph_key in adata.obsm:
        M = np.asarray(adata.obsm[morph_key], float)
        agg = np.zeros((n_ms, M.shape[1]))
        np.add.at(agg, inv, M)
        ms.obsm[morph_key] = (agg / size[:, None]).astype(np.float32)
    if "spatial" in adata.uns:
        ms.uns["spatial"] = adata.uns["spatial"]
    hd = dict(adata.uns.get("hdbench", {}))
    ms.uns["hdbench"] = hd
    ms.uns[key_added] = dict(method=method, clustering=clustering, gamma_requested=float(gamma), k=k,
                             drop_long_edges=float(drop_long_edges), min_size=int(min_size), n_pcs=n_pcs, morph_weight=float(morph_weight),
                             split_by=split_by, n_input_units=int(n), n_metaspots=int(n_ms),
                             gamma_effective=float(n / n_ms), n_singletons=int((size == 1).sum()))
    adata.obs[key_added] = pd.Categorical(inv.astype(str))
    return ms
