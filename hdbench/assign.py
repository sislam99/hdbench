"""ENACT-style bin -> cell assignment, implemented on rasterised cell labels.

Why raster instead of Shapely polygons?  ENACT intersects 2 um bin squares with
StarDist polygons.  Here each 2 um bin is sampled on an `n_sub x n_sub` sub-grid
and the fraction of sub-points falling in each cell label approximates the
bin-cell intersection area (n_sub=4 on a 0.5 um/px label image is pixel exact).
This is vectorisable over millions of bins, needs no Shapely and re-uses the
label image Bin2cell already produced, so both arms share ONE segmentation and
differ only in how bins are assigned.  Cross-check against the official package
(`backend="official"`) on at least one region before trusting absolute numbers.

Assignment rules
----------------
naive               bins overlapping exactly 1 cell go 100% to it; shared bins dropped
weighted_by_area    + shared bins split by intersection area (per bin, sums to 1)
weighted_by_gene    + shared bins split PER GENE in proportion to each cell's naive count
                      of that gene (area split where no information)           [*]
weighted_by_cluster + shared bins split PER GENE in proportion to the mean
                      expression of that gene in the cell's cluster             [*]

[*] Reconstructed from the ENACT paper/README names; the paper's Supplement S1
    is the authority. Verify against the official implementation.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.cluster import KMeans

from .utils import get_pcs, log_normalize

METHODS = ("naive", "weighted_by_area", "weighted_by_gene", "weighted_by_cluster")


# ----------------------------------------------------------------------------
# sampling bins on the label image
# ----------------------------------------------------------------------------
def fit_bin_affine(array_col, array_row, xy, max_resid_bins: float = 0.25) -> np.ndarray:
    """Least-squares affine map [col,row,1] -> xy-pixels. Returns B (3x2).

    Handles rotation / shear between the capture array and the image, and any
    x/y ordering of `xy`.  Raises if the fit is poor (wrong coordinate key).
    """
    n = len(array_col)
    A = np.column_stack([np.asarray(array_col, float), np.asarray(array_row, float), np.ones(n)])
    xy = np.asarray(xy, float)
    B, *_ = np.linalg.lstsq(A, xy, rcond=None)
    resid = np.linalg.norm(A @ B - xy, axis=1)
    pitch = np.linalg.norm(B[:2], axis=1).mean()
    if np.percentile(resid, 99) > max_resid_bins * pitch:
        raise ValueError(
            "Affine fit between array_row/col and pixel coordinates is poor "
            f"(99th pct residual {np.percentile(resid, 99):.2f}px vs pitch {pitch:.2f}px). "
            "Check `spatial_key`."
        )
    return B


def sample_bins(adata, sampler, n_sub: int = 3, spatial_key: str = "spatial_cropped_150_buffer") -> np.ndarray:
    """Label ids at n_sub^2 points inside every bin -> int array (n_bins, n_sub^2).

    `sampler(adata, xy) -> int labels` maps pixel coordinates (same frame as
    `spatial_key`) to label ids, 0 = background.
    """
    B = fit_bin_affine(adata.obs["array_col"].to_numpy(), adata.obs["array_row"].to_numpy(), adata.obsm[spatial_key])
    base = np.asarray(adata.obsm[spatial_key], float)
    offs = (np.arange(n_sub) + 0.5) / n_sub - 0.5  # sub-point centres in bin units
    cols = []
    for dr in offs:
        for dc in offs:
            shift = np.array([dc, dr]) @ B[:2]
            cols.append(np.asarray(sampler(adata, base + shift), dtype=np.int64))
    return np.column_stack(cols)


def array_label_sampler(label_img: np.ndarray, scale: float = 1.0):
    """Sampler for an in-memory label image (xy order = [col,row]); used in tests
    and for custom segmentations."""
    H, W = label_img.shape

    def _s(adata, xy):
        c = np.clip(np.rint(xy[:, 0] * scale).astype(int), 0, W - 1)
        r = np.clip(np.rint(xy[:, 1] * scale).astype(int), 0, H - 1)
        return label_img[r, c]

    return _s


def overlap_from_samples(samples: np.ndarray):
    """(n_bins, S) label samples -> (csr [n_bins x n_cells] area fractions, label ids)."""
    ids = np.unique(samples[samples > 0])
    n, S = samples.shape
    rows = np.repeat(np.arange(n), S)
    flat = samples.ravel()
    m = flat > 0
    cols = np.searchsorted(ids, flat[m])
    ov = sp.coo_matrix((np.full(m.sum(), 1.0 / S), (rows[m], cols)), shape=(n, len(ids))).tocsr()
    ov.sum_duplicates()
    return ov, ids


# ----------------------------------------------------------------------------
# assignment
# ----------------------------------------------------------------------------
def _expand_pairs(Xs: sp.csr_matrix, pair_bin: np.ndarray):
    """For every (bin,cell) pair list the non-zero (gene,value) of the bin."""
    lens = np.diff(Xs.indptr)[pair_bin]
    tot = int(lens.sum())
    pair_rep = np.repeat(np.arange(len(pair_bin)), lens)
    csum = np.cumsum(lens) - lens
    offs = np.arange(tot) - np.repeat(csum, lens)
    pos = np.repeat(Xs.indptr[pair_bin], lens) + offs
    return pair_rep, Xs.indices[pos], Xs.data[pos]


def _lookup(keys_sorted: np.ndarray, vals_sorted: np.ndarray, q: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(keys_sorted, q)
    pos = np.clip(pos, 0, max(len(keys_sorted) - 1, 0))
    if len(keys_sorted) == 0:
        return np.zeros(len(q))
    hit = keys_sorted[pos] == q
    return np.where(hit, vals_sorted[pos], 0.0)


def _per_gene_shared(Xs, ov_s, ref, G, mode, chunk=200_000):
    """Shared-bin contribution (cells x genes) with gene-specific weights.

    ref: sparse (cells x G) 'naive counts' for mode='gene'; tuple
         (profiles [K+1 x G], cell_cluster [cells]) for mode='cluster'
         (row K of profiles is all-zero = cells without any unique bin).
    """
    C = ov_s.shape[1]
    ov = ov_s.tocsr()
    out_r, out_c, out_v = [], [], []
    if mode == "gene":
        R = ref.tocoo()
        rk = R.row.astype(np.int64) * G + R.col
        o = np.argsort(rk)
        rk, rv = rk[o], R.data[o].astype(float)
    for s in range(0, ov.shape[0], chunk):
        e = min(s + chunk, ov.shape[0])
        ovc = ov[s:e].tocoo()
        Xc = Xs[s:e]
        pb, pc, pa = ovc.row, ovc.col, ovc.data
        area_tot = np.bincount(pb, weights=pa, minlength=e - s)
        pair_rep, genes, vals = _expand_pairs(Xc, pb)
        cells = pc[pair_rep]
        if mode == "gene":
            num = _lookup(rk, rv, cells.astype(np.int64) * G + genes)
        else:
            prof, cl = ref
            num = prof[cl[cells], genes].astype(float)
        gk = pb[pair_rep].astype(np.int64) * G + genes
        _, inv = np.unique(gk, return_inverse=True)
        den = np.bincount(inv, weights=num)[inv]
        area_w = (pa / area_tot[pb])[pair_rep]
        w = np.where(den > 0, num / np.where(den > 0, den, 1.0), area_w)
        out_r.append(cells)
        out_c.append(genes)
        out_v.append(vals * w)
    r, c, v = np.concatenate(out_r), np.concatenate(out_c), np.concatenate(out_v)
    return sp.coo_matrix((v, (r, c)), shape=(C, G)).tocsr()


def assign_bins_to_cells(
    X: sp.spmatrix,
    overlap: sp.csr_matrix,
    method: str = "weighted_by_area",
    n_clusters: int = 4,
    n_hvg: int = 1000,
    seed: int = 0,
):
    """Aggregate bin counts X (bins x genes) into cells.

    Returns (counts csr [cells x genes] float32, info dict).
    Count conservation: for every non-naive method the output sum equals the
    sum over all bins that touch >=1 cell; for naive it equals the unique bins.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    X = X.tocsr().astype(np.float64)
    overlap = overlap.tocsr()
    n_bins, n_cells = overlap.shape
    G = X.shape[1]
    ncell_per_bin = np.diff(overlap.indptr)
    uniq = ncell_per_bin == 1
    shared = ncell_per_bin > 1

    Au = overlap[uniq]
    Au = sp.csr_matrix((np.ones(Au.nnz), Au.indices, Au.indptr), shape=Au.shape)
    counts = (Au.T @ X[uniq]).tocsr()  # naive

    info = dict(
        n_bins_touching=int((ncell_per_bin > 0).sum()),
        n_unique_bins=int(uniq.sum()),
        n_shared_bins=int(shared.sum()),
        frac_shared=float(shared.sum() / max((ncell_per_bin > 0).sum(), 1)),
        area_bins=np.asarray(overlap.sum(axis=0)).ravel(),
        n_unique_bins_per_cell=np.asarray(Au.sum(axis=0)).ravel(),
    )
    if method == "naive" or shared.sum() == 0:
        return counts.astype(np.float32), info

    Ov_s, Xs = overlap[shared], X[shared]
    if method == "weighted_by_area":
        rs = np.asarray(Ov_s.sum(axis=1)).ravel()
        Wn = sp.diags(1.0 / rs) @ Ov_s
        counts = counts + (Wn.T @ Xs)
    elif method == "weighted_by_gene":
        counts = counts + _per_gene_shared(Xs, Ov_s, counts, G, "gene")
    else:  # weighted_by_cluster
        prof, cl = _cluster_profiles(counts, n_clusters, n_hvg, seed)
        counts = counts + _per_gene_shared(Xs, Ov_s, (prof, cl), G, "cluster")
        info["cluster"] = cl
    return sp.csr_matrix(counts, dtype=np.float32), info


def _cluster_profiles(naive: sp.csr_matrix, n_clusters: int, n_hvg: int, seed: int):
    """KMeans on PCs of naive counts -> per-cluster mean CP-normalised profile (+ zero row)."""
    n, G = naive.shape
    tot = np.asarray(naive.sum(axis=1)).ravel()
    ok = tot > 0
    if ok.sum() < max(2 * n_clusters, 10):
        K = 1
        cl = np.where(ok, 0, K)
    else:
        K = n_clusters
        pcs = get_pcs(naive[ok], n_pcs=min(20, ok.sum() - 2), n_hvg=n_hvg, seed=seed)
        cl = np.full(n, K)
        cl[ok] = KMeans(K, n_init=5, random_state=seed).fit_predict(pcs)
    prop = sp.diags(1.0 / np.where(tot > 0, tot, 1.0)) @ naive
    prof = np.zeros((K + 1, G))  # last row = zero profile (no unique bins)
    for k in range(K):
        m = (cl == k) & ok
        if m.any():
            prof[k] = np.asarray(prop[m].mean(axis=0)).ravel()
    return prof, cl
