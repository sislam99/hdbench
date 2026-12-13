"""Intrinsic (annotation-free) quality summary of an analysis unit set."""
from __future__ import annotations

import numpy as np

from .utils import get_counts


def unit_qc(adata, label: str | None = None) -> dict:
    """Numbers to report per arm of the grid: how many units, how big, how sparse."""
    X = get_counts(adata)
    tot = np.asarray(X.sum(axis=1)).ravel()
    ng = np.diff(X.indptr)
    d = dict(n_units=int(adata.n_obs), median_counts=float(np.median(tot)), median_genes=float(np.median(ng)),
             frac_zero=float(1 - X.nnz / (X.shape[0] * X.shape[1])), frac_units_lt100_genes=float((ng < 100).mean()))
    if "n_bins" in adata.obs and adata.obs["n_bins"].notna().any():
        d["median_bins_per_unit"] = float(adata.obs["n_bins"].median())
    if "n_units" in adata.obs:
        d["median_units_per_metaspot"] = float(adata.obs["n_units"].median())
        d["frac_singletons"] = float((adata.obs["n_units"] == 1).mean())
    if label:
        d["label"] = label
    return d
