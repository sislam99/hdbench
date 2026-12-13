"""Ligand-receptor (cell-cell communication) head - spatial co-localisation of LR expression."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import get_counts, log_normalize, spatial_weights


def load_resource(resource="consensus") -> pd.DataFrame:
    if isinstance(resource, pd.DataFrame):
        return resource[["ligand", "receptor"]].drop_duplicates()
    import liana as li

    return li.rs.select_resource(resource)[["ligand", "receptor"]].drop_duplicates()


def _entity(Xd: np.ndarray, gidx: dict, name: str):
    parts = name.split("_")
    if not all(p in gidx for p in parts):
        return None
    cols = [gidx[p] for p in parts]
    return Xd[:, cols].min(axis=1) if len(cols) > 1 else Xd[:, cols[0]]


def infer_lr(adata, resource="consensus", k: int = 8, max_dist_factor: float = 3.0, min_frac_expr: float = 0.01,
             layer: str | None = None, coord_key: str = "spatial", key_added: str = "lr_global") -> pd.DataFrame:
    res = load_resource(resource)
    X = log_normalize(get_counts(adata, layer))
    genes = set(adata.var_names)
    need = sorted({p for e in pd.concat([res.ligand, res.receptor]).unique() for p in e.split("_")} & genes)
    gidx = {g: i for i, g in enumerate(need)}
    Xd = X[:, adata.var_names.get_indexer(need)].toarray()
    W = spatial_weights(np.asarray(adata.obsm[coord_key])[:, :2], k=k, max_dist_factor=max_dist_factor,
                        row_normalize=True)
    ents = {}
    for e in pd.concat([res.ligand, res.receptor]).unique():
        v = _entity(Xd, gidx, e)
        if v is not None and (v > 0).mean() >= min_frac_expr and v.std() > 0:
            ents[e] = (v - v.mean()) / v.std()
    keep = res[res.ligand.isin(ents) & res.receptor.isin(ents)].reset_index(drop=True)
    names = list(ents)
    Z = np.column_stack([ents[e] for e in names])
    WZ = W @ Z
    pos = {e: i for i, e in enumerate(names)}
    li_, ri_ = keep.ligand.map(pos).to_numpy(), keep.receptor.map(pos).to_numpy()
    n = Z.shape[0]
    I_lr = np.einsum("ij,ij->j", Z[:, li_], WZ[:, ri_]) / n
    I_rl = np.einsum("ij,ij->j", Z[:, ri_], WZ[:, li_]) / n
    out = keep.assign(morans_bivar=(I_lr + I_rl) / 2,
                      lig_frac=[(Xd[:, gidx[p]] > 0).mean() if p in gidx else np.nan for p in keep.ligand.str.split("_").str[0]],
                      interaction=keep.ligand + "^" + keep.receptor)
    out = out.sort_values("morans_bivar", ascending=False).reset_index(drop=True)
    adata.uns[key_added] = out[["interaction", "morans_bivar"]].head(500).to_dict("list")
    return out


def local_lr(adata, pairs, k: int = 8, layer: str | None = None, coord_key: str = "spatial") -> pd.DataFrame:
    """Local (per-unit) ligand-receptor co-localisation score in [0, 1]."""
    import scipy.sparse as sp_

    X = log_normalize(get_counts(adata, layer)).tocsc()
    gi = {g: i for i, g in enumerate(adata.var_names)}
    W = spatial_weights(np.asarray(adata.obsm[coord_key])[:, :2], k=k, row_normalize=True)
    S = 0.5 * sp_.identity(W.shape[0], format="csr") + 0.5 * W

    def ent(name):
        parts = name.split("_")
        if not all(p in gi for p in parts):
            return None
        v = np.min(np.column_stack([X[:, gi[p]].toarray().ravel() for p in parts]), axis=1)
        v = S @ v
        hi = np.percentile(v, 99)
        return np.clip(v / hi, 0, 1) if hi > 0 else None

    out, cache = {}, {}
    for p in pairs:
        l_, r_ = p.split("^")
        for e in (l_, r_):
            if e not in cache:
                cache[e] = ent(e)
        if cache[l_] is not None and cache[r_] is not None:
            out[p] = np.sqrt(cache[l_] * cache[r_])
    return pd.DataFrame(out, index=adata.obs_names)
