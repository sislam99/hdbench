"""Reference-based evaluation against 10x's own annotation of the CRC slide (P2CRC).

Reference (10XGenomics/HumanColonCancer_VisiumHD, MetaData/):
  P2CRC_Metadata.parquet  per 8 um bin: RCTD deconvolution vs the matched Chromium Flex
                          atlas (DeconvolutionClass / DeconvolutionLabel1), tumour periphery
                          ('Tumor', '50 micron', 'Tissue'), unsupervised clusters.
  SingleCell_MetaData.csv.gz  Level2 -> Level1 cell-type map.

Everything is evaluated on the SAME set of reference 8 um bins for every arm: each bin takes
the value / label of the nearest unit centroid (cells, 8 um grid, metaspots alike), so arms
with different unit counts are compared on identical sample points.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

CONFIDENT = ("singlet", "doublet_certain")
EXPECTED_TFS = {
    "Tumor": ["CDX2", "HNF4A", "ELF3", "KLF5", "MYC", "ASCL2"],
    "Intestinal Epithelial": ["CDX2", "HNF4A", "ELF3", "KLF5"],
    "Fibroblast": ["TWIST1", "PRRX1", "TWIST2"],
    "Smooth Muscle": ["MYOCD", "SRF"],
    "Endothelial": ["ERG", "SOX17", "FLI1"],
    "T cells": ["TBX21", "RUNX3", "EOMES"],
    "B cells": ["PAX5", "IRF4", "PRDM1", "XBP1"],
    "Myeloid": ["SPI1", "CEBPB", "IRF8"],
}


def load_reference(meta_parquet, sc_meta_csv, tissue_positions_8um):
    """-> DataFrame per in-tissue 8 um bin: x, y (full-res px), L2, L1 (confident only), periphery, unsup_L1."""
    m = pd.read_parquet(meta_parquet)
    tp = pd.read_parquet(tissue_positions_8um)
    m = m.merge(tp, on="barcode")
    m = m[m["in_tissue"] == 1]
    sc = pd.read_csv(sc_meta_csv)
    l2l1 = sc.groupby("Level2")["Level1"].agg(lambda x: x.value_counts().index[0]).to_dict()
    conf = m["DeconvolutionClass"].isin(CONFIDENT)
    out = pd.DataFrame({
        "x": m["pxl_col_in_fullres"].to_numpy(), "y": m["pxl_row_in_fullres"].to_numpy(),
        "array_row8": m["array_row"].to_numpy(), "array_col8": m["array_col"].to_numpy(),
        "L2": np.where(conf, m["DeconvolutionLabel1"].astype(object), None),
        "periphery": m["Periphery"].astype(object).to_numpy(),
        "unsup_L1": m["UnsupervisedL1"].astype(object).to_numpy()}, index=m["barcode"].to_numpy())
    out["L1"] = out["L2"].map(l2l1)
    return out


def window_reference(ref, rows2, cols2):
    """Reference bins inside a 2 um array window (8 um bin = 4x4 2 um bins)."""
    r0, r1 = rows2[0] // 4, (rows2[1] + 3) // 4
    c0, c1 = cols2[0] // 4, (cols2[1] + 3) // 4
    m = ref["array_row8"].between(r0, r1 - 1) & ref["array_col8"].between(c0, c1 - 1)
    return ref[m].copy()


def compartments(ref, radius_um=50.0, px_per_um=1 / 0.2737012522439323, min_frac=0.0):
    """Tissue-compartment reference: majority confident L1 label within `radius_um` of each bin."""
    xy = ref[["x", "y"]].to_numpy()
    lab = ref["L1"].to_numpy()
    ok = pd.notna(lab)
    cats = np.array(sorted(set(lab[ok])))
    code = np.full(len(lab), -1)
    code[ok] = np.searchsorted(cats, lab[ok])
    nn = NearestNeighbors(radius=radius_um * px_per_um).fit(xy)
    ind = nn.radius_neighbors(xy, return_distance=False)
    out = []
    for nb in ind:
        c = code[nb]; c = c[c >= 0]
        out.append(cats[np.bincount(c, minlength=len(cats)).argmax()] if len(c) else None)
    return np.array(out, dtype=object)


def nearest_unit(units_xy, ref_xy, max_dist_px):
    d, i = NearestNeighbors(n_neighbors=1).fit(units_xy).kneighbors(ref_xy)
    return i[:, 0], d[:, 0] <= max_dist_px


def tf_auroc(tf_values: pd.DataFrame, labels: np.ndarray, min_pos: int = 20) -> dict:
    """AUROC of each expected TF for its reference cell type (one-vs-rest)."""
    from sklearn.metrics import roc_auc_score

    out = {}
    ok = pd.notna(labels)
    for t, tfs in EXPECTED_TFS.items():
        y = labels[ok] == t
        if y.sum() < min_pos or (~y).sum() < min_pos:
            continue
        for f in tfs:
            if f in tf_values:
                out[f"{f}|{t}"] = roc_auc_score(y, tf_values[f].to_numpy()[ok])
    return out


def tf_celltype_accuracy(tf_values: np.ndarray, labels: np.ndarray, groups: np.ndarray | None = None,
                         seed: int = 0) -> float:
    """Balanced accuracy of predicting the reference cell type from TF activities alone
    (standardised scores, multinomial logistic regression, 5-fold CV; spatial blocks as
    groups when given, so neighbouring sample points never sit in train and test)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ok = pd.notna(labels)
    vc = pd.Series(labels[ok]).value_counts()
    keep = ok & np.isin(labels, vc[vc >= 30].index)
    X, y = np.asarray(tf_values)[keep], labels[keep].astype(str)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=0.1))
    cv = GroupKFold(5) if groups is not None else StratifiedKFold(5, shuffle=True, random_state=seed)
    pred = cross_val_predict(clf, X, y, cv=cv, groups=groups[keep] if groups is not None else None)
    return float(balanced_accuracy_score(y, pred))


# ----------------------------------------------------------------------------
# matched single-cell reference (TF activity per cell type in Chromium Flex)
# ----------------------------------------------------------------------------
def sc_marker_tfs(sc_prof: pd.DataFrame, n: int = 3, min_cells_types=None) -> dict:
    """Top-n TFs per cell type by specificity in the scRNA reference: mean ULM t in the type minus
    the maximum over all other types (data-driven alternative to EXPECTED_TFS)."""
    out = {}
    for t in sc_prof.columns:
        other = sc_prof.drop(columns=t).max(axis=1)
        out[t] = list((sc_prof[t] - other).sort_values(ascending=False).index[:n])
    return out


def tf_sc_concordance(tf_values: pd.DataFrame, labels: np.ndarray, sc_prof: pd.DataFrame, n_top: int = 100,
                      min_n: int = 20) -> float:
    """Median over the n_top most cell-type-variable TFs (in scRNA) of the Pearson r, across cell
    types, between spatial mean TF activity per reference type and the scRNA mean per type."""
    ok = pd.notna(labels)
    lab = pd.Series(labels[ok]).astype(str).to_numpy()
    vc = pd.Series(lab).value_counts()
    types = [t for t in vc[vc >= min_n].index if t in sc_prof.columns]
    if len(types) < 4:
        return np.nan
    tfs = [t for t in sc_prof.loc[:, types].var(axis=1).sort_values(ascending=False).index if t in tf_values][:n_top]
    sp_mean = tf_values.loc[ok, tfs].groupby(lab).mean().T[types]
    r = [np.corrcoef(sp_mean.loc[t], sc_prof.loc[t, types])[0, 1] for t in tfs]
    return float(np.nanmedian(r))
