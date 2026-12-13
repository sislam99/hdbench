"""Choose the pooling level from sequencing depth (rule derived from the hdbench benchmark).

Thinning the reads of two colorectal Visium HD slides showed that the cost of pooling cells into metaspots, in
cell-type resolution, grows with the number of genes detected per cell, while region-level readouts gain at every
depth.  `recommend_pooling` reports the median genes per unit and the matching recommendation.
"""
import numpy as np


def median_genes(adata, layer=None) -> float:
    from .utils import get_counts
    X = get_counts(adata, layer)
    return float(np.median(np.diff(X.tocsr().indptr)))


def recommend_pooling(adata, layer=None, low: float = 300, high: float = 400) -> dict:
    """Median genes per unit and the recommended pooling level for (a) cell-type / cell-cell questions and
    (b) region / domain questions.  Thresholds (genes per cell) follow the depth experiment of the paper."""
    g = median_genes(adata, layer)
    if g < low:
        cell = "SuperSpot gamma = 2 (light pooling costs nothing at this depth)"
    elif g <= high:
        cell = "single cells, or SuperSpot gamma = 2 if signal is too sparse (expected cost ~0.01-0.02 accuracy)"
    else:
        cell = "single cells (pooling costs cell-type resolution at this depth)"
    return {"median_genes_per_unit": g, "cell_type_and_cell_cell": cell,
            "regions_and_domains": "SuperSpot gamma = 5 (helps at every depth)"}
