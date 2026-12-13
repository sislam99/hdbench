"""hdbench - Visium HD: bins -> cells -> metaspots -> TF activity / spatial domains.

Heavy dependencies (anndata, bin2cell, igraph, decoupler) are imported lazily inside
the functions that need them, so `import hdbench` is cheap and the array-level
cores can be used/tested without them.
"""
__version__ = "0.2.0"

from .advise import recommend_pooling
from .domains import find_domains
from .io import crop_bins, read_visium_hd, read_visium_hd_window
from .metaspot import make_metaspots
from .morph import add_morphology_features
from .qc import unit_qc
from .segment import run_enact_official, segment_cells
from .tf import infer_tf_activity, morans_i, tf_by_group

__all__ = ["read_visium_hd", "read_visium_hd_window", "crop_bins", "segment_cells", "run_enact_official", "add_morphology_features",
           "make_metaspots", "infer_tf_activity", "tf_by_group", "morans_i", "find_domains", "unit_qc", "recommend_pooling"]
