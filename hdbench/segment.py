"""Bins -> cells.  One entry point: :func:`segment_cells`.

method="bin2cell"  Bin2cell (nuclei StarDist + label expansion + optional GEX labels)
method="enact"     ENACT-style assignment of 2 um bins to StarDist cells
                   (naive | weighted_by_area | weighted_by_gene | weighted_by_cluster)
method="grid"      NO segmentation: pool bins into square N um bins (8 um = 10x default) - baseline

All three return a *cell-level* AnnData with raw counts in X and layers['counts'],
`obsm['spatial']` (full-res px, [x,y]), `obs['n_bins']`, and `uns['spatial']` copied
from the bins so image-based features can be computed later.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import assign as A
from .utils import aggregate_rows, get_counts

SPATIAL_CROPPED = "spatial_cropped_150_buffer"


# ----------------------------------------------------------------------------
def segment_cells(
    adata,
    method: str = "bin2cell",
    workdir: str = "hdbench_work",
    label_dir: str | None = None,       # shared StarDist cache (he/gex npz); default = workdir
    *,
    # --- shared segmentation settings (identical for bin2cell/enact => fair comparison)
    mpp: float = 0.5,
    he_prob_thresh: float = 0.01,
    he_model: str = "2D_versatile_he",
    reuse_labels: bool = True,
    qc_min_gene_bins: int = 3,
    qc_min_bin_counts: int = 1,
    destripe: bool | None = None,       # None -> bin2cell: True (its default), enact: False
    min_cell_counts: int = 1,
    # --- bin2cell
    use_gex_labels: bool = True,
    gex_prob_thresh: float = 0.05,
    gex_nms_thresh: float = 0.5,
    gex_sigma: float = 5,
    expand_algorithm: str = "max_bin_distance",   # or "volume_ratio"
    max_bin_distance: int = 2,
    volume_ratio: float = 4,
    # --- enact
    assignment: str = "weighted_by_area",
    expand_um: float = 0.0,
    n_sub: int = 3,
    n_clusters: int = 4,
    n_hvg: int = 1000,
    # --- grid
    bin_um: float = 8.0,
    seed: int = 0,
):
    """Segment a Visium HD 2 um bin object into cells (or a grid baseline).

    Notes on confounders you should control in a benchmark
    ------------------------------------------------------
    * `destripe`: bin2cell's default rescales counts per bin (non-integer X). ENACT
      uses raw counts. Run both arms with the same setting at least once.
    * `expand_um`: bin2cell expands nuclei by 2 bins (4 um). ENACT's default is no
      expansion; set `expand_um` to match when you want assignment-only differences.
    * `he_prob_thresh`, `mpp`, `he_model` are shared so StarDist is run ONCE and
      cached (`reuse_labels`) - both arms then see the identical nuclei.
    """
    if method == "grid":
        return _grid_units(adata, bin_um)
    if adata.uns.get("hdbench_image", {}).get("type") == "if" and he_model == "2D_versatile_he":
        he_model = "2D_versatile_fluo"          # DAPI nuclei

    wd = Path(workdir)
    wd.mkdir(parents=True, exist_ok=True)
    ld = Path(label_dir) if label_dir else wd
    ld.mkdir(parents=True, exist_ok=True)
    adata = _qc_bins(adata, qc_min_gene_bins, qc_min_bin_counts)
    if method == "bin2cell":
        destripe = True if destripe is None else destripe
        cells = _run_bin2cell(adata, wd, ld, mpp, he_prob_thresh, he_model, reuse_labels, destripe, use_gex_labels,
                              gex_prob_thresh, gex_nms_thresh, gex_sigma, expand_algorithm, max_bin_distance,
                              volume_ratio)
    elif method == "enact":
        destripe = False if destripe is None else destripe
        if assignment not in A.METHODS:
            raise ValueError(f"assignment must be one of {A.METHODS}")
        cells = _run_enact_native(adata, wd, ld, mpp, he_prob_thresh, he_model, reuse_labels, destripe, assignment,
                                  expand_um, n_sub, n_clusters, n_hvg, seed)
    else:
        raise ValueError("method must be 'bin2cell', 'enact' or 'grid'")

    cells = _finalize(cells, adata, min_cell_counts)
    cells.uns["hdbench"] = dict(method=method, assignment=assignment if method == "enact" else None, mpp=mpp,
                                he_prob_thresh=he_prob_thresh, destripe=bool(destripe), expand_um=expand_um,
                                px_per_um_fullres=_px_per_um(adata))
    return cells


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _qc_bins(adata, min_gene_bins, min_bin_counts):
    import scanpy as sc

    sc.pp.filter_genes(adata, min_cells=min_gene_bins)
    sc.pp.filter_cells(adata, min_counts=min_bin_counts)
    return adata


def _px_per_um(adata, bin_um: float = 2.0) -> float:
    B = A.fit_bin_affine(adata.obs["array_col"].to_numpy(), adata.obs["array_row"].to_numpy(),
                         adata.obsm["spatial"])
    return float(np.linalg.norm(B[:2], axis=1).mean() / bin_um)


def _finalize(cells, bins, min_cell_counts):
    """Common clean-up: counts layer, QC filter, carry image info."""
    X = cells.X.tocsr() if sp.issparse(cells.X) else sp.csr_matrix(cells.X)
    keep = np.asarray(X.sum(axis=1)).ravel() >= min_cell_counts
    if not keep.all():
        cells = cells[keep].copy()
        X = X[keep]
    cells.X = X.astype(np.float32)
    cells.layers["counts"] = cells.X.copy()
    for key in ("spatial", "hdbench_crop"):
        if key in bins.uns:
            cells.uns[key] = bins.uns[key]
    if "n_bins" not in cells.obs:
        cells.obs["n_bins"] = np.nan
    return cells


def _grid_units(adata, bin_um):
    """Baseline: pool 2 um bins into square blocks of `bin_um` (8 um = 4x4 bins)."""
    import anndata as ad

    f = int(round(bin_um / 2.0))
    r = adata.obs["array_row"].to_numpy() // f
    c = adata.obs["array_col"].to_numpy() // f
    key = r.astype(np.int64) * (int(c.max()) + 2) + c
    X, inv, size = aggregate_rows(get_counts(adata), key)
    xy = np.zeros((X.shape[0], 2))
    np.add.at(xy, inv, np.asarray(adata.obsm["spatial"], float)[:, :2])
    xy /= size[:, None]
    obs = pd.DataFrame({"n_bins": size.astype(float)}, index=[f"grid{int(bin_um)}um_{i}" for i in range(X.shape[0])])
    cells = ad.AnnData(X=X.astype(np.float32), obs=obs, var=adata.var.copy())
    cells.obsm["spatial"] = xy
    cells.layers["counts"] = cells.X.copy()
    for key in ("spatial", "hdbench_crop"):
        if key in adata.uns:
            cells.uns[key] = adata.uns[key]
    cells.uns["hdbench"] = dict(method="grid", bin_um=bin_um, px_per_um_fullres=_px_per_um(adata))
    return cells


# ----------------------------------------------------------------------------
# Bin2cell (adapted from your b2c_pipeline)
# ----------------------------------------------------------------------------
def _block_size(shape, default=4096):
    """bin2cell always tiles with predict_instances_big, whose blocks must not exceed
    the image; a cropped window (~2.5 k px at 0.5 mpp) is smaller than 4096."""
    return int(min(default, (min(shape) // 64) * 64))


def _prepare_he_labels(adata, wd, mpp, prob_thresh, model, reuse):
    """scaled H&E + StarDist nuclei labels (cached). Returns npz path."""
    import bin2cell as b2c

    he_img, he_npz = wd / "he.tiff", wd / "he.npz"
    img = scaled_he_crop(adata, mpp=mpp, save_path=str(he_img))     # also sets obsm[SPATIAL_CROPPED]
    if reuse and he_npz.exists():
        print(f"[hdbench] reusing cached StarDist labels: {he_npz}")
    else:
        norm = adata.uns.get("hdbench_norm", {}).get("stardist")
        if norm is None:
            b2c.stardist(image_path=str(he_img), labels_npz_path=str(he_npz), stardist_model=model,
                         prob_thresh=prob_thresh, block_size=_block_size(img.shape[:2]))
        else:
            _stardist_fixed_norm(img, he_npz, model, prob_thresh, norm)
    return he_npz


def _stardist_fixed_norm(img, npz_path, model, prob_thresh, norm, nms_thresh=None):
    """bin2cell.stardist with SLIDE-WIDE percentile normalisation (mi, ma) instead of per-image
    percentiles, so that tiles of one slide are segmented identically (whole-slide tiling)."""
    import scipy.sparse
    from stardist.models import StarDist2D

    x = img[..., 0].astype(np.float32) if model == "2D_versatile_fluo" else img.astype(np.float32)
    mi, ma = norm
    x = (x - mi) / (ma - mi + 1e-20)
    sd = StarDist2D.from_pretrained(model)
    kw = dict(prob_thresh=prob_thresh)
    if nms_thresh is not None:
        kw["nms_thresh"] = nms_thresh
    labels, _ = sd.predict_instances_big(x, axes="YX" if x.ndim == 2 else "YXC", block_size=_block_size(x.shape[:2]),
                                         min_overlap=128, context=128, **kw)
    scipy.sparse.save_npz(npz_path, scipy.sparse.csr_matrix(labels))
    print(f"Found {len(np.unique(labels)) - 1} objects (slide-wide normalisation)")


def scaled_he_crop(adata, mpp=0.5, buffer=150, save_path=None, spatial_cropped_key=SPATIAL_CROPPED):
    """Drop-in for ``bin2cell.scaled_he_image(crop=True)`` that reads ONLY the needed
    region of the (tiled) source image.  bin2cell loads the whole image with
    cv2.imread, which for the 11 GB CRC BTF needs >15 GB RAM.  Same crop box,
    same INTER_AREA resize, same obsm/uns keys, so all downstream bin2cell calls
    (insert_labels, view_labels ...) behave exactly as after scaled_he_image."""
    import bin2cell as b2c
    import cv2

    from .io import read_image_region

    lib = list(adata.uns["spatial"].keys())[0]
    left, upper, right, lower = (int(v) for v in b2c.get_crop(adata, basis="spatial", spatial_key="spatial",
                                                                mpp=None, buffer=buffer))
    imgmeta = adata.uns.get("hdbench_image", {})
    if imgmeta.get("type", "he") == "if":
        # immunofluorescence: nuclei from the DAPI channel, replicated to 3 channels so that every
        # downstream consumer (StarDist fluo model via bin2cell gray loading, overlays) works unchanged
        img, (H, W) = read_image_region(adata.uns["spatial"][lib]["metadata"]["source_image_path"],
                                        upper, lower, left, right, channels=imgmeta.get("nuclear_channel", 0),
                                        scale=adata.uns.get("hdbench_norm", {}).get("if_scale"))
        img = np.repeat(img[..., :1], 3, axis=2)
    else:
        img, (H, W) = read_image_region(adata.uns["spatial"][lib]["metadata"]["source_image_path"],
                                        upper, lower, left, right)
    xy = np.asarray(adata.obsm["spatial"], float)
    if xy[:, 0].max() > W or xy[:, 1].max() > H:
        raise ValueError(f"spatial coordinates exceed source image ({H}x{W}); wrong image?")
    adata.obsm[spatial_cropped_key] = adata.obsm["spatial"].copy()
    adata.obsm[spatial_cropped_key][:, 0] -= left
    adata.obsm[spatial_cropped_key][:, 1] -= upper
    scalef = b2c.mpp_to_scalef(adata, mpp=mpp)
    dim = (np.array(img.shape[:2]) * scalef).astype(int)[::-1]
    img = cv2.resize(img, dim, interpolation=cv2.INTER_AREA)
    key = f"{mpp}_mpp_{buffer}_buffer"
    adata.uns["spatial"][lib]["images"][key] = img
    adata.uns["spatial"][lib]["scalefactors"][f"tissue_{key}_scalef"] = scalef
    adata.uns.setdefault("hdbench_crop", {})["he_crop_box_fullres"] = [left, upper, right, lower]
    if save_path is not None:
        cv2.imwrite(str(save_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return img


def _run_destripe(adata, adjust: bool):
    import bin2cell as b2c

    try:
        b2c.destripe(adata, adjust_counts=adjust)
    except TypeError:  # older bin2cell without the flag
        if not adjust:
            warnings.warn("bin2cell.destripe has no `adjust_counts`; counts WILL be rescaled.")
        b2c.destripe(adata)


def _gex_labels_windowed(adata, gex_img, gex_npz, mpp, sigma, prob, nms, reuse):
    """bin2cell's GEX-image StarDist on a window-sized canvas.

    b2c.grid_image draws on the full 3350x3350 array frame even for a 600x600 crop, so
    StarDist then tiles ~16 mostly empty 4096 px blocks (~5 min). Here the array
    coordinates of a light copy are shifted to the window origin and the array maxima set
    to the window extent; bin2cell's own grid_image / stardist / insert_labels(basis='array')
    then run unchanged on a ~2400 px image. Labels are just ids, so they are identical in use."""
    import anndata as ad
    import bin2cell as b2c
    import cv2

    r, c = adata.obs["array_row"].to_numpy(), adata.obs["array_col"].to_numpy()
    g = ad.AnnData(obs=pd.DataFrame({"array_row": r - r.min(), "array_col": c - c.min(),
                                     "n_counts_adjusted": adata.obs["n_counts_adjusted"].to_numpy()},
                                    index=adata.obs_names))
    g.obsm["spatial"] = np.asarray(adata.obsm["spatial"])
    b2c.check_array_coordinates(g, row_max=int(r.max() - r.min()), col_max=int(c.max() - c.min()))
    b2c.grid_image(g, "n_counts_adjusted", mpp=mpp, sigma=sigma, save_path=str(gex_img))
    if not (reuse and gex_npz.exists()):
        gshape = cv2.imread(str(gex_img), cv2.IMREAD_GRAYSCALE).shape
        b2c.stardist(image_path=str(gex_img), labels_npz_path=str(gex_npz), stardist_model="2D_versatile_fluo",
                     prob_thresh=prob, nms_thresh=nms, block_size=_block_size(gshape))
    b2c.insert_labels(g, labels_npz_path=str(gex_npz), basis="array", mpp=mpp, labels_key="labels_gex")
    return g.obs["labels_gex"].to_numpy()


def _run_bin2cell(adata, wd, ld, mpp, prob, model, reuse, destripe, use_gex, gex_prob, gex_nms, sigma,
                  algorithm, max_bin_distance, volume_ratio):
    import bin2cell as b2c

    he_npz = _prepare_he_labels(adata, ld, mpp, prob, model, reuse)
    _run_destripe(adata, adjust=destripe)
    b2c.insert_labels(adata, labels_npz_path=str(he_npz), basis="spatial", spatial_key=SPATIAL_CROPPED,
                      mpp=mpp, labels_key="labels_he")
    kw = dict(labels_key="labels_he", expanded_labels_key="labels_he_expanded")
    if algorithm == "max_bin_distance":
        b2c.expand_labels(adata, max_bin_distance=max_bin_distance, **kw)
    else:
        b2c.expand_labels(adata, algorithm="volume_ratio", volume_ratio=volume_ratio, **kw)
    labels_key = "labels_he_expanded"
    if use_gex:
        gex_img, gex_npz = ld / "gex.tiff", ld / "gex.npz"
        adata.obs["labels_gex"] = _gex_labels_windowed(adata, gex_img, gex_npz, mpp, sigma, gex_prob, gex_nms, reuse)
        b2c.salvage_secondary_labels(adata, primary_label="labels_he_expanded", secondary_label="labels_gex",
                                     labels_key="labels_joint")
        labels_key = "labels_joint"
    cells = b2c.bin_to_cell(adata, labels_key=labels_key, spatial_keys=["spatial", SPATIAL_CROPPED])
    adata.obs[[labels_key]].to_parquet(wd / "bin_labels_bin2cell.parquet")   # bin -> cell id, for later mapping
    if "bin_count" in cells.obs:
        cells.obs["n_bins"] = cells.obs["bin_count"].astype(float)
    return cells


# ----------------------------------------------------------------------------
# ENACT-style native assignment
# ----------------------------------------------------------------------------
def b2c_label_sampler(npz_path, mpp, spatial_key=SPATIAL_CROPPED):
    """Sampler that delegates coordinate->pixel conversion to bin2cell itself
    (so scale factors/offsets are guaranteed identical to the bin2cell arm)."""
    import bin2cell as b2c

    def _s(adata, xy):
        adata.obsm["_hdb_xy"] = np.asarray(xy)
        b2c.insert_labels(adata, labels_npz_path=str(npz_path), basis="spatial", spatial_key="_hdb_xy",
                          mpp=mpp, labels_key="_hdb_lab")
        out = pd.to_numeric(adata.obs["_hdb_lab"], errors="coerce").fillna(0).to_numpy().astype(np.int64)
        return out

    return _s


def _expand_npz(npz_in, npz_out, distance_px):
    """Grow StarDist labels by `distance_px` (no overlaps; nearest label wins)."""
    from scipy import sparse
    from skimage.segmentation import expand_labels

    lab = sparse.load_npz(npz_in)
    lab = lab.toarray() if sparse.issparse(lab) else np.asarray(lab)
    sparse.save_npz(npz_out, sparse.csr_matrix(expand_labels(lab, distance=distance_px)))
    return npz_out


def _run_enact_native(adata, wd, ld, mpp, prob, model, reuse, destripe, assignment, expand_um, n_sub, n_clusters,
                      n_hvg, seed):
    import bin2cell as b2c

    he_npz = _prepare_he_labels(adata, ld, mpp, prob, model, reuse)
    layer = None
    if destripe:
        _run_destripe(adata, adjust=True)
        adata.layers["destriped"] = adata.X.copy()      # get_counts() would otherwise prefer raw layers['counts']
        layer = "destriped"
    if expand_um > 0:
        he_npz = _expand_npz(he_npz, ld / f"he_expanded_{expand_um:g}um.npz", expand_um / mpp)
    sampler = b2c_label_sampler(he_npz, mpp)
    samples = A.sample_bins(adata, sampler, n_sub=n_sub, spatial_key=SPATIAL_CROPPED)

    # sanity: centre sample must equal bin2cell's own centroid lookup
    if n_sub % 2 == 1:
        b2c.insert_labels(adata, labels_npz_path=str(he_npz), basis="spatial", spatial_key=SPATIAL_CROPPED,
                          mpp=mpp, labels_key="_hdb_ref")
        ref = pd.to_numeric(adata.obs["_hdb_ref"], errors="coerce").fillna(0).to_numpy().astype(np.int64)
        centre = samples[:, (n_sub * n_sub) // 2]
        agree = float((centre == ref).mean())
        print(f"[hdbench] ENACT centre sample == bin2cell insert_labels for {agree:.4%} of bins")
        if agree < 0.999:
            raise RuntimeError(f"label sampling disagrees with bin2cell for {1 - agree:.2%} of bins")
    else:
        agree = None

    cells = cells_from_samples(adata, samples, assignment, n_clusters, n_hvg, seed, layer=layer)
    cells.uns["enact_info"]["centre_vs_b2c_agreement"] = agree if agree is not None else -1.0
    adata.obsm.pop("_hdb_xy", None)
    adata.obs.drop(columns=[c for c in ("_hdb_lab", "_hdb_ref") if c in adata.obs], inplace=True)
    return cells


def cells_from_samples(adata, samples, assignment="weighted_by_area", n_clusters=4, n_hvg=1000, seed=0, layer=None):
    """Bin label samples (n_bins x n_sub^2) -> cell AnnData.  Array-level core is
    :func:`hdbench.assign.assign_bins_to_cells`; this adds obs/obsm bookkeeping."""
    import anndata as ad

    ov, ids = A.overlap_from_samples(samples)
    counts, info = A.assign_bins_to_cells(get_counts(adata, layer), ov, method=assignment, n_clusters=n_clusters,
                                          n_hvg=n_hvg, seed=seed)
    area = np.maximum(info["area_bins"], 1e-9)
    obs = pd.DataFrame({"n_bins": info["area_bins"], "n_unique_bins": info["n_unique_bins_per_cell"],
                        "label_id": ids}, index=[f"cell_{i}" for i in ids])
    cells = ad.AnnData(X=counts, obs=obs, var=adata.var.copy())
    for key in ("spatial", SPATIAL_CROPPED):
        if key in adata.obsm:
            cells.obsm[key] = (ov.T @ np.asarray(adata.obsm[key], float)[:, :2]) / area[:, None]
    cells.uns["enact_info"] = {k: v for k, v in info.items() if np.isscalar(v)}
    return cells


# ----------------------------------------------------------------------------
# official ENACT (cross-validation of the native re-implementation)
# ----------------------------------------------------------------------------
def run_enact_official(workdir, wsi_path, visiumhd_h5_path, tissue_positions_path, assignment="weighted_by_area",
                       n_clusters=4, analysis_name="enact_run", **extra):
    """Run the official `enact-SO` pipeline (segmentation + bin-to-cell, no annotation).

    UNVERIFIED wrapper: argument names follow the enact-SO README (v0.2.x). It
    returns the cache directory; its output layout (per-chunk files) was not
    inspected here - look at one run and write the parser, then compare with
    :func:`segment_cells` (method='enact') on the same cropped region.
    """
    from enact.pipeline import ENACT

    cfg = dict(cache_dir=str(Path(workdir) / "enact_cache"), wsi_path=str(wsi_path),
               visiumhd_h5_path=str(visiumhd_h5_path), tissue_positions_path=str(tissue_positions_path),
               analysis_name=analysis_name, bin_to_cell_method=assignment, n_clusters=n_clusters,
               cell_type_annotation=False, **extra)
    ENACT(configs_dict=cfg).run_enact()
    return cfg["cache_dir"]
