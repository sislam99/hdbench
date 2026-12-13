"""Loading Visium HD (Space Ranger) data and cheap region cropping."""
from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np


def find_image(data_path: str, patterns=("*.btf", "*.tif", "*.tiff")) -> str:
    """Full-resolution microscope image next to the Space Ranger outputs."""
    hits = []
    for p in ([patterns] if isinstance(patterns, str) else patterns):
        hits += sorted(glob.glob(os.path.join(data_path, p)))
    if not hits:
        raise FileNotFoundError(f"No image matching {patterns} in {data_path}")
    if len(hits) > 1:
        print(f"[hdbench] several images found, using {hits[0]}")
    return hits[0]


def read_visium_hd(data_path: str, resolution: str = "square_002um", image: str | None = None,
                   image_patterns=("*.btf", "*.tif", "*.tiff")):
    """Read the 2 um bins with bin2cell's loader (keeps array_row/col + image info).

    Expected layout (10x download):
        data_path/binned_outputs/square_002um/{filtered_feature_bc_matrix.h5, spatial/}
        data_path/spatial/            (top level, hires/lowres + scalefactors)
        data_path/<microscope image>.btf|.tif
    """
    import bin2cell as b2c

    binned = Path(data_path) / "binned_outputs" / resolution
    spatial = Path(data_path) / "spatial"
    if not binned.is_dir():
        raise FileNotFoundError(binned)
    if not spatial.is_dir():
        raise FileNotFoundError(spatial)
    image = image or find_image(data_path, image_patterns)
    adata = b2c.read_visium(str(binned), source_image_path=image, spaceranger_image_path=str(spatial))
    adata.var_names_make_unique()
    adata.layers["counts"] = adata.X.copy()
    return adata


def crop_bins(adata, rows: tuple[int, int] | None = None, cols: tuple[int, int] | None = None):
    """Keep bins inside an array_row/array_col window.

    Do this BEFORE `segment_cells`: bin2cell crops the H&E to the extent of the
    bins present, so a 600x600-bin window (~1.2 mm square) runs StarDist in
    minutes instead of hours -> ideal for developing/debugging the pipeline.
    """
    m = np.ones(adata.n_obs, dtype=bool)
    if rows is not None:
        m &= (adata.obs["array_row"].to_numpy() >= rows[0]) & (adata.obs["array_row"].to_numpy() < rows[1])
    if cols is not None:
        m &= (adata.obs["array_col"].to_numpy() >= cols[0]) & (adata.obs["array_col"].to_numpy() < cols[1])
    return adata[m].copy()


# ----------------------------------------------------------------------------
# memory-light windowed reader (laptop friendly)
# ----------------------------------------------------------------------------
def read_visium_hd_window(data_path: str, rows: tuple[int, int], cols: tuple[int, int],
                          resolution: str = "square_002um", image: str | None = None,
                          image_patterns=("*.btf", "*.tif", "*.tiff"), in_tissue_only: bool = True):
    """Read only the bins inside an array_row/array_col window, without loading the
    whole matrix (the CRC 2 um matrix is 8.2 M bins x 18 k genes) into memory.

    Returns the same AnnData layout as :func:`read_visium_hd` (bin2cell conventions:
    obsm['spatial'] = full-res [x(col), y(row)] px, obs array_row/array_col,
    uns['spatial'][lib] with hires/lowres images, scalefactors and
    metadata['source_image_path']).  Pair it with segment_cells: hdbench reads only
    the needed H&E region from the (tiled) BTF, so the 11 GB image is never loaded.
    """
    import json

    import anndata as ad
    import h5py
    import pandas as pd
    import scipy.sparse as sp
    from matplotlib.image import imread

    binned = Path(data_path) / "binned_outputs" / resolution
    h5 = binned / "filtered_feature_bc_matrix.h5"
    sp_dir = binned / "spatial"
    top_sp = Path(data_path) / "spatial"
    image = image or find_image(data_path, image_patterns)

    tpos = pd.read_parquet(sp_dir / "tissue_positions.parquet")
    m = (tpos["array_row"].between(rows[0], rows[1] - 1) & tpos["array_col"].between(cols[0], cols[1] - 1))
    if in_tissue_only:
        m &= tpos["in_tissue"] == 1
    tpos = tpos[m].set_index("barcode")

    with h5py.File(h5, "r") as f:
        g = f["matrix"]
        bcs = pd.Index(g["barcodes"][:].astype(str))
        idx = np.sort(bcs.get_indexer(tpos.index))
        idx = idx[idx >= 0]
        indptr = g["indptr"][:]
        # barcodes in the h5 are not ordered by array position, so wanted columns are
        # scattered: stream data/indices once in large blocks and pick wanted entries
        starts, lens = indptr[idx], indptr[idx + 1] - indptr[idx]
        pos = np.repeat(starts - np.cumsum(np.r_[0, lens[:-1]]), lens) + np.arange(lens.sum())
        data = np.empty(len(pos), np.float32)
        indices = np.empty(len(pos), np.int32)
        nnz, block = g["data"].shape[0], 16_000_000
        for b0 in range(0, nnz, block):
            b1 = min(b0 + block, nnz)
            lo, hi = np.searchsorted(pos, [b0, b1])
            if hi > lo:
                data[lo:hi] = g["data"][b0:b1][pos[lo:hi] - b0]
                indices[lo:hi] = g["indices"][b0:b1][pos[lo:hi] - b0]
        ptr = np.r_[0, np.cumsum(lens)]
        n_genes = int(g["shape"][0])
        X = sp.csr_matrix((data, indices, ptr),
                          shape=(len(idx), n_genes))
        feat = g["features"]
        var = pd.DataFrame({"gene_ids": feat["id"][:].astype(str),
                            "feature_types": feat["feature_type"][:].astype(str),
                            "genome": feat["genome"][:].astype(str)},
                           index=feat["name"][:].astype(str))
        lib = str(f.attrs["library_ids"][0], "utf-8") if "library_ids" in f.attrs else "visium_hd"
        attrs = {k: (str(f.attrs[k], "utf-8") if isinstance(f.attrs[k], bytes) else f.attrs[k])
                 for k in ("chemistry_description", "software_version") if k in f.attrs}
    obs_names = bcs[idx]
    p = tpos.loc[obs_names]
    adata = ad.AnnData(X=X, obs=pd.DataFrame({"in_tissue": p["in_tissue"].to_numpy(),
                                              "array_row": p["array_row"].to_numpy(),
                                              "array_col": p["array_col"].to_numpy()}, index=obs_names),
                       var=var)
    adata.obsm["spatial"] = p[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy()
    imgdir = top_sp if (top_sp / "tissue_hires_image.png").exists() else sp_dir
    adata.uns["spatial"] = {lib: {
        "images": {r: _to_uint8(imread(str(imgdir / f"tissue_{r}_image.png"))) for r in ("hires", "lowres")},
        "scalefactors": json.loads((sp_dir / "scalefactors_json.json").read_text()),
        "metadata": {**attrs, "source_image_path": str(Path(image).resolve())},
    }}
    adata.var_names_make_unique()
    adata.layers["counts"] = adata.X.copy()
    return adata


def read_image_region(image_path: str, y0: int, y1: int, x0: int, x1: int, channels=None, raw: bool = False,
                      scale=None):
    """Region [y0:y1, x0:x1] of a (Big)TIFF without loading the whole image.

    Brightfield (YXS/YX): returns RGB uint8 (H, W, 3).  Multichannel IF (CYX / YXC with C > 3, or
    `channels` given): returns the selected channels as (H, W, n) in the native dtype when raw=True,
    else each channel percentile-scaled to uint8.  Also returns the full-image (H, W)."""
    import tifffile
    import zarr

    with tifffile.TiffFile(image_path) as t:
        ser = t.series[0]
        axes = ser.axes.upper()
        z = zarr.open(ser.aszarr(level=0), mode="r")
        iy, ix = axes.index("Y"), axes.index("X")
        H, W = ser.shape[iy], ser.shape[ix]
        sl = [slice(None)] * len(axes)
        sl[iy] = slice(max(y0, 0), min(y1, H)); sl[ix] = slice(max(x0, 0), min(x1, W))
        cax = next((axes.index(a) for a in ("C", "S", "I") if a in axes), None)
        if cax is not None and channels is not None:
            sl[cax] = list(channels) if not isinstance(channels, int) else [channels]
        reg = np.asarray(z[tuple(sl)])
        keep = [a for a in axes if a in ("Y", "X", "C", "S", "I")]
        if cax is not None:                                   # move channel axis last
            reg = np.moveaxis(reg, keep.index(axes[cax]), -1)
    if reg.ndim == 2:
        reg = reg[..., None]
    if channels is None and reg.shape[-1] in (3, 4) and reg.dtype == np.uint8:
        return np.ascontiguousarray(reg[..., :3]), (H, W)
    if channels is None and reg.shape[-1] == 1:
        return np.repeat(_scale_u8(reg), 3, axis=2), (H, W)
    if scale is not None and not raw:                      # fixed (lo, hi) intensities, e.g. slide-wide
        lo_, hi_ = scale
        return np.clip((reg.astype(np.float32) - lo_) / max(hi_ - lo_, 1e-6) * 255, 0, 255).astype(np.uint8), (H, W)
    return (reg if raw else _scale_u8(reg)), (H, W)


def image_overview(image_path, channel=None, step=16):
    """Strided overview (every `step`-th pixel) of a tiled (Big)TIFF, for slide-wide statistics."""
    import tifffile
    import zarr

    with tifffile.TiffFile(image_path) as t:
        ser = t.series[0]; axes = ser.axes.upper(); z = zarr.open(ser.aszarr(level=0), mode="r")
        sl = [slice(None)] * len(axes)
        sl[axes.index("Y")] = slice(None, None, step); sl[axes.index("X")] = slice(None, None, step)
        cax = next((axes.index(a) for a in ("C", "S", "I") if a in axes), None)
        if cax is not None and channel is not None:
            sl[cax] = channel
        return np.asarray(z[tuple(sl)])


def _scale_u8(reg, lo=1.0, hi=99.8):
    out = np.empty(reg.shape, np.uint8)
    for c in range(reg.shape[-1]):
        x = reg[..., c].astype(np.float32)
        a, b = np.percentile(x, [lo, hi])
        out[..., c] = np.clip((x - a) / max(b - a, 1e-6) * 255, 0, 255).astype(np.uint8)
    return out


def _to_uint8(img):
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = np.clip(img * (255.0 if img.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    return img[..., :3]


def slim_uns(adata):
    """Copy of `adata` without the (large) images in uns['spatial'] - for writing h5ad."""
    out = adata.copy()
    if "spatial" in out.uns:
        out.uns["spatial"] = {lib: {k: v for k, v in d.items() if k != "images"} for lib, d in out.uns["spatial"].items()}
    return out
