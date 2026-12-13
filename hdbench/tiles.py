"""Whole-slide runs in tiles (laptop friendly) with overlap-and-keep-core stitching.

    python -m hdbench tiles configs/crc_wholeslide.yaml            # all tiles, resumable
    python -m hdbench tiles configs/crc_wholeslide.yaml --tile 3   # one tile (e.g. a SLURM array task)
    python -m hdbench stitch configs/crc_wholeslide.yaml           # merge tiles -> slide-level heads

Each tile = core window + `overlap` bins on every side.  Cells are segmented on the padded tile
(so nuclei on the core border are complete) and a cell is KEPT only if its centroid falls in the
core, so every cell is owned by exactly one tile.  Metaspots are built per tile on the kept cells
(walktrap is O(n^2); per-tile graphs keep it tractable), TF activity is per unit, and spatial
domains / ligand-receptor are computed once on the stitched slide.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd


def tile_grid(row_range, col_range, tile: int = 600, overlap: int = 40):
    """-> list of dicts(core=(r0,r1,c0,c1), padded=(...)) in 2 um array units."""
    out = []
    for r0 in range(row_range[0], row_range[1], tile):
        for c0 in range(col_range[0], col_range[1], tile):
            r1, c1 = min(r0 + tile, row_range[1]), min(c0 + tile, col_range[1])
            out.append(dict(core=(r0, r1, c0, c1),
                            padded=(max(r0 - overlap, row_range[0]), min(r1 + overlap, row_range[1]),
                                    max(c0 - overlap, col_range[0]), min(c1 + overlap, col_range[1]))))
    return out


def tissue_tiles(data_path, resolution="square_002um", tile=600, overlap=40, min_tissue=0.05, region=None):
    """Tiles of the capture area (or of `region` = dict(rows=[a,b], cols=[c,d])) with >= `min_tissue` in-tissue bins."""
    pos = pd.read_parquet(Path(data_path) / "binned_outputs" / resolution / "spatial/tissue_positions.parquet",
                          columns=["in_tissue", "array_row", "array_col"])
    t = pos[pos.in_tissue == 1]
    rmax, cmax = int(pos.array_row.max()) + 1, int(pos.array_col.max()) + 1
    H = np.zeros((rmax, cmax), bool); H[t.array_row, t.array_col] = True
    keep = []
    rr = tuple(region["rows"]) if region else (0, rmax)
    cc = tuple(region["cols"]) if region else (0, cmax)
    for g in tile_grid(rr, cc, tile, overlap):
        r0, r1, c0, c1 = g["core"]
        if H[r0:r1, c0:c1].mean() >= min_tissue:
            keep.append(g)
    return keep


def global_norm(cfg: dict) -> dict:
    """Slide-wide image normalisation (cached in <workdir>/global_norm.json) so that every tile is
    segmented with identical StarDist input scaling."""
    import json

    from skimage.filters import threshold_otsu

    from .io import image_overview

    f = Path(cfg["workdir"]) / "global_norm.json"
    if f.exists():
        return json.loads(f.read_text())
    d = cfg["data"]
    step = 16
    mpp_full = json.loads((Path(d["path"]) / "binned_outputs/square_002um/spatial/scalefactors_json.json").read_text())["microns_per_pixel"]
    blk = max(8, int(cfg.get("tiles", {}).get("size", 600) * 2 / mpp_full / step))   # one tile in overview pixels

    def blockwise(img2d, tissue, lo_q, hi_q):
        """median over tissue-rich tile-sized blocks of each block's own (lo_q, hi_q) percentiles -
        i.e. the normalisation a typical tile would get on its own, but fixed for the whole slide."""
        los, his = [], []
        for y in range(0, img2d.shape[0] - blk + 1, blk):
            for x in range(0, img2d.shape[1] - blk + 1, blk):
                if tissue[y:y + blk, x:x + blk].mean() > 0.5:
                    b_ = img2d[y:y + blk, x:x + blk]
                    los.append(np.percentile(b_, lo_q)); his.append(np.percentile(b_, hi_q))
        return float(np.median(los)), float(np.median(his))

    if d.get("image_type", "he") == "if":
        ov = image_overview(d["image"], channel=int(d.get("nuclear_channel", 0)), step=step).astype(np.float32)
        tissue = np.log1p(ov) > threshold_otsu(np.log1p(ov))
        lo, hi = blockwise(ov, tissue, 1, 99.8)
        u8 = np.clip((ov - lo) / (hi - lo) * 255, 0, 255)
        out = {"if_scale": [lo, hi], "stardist": list(blockwise(u8, tissue, 3, 99.8))}
    else:
        ov = image_overview(d["image"], step=step).astype(np.float32)
        tissue = ov.mean(axis=2) < 220
        # bin2cell computes percentiles over all RGB values of the crop
        flat = ov.reshape(ov.shape[0], -1)
        los, his = [], []
        for y in range(0, ov.shape[0] - blk + 1, blk):
            for x in range(0, ov.shape[1] - blk + 1, blk):
                if tissue[y:y + blk, x:x + blk].mean() > 0.5:
                    b_ = ov[y:y + blk, x:x + blk]
                    los.append(np.percentile(b_, 3)); his.append(np.percentile(b_, 99.8))
        out = {"stardist": [float(np.median(los)), float(np.median(his))]}
    f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(out))
    return out


def _write_slim(a, path):
    """Lossless-for-analysis slim h5ad: counts kept once (X), embeddings dropped, TF scores float16, gzip."""
    from .io import slim_uns

    b = slim_uns(a)
    b.layers.pop("counts", None)
    for k in [k for k in b.obsm if k.startswith("X_")]:
        b.obsm.pop(k)
    if "tf_ulm" in b.obsm:
        b.obsm["tf_ulm"] = np.asarray(b.obsm["tf_ulm"], dtype=np.float16)
    b.write_h5ad(path, compression="gzip")


def _core_mask(cells, core):
    """Keep cells whose (array) centroid lies in the core window."""
    r0, r1, c0, c1 = core
    if "array_row" in cells.obs and cells.obs["array_row"].notna().all():
        r = cells.obs["array_row"].to_numpy(float); c = cells.obs["array_col"].to_numpy(float)
    else:
        raise KeyError("cells need obs array_row/array_col (mean of their bins)")
    return (r >= r0) & (r < r1) & (c >= c0) & (c < c1)


def run_tile(cfg: dict, i: int):
    import anndata as ad

    from . import add_morphology_features, infer_tf_activity, make_metaspots, segment_cells
    from .io import read_visium_hd_window, slim_uns
    from .segment import scaled_he_crop

    d = cfg["data"]; T = cfg["tiles"]
    tiles = tissue_tiles(d["path"], d.get("resolution", "square_002um"), T.get("size", 600), T.get("overlap", 40),
                         T.get("min_tissue", 0.05), T.get("region"))
    g = tiles[i]
    td = Path(cfg["workdir"]) / "tiles" / f"tile_{i:03d}"
    done = td / "DONE"
    if done.exists():
        print(f"[tile {i}] already done"); return
    td.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r0, r1, c0, c1 = g["padded"]
    bins = read_visium_hd_window(d["path"], (r0, r1), (c0, c1), d.get("resolution", "square_002um"), d.get("image"))
    if d.get("downsample"):            # binomial thinning of UMIs (depth experiment); image and nuclei unchanged
        frac = float(d["downsample"]); rs = np.random.default_rng(int(cfg.get("seed", 0)) * 1000 + i)
        X = bins.X.tocsr().copy(); X.data = rs.binomial(X.data.astype(np.int64), frac).astype(X.dtype); X.eliminate_zeros()
        bins.X = X; bins.layers["counts"] = X.copy()
        print(f"[tile {i}] downsampled UMIs to {frac:.2f}: {int(X.sum())} counts", flush=True)
    if d.get("image_type", "he") == "if":
        bins.uns["hdbench_image"] = {"type": "if", "nuclear_channel": int(d.get("nuclear_channel", 0))}
    bins.uns["hdbench_norm"] = global_norm(cfg)
    seg_defaults = cfg.get("segmentation_defaults", {})
    scaled_he_crop(bins, mpp=seg_defaults.get("mpp", 0.5))
    ms_cfg, tf_cfg = cfg.get("metaspot", {}), cfg.get("tf", {})
    for arm in cfg["segmentation_arms"]:
        arm = dict(arm); name = arm.pop("name")
        cells = segment_cells(bins.copy(), workdir=str(td / name / "work"), label_dir=str(td / "_labels"),
                              **{**seg_defaults, **arm})
        if "array_row" not in cells.obs or cells.obs["array_row"].isna().any():
            # ENACT/grid units: centroid in array coords from the bin affine fit
            from .assign import fit_bin_affine
            B = fit_bin_affine(bins.obs.array_col.to_numpy(), bins.obs.array_row.to_numpy(), bins.obsm["spatial"])
            xy1 = np.column_stack([np.asarray(cells.obsm["spatial"])[:, :2] - B[2], ])
            colrow = np.linalg.solve(B[:2].T, xy1.T).T
            cells.obs["array_col"], cells.obs["array_row"] = colrow[:, 0], colrow[:, 1]
        cells = cells[_core_mask(cells, g["core"])].copy()
        cells.obs_names = [f"t{i:03d}_{n}" for n in cells.obs_names]
        if "morph" in ms_cfg.get("methods", []):
            add_morphology_features(cells, window_um=ms_cfg.get("morph_window_um", 10.0))
        (td / name).mkdir(exist_ok=True)
        for method in ms_cfg.get("methods", []):
            for gamma in ms_cfg.get("gammas", [2]):
                ms = make_metaspots(cells, method=method, gamma=gamma, k=ms_cfg.get("k", 8),
                                    clustering=ms_cfg.get("clustering", "walktrap"), key_added=f"ms_{method}_g{gamma:g}")
                ms.obs_names = [f"t{i:03d}_{n}" for n in ms.obs_names]
                infer_tf_activity(ms, net=tf_cfg.get("net", "collectri"), min_n=tf_cfg.get("min_n", 5))
                _write_slim(ms, td / name / f"{method}_g{gamma:g}.h5ad")
        infer_tf_activity(cells, net=tf_cfg.get("net", "collectri"), min_n=tf_cfg.get("min_n", 5))
        _write_slim(cells, td / name / "units.h5ad")
        for junk in (td / name / "work").glob("*.tiff"):
            junk.unlink()
    for junk in (td / "_labels").glob("*.tiff"):
        junk.unlink()                                         # scaled images are re-derivable; keep only label npz
    done.write_text(f"{time.time() - t0:.0f}s\n")
    print(f"[tile {i}] {len(bins)} bins in {time.time() - t0:.0f}s", flush=True)


def stitch(cfg: dict):
    """Concatenate tiles per (arm, unit set); spatial domains + ligand-receptor on the whole slide."""
    import anndata as ad

    from . import find_domains
    from .lr import infer_lr

    wd = Path(cfg["workdir"]); out = wd / "slide"; out.mkdir(exist_ok=True)
    tdirs = sorted((wd / "tiles").glob("tile_*"))
    missing = [t.name for t in tdirs if not (t / "DONE").exists()]
    if missing:
        raise RuntimeError(f"unfinished tiles: {missing}")
    for arm in cfg["segmentation_arms"]:
        for f in sorted((tdirs[0] / arm["name"]).glob("*.h5ad")):
            parts = [ad.read_h5ad(t / arm["name"] / f.name) for t in tdirs]
            # TF sets differ slightly between tiles (TFs need >= min_n expressed targets): keep the common set
            common = sorted(set.intersection(*[set(p.uns["tf_ulm_names"]) for p in parts]))
            for p in parts:
                idx = pd.Index(p.uns["tf_ulm_names"]).get_indexer(common)
                p.obsm["tf_ulm"] = np.asarray(p.obsm["tf_ulm"])[:, idx]
                p.uns["tf_ulm_names"] = common
            A = ad.concat(parts, join="inner", merge="first", uns_merge="first")
            A.uns["tf_ulm_names"] = common
            dom = cfg.get("domains", {})
            find_domains(A, method=dom.get("method", "leiden"), n_domains=dom.get("n_domains", 8), k=dom.get("k", 15))
            lr = infer_lr(A)
            lr.to_csv(out / f"{arm['name']}__{f.stem}__lr.csv", index=False)
            A.write_h5ad(out / f"{arm['name']}__{f.stem}.h5ad")
            print(f"[stitch] {arm['name']}/{f.stem}: {A.n_obs} units", flush=True)
