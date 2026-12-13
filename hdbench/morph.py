"""Cheap H&E appearance features per unit (cell / metaspot), vectorised with cv2.blur."""
from __future__ import annotations

import numpy as np


def _pick_image(adata, lib, source):
    """-> (uint8 RGB image, pixels-per-fullres-pixel scale, (x0, y0) full-res offset)."""
    sp_ = adata.uns["spatial"][lib]
    crop = adata.uns.get("hdbench_crop", {}).get("he_crop_box_fullres")
    mpp_keys = [k for k in sp_["images"] if k.endswith("_mpp_150_buffer")]
    if source in ("auto", "crop") and crop is not None and mpp_keys:
        k = mpp_keys[0]
        return sp_["images"][k], sp_["scalefactors"][f"tissue_{k}_scalef"], (crop[0], crop[1])
    if source == "crop":
        raise KeyError("no cropped H&E in uns - run hdbench.segment.scaled_he_crop on the bins first")
    return sp_["images"]["hires"], sp_["scalefactors"]["tissue_hires_scalef"], (0.0, 0.0)


def add_morphology_features(adata, window_um: float = 10.0, mode: str = "rgb_std", out_key: str = "pixel_feat",
                            library: str | None = None, xy_order: str = "xy", source: str = "auto"):
    """Mean RGB (+ local grey-level std) in a square window around each unit.

    source: "auto" uses the 0.5 mpp H&E crop that segment_cells / scaled_he_crop store in
    uns (exact, ~0.5 um/px) when present, else the Space Ranger *hires* image
    (~3.4 um/px on the CRC slide, so a 10 um window is only ~3 px). "hires" forces the latter.
    Window size is given in microns and converted with `uns['hdbench']['px_per_um_fullres']`
    (set by segment_cells) or scalefactors['microns_per_pixel'].
    """
    import cv2

    lib = library or next(iter(adata.uns["spatial"]))
    sp_ = adata.uns["spatial"][lib]
    img, scalef, (ox, oy) = _pick_image(adata, lib, source)
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = np.clip(img * (255.0 if img.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    img = np.ascontiguousarray(img[..., :3])
    px_um = adata.uns.get("hdbench", {}).get("px_per_um_fullres")
    if px_um is None:
        mpp = sp_["scalefactors"].get("microns_per_pixel")
        if mpp is None:
            raise ValueError("Need uns['hdbench']['px_per_um_fullres'] or scalefactors['microns_per_pixel'].")
        px_um = 1.0 / mpp
    win = max(3, int(round(window_um * px_um * scalef)))
    mean = cv2.blur(img, (win, win)).astype(np.float32)
    xy = np.asarray(adata.obsm["spatial"], float)[:, :2]
    if xy_order != "xy":
        xy = xy[:, ::-1]
    col = (xy[:, 0] - ox) * scalef
    row = (xy[:, 1] - oy) * scalef
    col = np.clip(np.rint(col).astype(int), 0, img.shape[1] - 1)
    row = np.clip(np.rint(row).astype(int), 0, img.shape[0] - 1)
    feats = mean[row, col]
    if mode == "rgb_std":
        g = img.astype(np.float32).mean(axis=2)
        var = cv2.blur(g * g, (win, win)) - cv2.blur(g, (win, win)) ** 2
        feats = np.column_stack([feats, np.sqrt(np.maximum(var[row, col], 0))])
    elif mode != "rgb":
        raise ValueError("mode must be 'rgb' or 'rgb_std'")
    adata.obsm[out_key] = feats.astype(np.float32)
    adata.uns.setdefault("hdbench", {})["morph_source"] = "crop" if (ox or oy) else "hires"
    return adata
