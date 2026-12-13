"""Draw 8 um bin values as a raster image on the true Visium HD grid (no dot thinning, no moire)."""
import numpy as np
import pandas as pd


def snap_to_grid(df, rows, cols, x, y, pitch_px):
    """Replace x/y by exact grid positions (pitch_px apart), oriented like the full-res image (x right, y down)."""
    rows = np.asarray(rows).astype(np.int64); cols = np.asarray(cols).astype(np.int64)
    fr = np.corrcoef(rows, y)[0, 1] < 0; fc = np.corrcoef(cols, x)[0, 1] < 0
    R = -rows if fr else rows; C = -cols if fc else cols
    df = df.copy(); df["x"] = (C - C.min()) * pitch_px; df["y"] = (R - R.min()) * pitch_px
    return df


def imshow_bins(ax, x, y, values, pitch_px, **kw):
    """values: 1-D numeric (uses cmap/vmin/vmax) or (n, 4) RGBA."""
    x = np.asarray(x); y = np.asarray(y)
    ci = np.rint((x - x.min()) / pitch_px).astype(int); ri = np.rint((y - y.min()) / pitch_px).astype(int)
    v = np.asarray(values)
    if v.ndim == 2:
        img = np.zeros((ri.max() + 1, ci.max() + 1, 4)); img[ri, ci] = v
    else:
        img = np.full((ri.max() + 1, ci.max() + 1), np.nan); img[ri, ci] = v
    h = pitch_px / 2
    return ax.imshow(img, extent=[x.min() - h, x.max() + h, y.max() + h, y.min() - h], interpolation="nearest", **kw)


def bin_rc(index):
    rc = pd.Index(index).str.extract(r"s_008um_(\d+)_(\d+)").astype(int)
    return rc[0].to_numpy(), rc[1].to_numpy()
