"""Spatial permutation test for the epithelial-edge rim (toroidal shifts).

python scripts/permutation_rim.py <maps dir (maps_<label>.parquet)> <out csv> [n_perm=1000]

Statistic (as in epithelial_edge.py): rim contrast = (mean in the 0-40 um band outside the epithelium - mean at
100-220 um) / s.d. over bins at -100..220 um.  Null: the feature map is shifted as a whole (random 2-D offset of at
least 500 um, wrapping around the slide's bin grid) against the fixed epithelial-distance map, which keeps each
map's own spatial autocorrelation but breaks any tie to the edge.  One-sided p = (1 + #null >= observed)/(n + 1).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MD = Path(sys.argv[1]); OUT = Path(sys.argv[2]); NP = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
FEATS = ["IRF1", "SPI1", "NFKB1", "RELA", "SPP1^CD44"]
rng = np.random.default_rng(0); rows = []
for f in sorted(MD.glob("maps_*.parquet")):
    lab = f.stem.replace("maps_", ""); m = pd.read_parquet(f)
    rc = pd.Index(m.index).str.extract(r"s_008um_(\d+)_(\d+)").astype(int).to_numpy()
    R, C = rc[:, 0] - rc[:, 0].min(), rc[:, 1] - rc[:, 1].min(); H, Wd = R.max() + 1, C.max() + 1
    dist = np.full((H, Wd), np.nan); dist[R, C] = m.dist_um.to_numpy()
    rim = (dist > 0) & (dist <= 40); far = (dist >= 100) & (dist <= 220); win = (dist >= -100) & (dist <= 220)
    min_shift = int(500 / 8)
    for s in ["units", "superspot_g2"]:
        for ft in FEATS:
            col = f"{s}__{ft}"
            if col not in m or m[col].isna().all():
                continue
            F = np.full((H, Wd), np.nan); F[R, C] = m[col].to_numpy()

            def contrast(Fm):
                a, b, c = Fm[rim], Fm[far], Fm[win]
                a, b, c = a[np.isfinite(a)], b[np.isfinite(b)], c[np.isfinite(c)]
                return (a.mean() - b.mean()) / c.std() if len(a) > 50 and len(b) > 50 else np.nan
            obs = contrast(F); null = []
            while len(null) < NP:
                dy, dx = rng.integers(0, H), rng.integers(0, Wd)
                if min(dy, H - dy) < min_shift and min(dx, Wd - dx) < min_shift:
                    continue
                v = contrast(np.roll(F, (dy, dx), axis=(0, 1)))
                if np.isfinite(v):
                    null.append(v)
            nl = np.array(null)
            rows.append(dict(sample=lab, set=s, feature=ft, rim_contrast=obs, null_mean=nl.mean(), null_q95=np.quantile(nl, 0.95),
                             z=(obs - nl.mean()) / nl.std(), p_perm=(1 + (nl >= obs).sum()) / (NP + 1)))
            print(lab, s, ft, round(obs, 3), round(rows[-1]["p_perm"], 4), flush=True)
pd.DataFrame(rows).to_csv(OUT, index=False)
