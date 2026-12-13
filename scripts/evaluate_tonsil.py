"""Protein ground truth for the 10x Visium HD tonsil (same-section IF: CD20, CD45, aSMA, DAPI).

python scripts/evaluate_tonsil.py configs/tonsil_windows.yaml  -> <workdir>/eval/metrics.csv, ...

Truth per 8 um reference bin (same grid for every arm):
  * protein class from the bin's mean IF (8 um box): B cell (CD20 high) / aSMA high / other immune
    (CD45 high, CD20 low) / CD45-negative - thresholds = multi-Otsu on bins pooled over windows;
  * IF region (domain truth): follicle / interfollicular / aSMA-high / CD45-negative from the
    smoothed slide-level IF map (overview/region_ds16.npy).
Positive controls: PAX5 (and other B-cell TF) activity vs CD20 protein; CXCL13 -> CXCR5 signalling
enriched in follicles, CCL19/CCL21 -> CCR7 in the interfollicular T zone.
"""
import json
import sys
import time
from pathlib import Path

import anndata as ad
import cv2
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from skimage.filters import threshold_multiotsu
from sklearn.metrics import adjusted_rand_score, homogeneity_score, normalized_mutual_info_score, roc_auc_score

from hdbench import evaluate as E
from hdbench.io import read_image_region
from hdbench.utils import get_counts, log_normalize, spatial_weights

cfg = yaml.safe_load(open(sys.argv[1]))
WD = Path(cfg["workdir"]); OUT = WD / "eval"; OUT.mkdir(exist_ok=True)
D = Path(cfg["data"]["path"]); IMG = cfg["data"]["image"]; CH = cfg["data"]["if_channels"]
ROOT = D.parent
SF = json.load(open(D / "binned_outputs/square_002um/spatial/scalefactors_json.json"))
PX_UM = 1 / SF["microns_per_pixel"]
SEGS = [a["name"] for a in cfg["segmentation_arms"]]
SETS = ["units"] + [f"{m}_g{g}" for g in cfg["metaspot"]["gammas"] for m in cfg["metaspot"]["methods"]]
EXPECTED = {"B cell (CD20+)": ["PAX5", "SPIB", "POU2AF1", "EBF1", "BCL6"],
            "Other immune (CD45+)": ["TCF7", "LEF1", "GATA3", "RUNX3", "TBX21"],
            "aSMA high": ["SRF", "MYOCD", "TEAD1"],
            "CD45-negative": ["TP63", "KLF5", "GRHL2", "ELF3"]}
LR_CONTROLS = {"CXCL13^CXCR5": "Follicle", "CCL19^CCR7": "Interfollicular", "CCL21^CCR7": "Interfollicular"}
REGION = np.load(ROOT / "overview/region_ds16.npy")

pos8 = pd.read_parquet(D / "binned_outputs/square_008um/spatial/tissue_positions.parquet")
pos8 = pos8[pos8.in_tissue == 1]


# ---------------------------------------------------------------- reference bins + protein per window
def window_ref(w):
    r0, r1 = w["rows"][0] // 4, (w["rows"][1] + 3) // 4
    c0, c1 = w["cols"][0] // 4, (w["cols"][1] + 3) // 4
    ref = pos8[pos8.array_row.between(r0, r1 - 1) & pos8.array_col.between(c0, c1 - 1)].copy()
    x, y = ref.pxl_col_in_fullres.to_numpy(), ref.pxl_row_in_fullres.to_numpy()
    pad = int(8 * PX_UM)
    X0, Y0 = int(x.min()) - pad, int(y.min()) - pad
    img, _ = read_image_region(IMG, Y0, int(y.max()) + pad, X0, int(x.max()) + pad,
                               channels=[CH["CD45"], CH["aSMA"], CH["CD20"]], raw=True)
    k = int(round(8 * PX_UM))
    for j, name in enumerate(["CD45", "aSMA", "CD20"]):
        m = cv2.blur(np.log1p(img[..., j].astype(np.float32)), (k, k))
        ref[name] = m[np.clip((y - Y0).astype(int), 0, m.shape[0] - 1), np.clip((x - X0).astype(int), 0, m.shape[1] - 1)]
    ref["region"] = REGION[np.clip((y / 16).astype(int), 0, REGION.shape[0] - 1), np.clip((x / 16).astype(int), 0, REGION.shape[1] - 1)]
    ref.loc[ref.region == "", "region"] = None
    ref = ref.rename(columns={"pxl_col_in_fullres": "x", "pxl_row_in_fullres": "y"}).set_index("barcode")
    return ref


t0 = time.time()
refs = {w: window_ref(v) for w, v in cfg["windows"].items()}
pool = pd.concat(refs.values())
TH = {"CD20": threshold_multiotsu(pool.CD20.to_numpy(), 3)[1], "aSMA": threshold_multiotsu(pool.aSMA.to_numpy(), 3)[1],
      "CD45": threshold_multiotsu(pool.CD45.to_numpy(), 3)[0]}
json.dump({k: float(v) for k, v in TH.items()}, open(OUT / "protein_thresholds.json", "w"))
for w, ref in refs.items():
    cls = np.where(ref.CD20 > TH["CD20"], "B cell (CD20+)",
                   np.where(ref.aSMA > TH["aSMA"], "aSMA high",
                            np.where(ref.CD45 > TH["CD45"], "Other immune (CD45+)", "CD45-negative")))
    ref["pclass"] = cls
    ref.to_parquet(OUT / f"ref_{w}.parquet")
print("reference bins ready", {w: len(r) for w, r in refs.items()}, TH, f"{time.time() - t0:.0f}s", flush=True)


def local_lr(u, pairs):
    from hdbench.lr import local_lr as _l
    return _l(u, pairs).reset_index(drop=True)


rows, auc_rows = [], []
for win, ref in refs.items():
    rxy = ref[["x", "y"]].to_numpy(); P = ref.pclass.to_numpy(dtype=object); R = ref.region.to_numpy(dtype=object)
    block = np.floor(rxy[:, 0] / (100 * PX_UM)).astype(int) * 1000 + np.floor(rxy[:, 1] / (100 * PX_UM)).astype(int)
    rng = np.random.default_rng(0); sub = rng.choice(len(ref), min(6000, len(ref)), replace=False)
    for seg in SEGS:
        units = ad.read_h5ad(WD / win / seg / "units.h5ad")
        uidx, unear = E.nearest_unit(np.asarray(units.obsm["spatial"])[:, :2], rxy, 15 * PX_UM)
        bidx, close = E.nearest_unit(rxy, np.asarray(units.obsm["spatial"])[:, :2], 6 * PX_UM)
        unit_P = np.where(close, P[bidx], None)
        for s in SETS:
            u = units if s == "units" else ad.read_h5ad(WD / win / seg / f"{s}.h5ad")
            idx = uidx if s == "units" else units.obs[f"ms_{s}"].astype(int).to_numpy()[uidx]
            X = get_counts(u); ng = np.diff(X.indptr)
            tf = pd.DataFrame(u.obsm["tf_ulm"], columns=u.uns["tf_ulm_names"]); T = tf.iloc[idx].reset_index(drop=True)
            Pn = np.where(unear, P, None)
            r = dict(window=win, seg=seg, set=s, n_units=u.n_obs, median_genes=float(np.median(ng)),
                     frac_lt100_genes=float((ng < 100).mean()),
                     median_area_um2=float(np.median(u.obs["n_bins"]) * 4) if "n_bins" in u.obs else np.nan)
            if s != "units":
                df = pd.DataFrame({"ms": units.obs[f"ms_{s}"].astype(str).to_numpy(), "lab": unit_P}).dropna()
                r["protein_purity"] = float(df.groupby("ms")["lab"].agg(lambda x: x.value_counts().iloc[0]).sum() / len(df))
            else:
                r["protein_purity"] = 1.0
            aucs = {}
            ok = pd.notna(Pn)
            for t_, tfs in EXPECTED.items():
                yb = Pn[ok] == t_
                if 20 <= yb.sum() <= len(yb) - 20:
                    for f in tfs:
                        if f in T:
                            aucs[f"{f}|{t_}"] = roc_auc_score(yb, T.loc[ok, f])
            r["median_TF_AUROC"] = float(np.median(list(aucs.values()))) if aucs else np.nan
            for k_, v in aucs.items():
                auc_rows.append(dict(window=win, seg=seg, set=s, pair=k_, auroc=v))
            for f, prot in [("PAX5", "CD20"), ("SPIB", "CD20"), ("SRF", "aSMA")]:
                if f in T:
                    r[f"rho_{f}_{prot}"] = spearmanr(T.loc[unear, f], ref[prot].to_numpy()[unear])[0]
            top = tf.var().sort_values(ascending=False).index[:200]
            r["TF_protein_bal_acc"] = E.tf_celltype_accuracy(T[top].to_numpy()[sub], Pn[sub], groups=block[sub])
            okr = pd.notna(R) & unear
            dom = u.obs["domain"].astype(str).to_numpy()[idx]
            r["domain_NMI_IF"] = normalized_mutual_info_score(R[okr].astype(str), dom[okr])
            r["domain_ARI_IF"] = adjusted_rand_score(R[okr].astype(str), dom[okr])
            r["domain_homog_IF"] = homogeneity_score(R[okr].astype(str), dom[okr])
            Lc = local_lr(u, list(LR_CONTROLS)).iloc[idx].reset_index(drop=True)
            for p, region in LR_CONTROLS.items():
                if p in Lc:
                    yb = (R == region)[okr]
                    r[f"LR_AUROC_{p}"] = roc_auc_score(yb, Lc.loc[okr, p]) if 0 < yb.sum() < len(yb) else np.nan
            pd.DataFrame({"dom": dom}).to_parquet(OUT / f"dom_{win}__{seg}__{s}.parquet")
            rows.append(r)
        print(win, seg, f"{time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(auc_rows).to_csv(OUT / "tf_auroc_pairs.csv", index=False)
print("done", f"{time.time() - t0:.0f}s")
