"""Reference-based + intrinsic metrics for every window x segmentation arm x unit set.

Usage:
    python scripts/evaluate_windows.py configs/crc_windows.yaml   -> <workdir>/eval/metrics.csv (+ per-set caches)
"""
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import adjusted_rand_score, homogeneity_score, normalized_mutual_info_score

from hdbench import evaluate as E
from hdbench.utils import get_counts

cfg = yaml.safe_load(open(sys.argv[1]))
WD = Path(cfg["workdir"]); OUT = WD / "eval"; OUT.mkdir(exist_ok=True)
REF = Path("../crc_data/reference_10x")
PX_UM = 1 / 0.2737012522439323
SEGS = [a["name"] for a in cfg["segmentation_arms"]]
SETS = ["units"] + [f"{m}_g{g}" for g in cfg["metaspot"]["gammas"] for m in cfg["metaspot"]["methods"]]

ref_all = E.load_reference(REF / "P2CRC_Metadata.parquet", REF / "SingleCell_MetaData.csv.gz",
                           Path(cfg["data"]["path"]) / "binned_outputs/square_008um/spatial/tissue_positions.parquet")
# pathologist annotation (SpaceHack 2023, Zenodo 11402686, CC0) of the same slide, per 8 um bin
PATHO = pd.read_csv("../crc_data/reference_spacehack/8um_squares_annotation.csv", sep="\t", header=None,
                    names=["barcode", "region"]).set_index("barcode")["region"]
PATHO = PATHO.replace({"Vessel": "Vessels", "Veins": "Vessels", "Outside": np.nan})
ref_all["patho"] = PATHO.reindex(ref_all.index).to_numpy()
rows, auc_rows, region_rows = [], [], []
t0 = time.time()
SC = pd.read_csv(WD / "eval" / "sc_tf_by_type.csv", index_col=0)
SC_MARKERS = E.sc_marker_tfs(SC.drop(columns=[c for c in ("Neuronal",) if c in SC]), n=3)
WINS = sys.argv[2:] or list(cfg["windows"])
for win, w in ((k, cfg["windows"][k]) for k in WINS):
    rows, auc_rows, region_rows = [], [], []
    ref = E.window_reference(ref_all, w["rows"], w["cols"])
    PAT = ref["patho"].to_numpy(dtype=object)
    ref["compartment"] = E.compartments(ref, 50)
    rxy = ref[["x", "y"]].to_numpy()
    L1 = ref["L1"].to_numpy(dtype=object)
    block = (np.floor(rxy[:, 0] / (100 * PX_UM)).astype(int) * 1000 + np.floor(rxy[:, 1] / (100 * PX_UM)).astype(int))
    rng = np.random.default_rng(0)
    conf = np.where(pd.notna(L1))[0]
    sub = rng.choice(conf, min(6000, len(conf)), replace=False)
    ref.to_parquet(OUT / f"ref_{win}.parquet")
    for seg in SEGS:
        units = ad.read_h5ad(WD / win / seg / "units.h5ad")
        # every reference bin -> nearest base unit (cell / 8 um block) within 15 um; metaspot sets then
        # follow MEMBERSHIP (bin -> its cell -> that cell's metaspot), not nearest metaspot centroid
        uidx, unear = E.nearest_unit(np.asarray(units.obsm["spatial"])[:, :2], rxy, 15 * PX_UM)
        # each unit's reference label = label of the 8 um bin under its centroid (confident bins only)
        bidx, close = E.nearest_unit(rxy, np.asarray(units.obsm["spatial"])[:, :2], 6 * PX_UM)
        unit_L1 = np.where(close, L1[bidx], None)
        unit_PAT = np.where(close, PAT[bidx], None)
        for s in SETS:
            u = units if s == "units" else ad.read_h5ad(WD / win / seg / f"{s}.h5ad")
            X = get_counts(u); ng = np.diff(X.indptr); tot = np.asarray(X.sum(1)).ravel()
            xy = np.asarray(u.obsm["spatial"])[:, :2]
            if s == "units":
                idx, near = uidx, unear
            else:
                idx = units.obs[f"ms_{s}"].astype(int).to_numpy()[uidx]; near = unear
            tf = pd.DataFrame(u.obsm["tf_ulm"], columns=u.uns["tf_ulm_names"])
            tf_ref = tf.iloc[idx].reset_index(drop=True)
            dom = u.obs["domain"].astype(str).to_numpy()[idx]
            r = dict(window=win, seg=seg, set=s, n_units=u.n_obs, median_genes=float(np.median(ng)),
                     median_UMIs=float(np.median(tot)), frac_lt100_genes=float((ng < 100).mean()),
                     median_area_um2=float(np.median(u.obs["n_bins"]) * 4) if "n_bins" in u.obs else np.nan,
                     frac_ref_bins_covered=float(near.mean()))
            # reference purity of metaspots (membership based)
            if s != "units":
                ms = units.obs[f"ms_{s}"].astype(str).to_numpy()
                df = pd.DataFrame({"ms": ms, "lab": unit_L1}).dropna()
                maj = df.groupby("ms")["lab"].agg(lambda x: x.value_counts().iloc[0])
                r["ref_purity"] = float(maj.sum() / len(df))
                r["frac_singletons"] = float((u.obs["n_units"] == 1).mean())
                dfp = pd.DataFrame({"ms": ms, "lab": unit_PAT}).dropna()
                r["patho_purity"] = float(dfp.groupby("ms")["lab"].agg(lambda x: x.value_counts().iloc[0]).sum() / len(dfp))
            else:
                r["ref_purity"] = 1.0; r["frac_singletons"] = 0.0; r["patho_purity"] = 1.0
            # TF accuracy against the reference cell types (on reference bins)
            L1n = np.where(near, L1, None)
            aucs = E.tf_auroc(tf_ref, L1n)
            r["median_TF_AUROC"] = float(np.median(list(aucs.values()))) if aucs else np.nan
            for k, v in aucs.items():
                auc_rows.append(dict(window=win, seg=seg, set=s, pair=k, auroc=v, source="curated"))
            # data-driven: the 3 most type-specific TFs per type in the matched scRNA reference
            sc_aucs = {}
            for t_, tfs_ in SC_MARKERS.items():
                y = L1n[pd.notna(L1n)] == t_
                if y.sum() >= 20 and (~y).sum() >= 20:
                    from sklearn.metrics import roc_auc_score
                    for f in tfs_:
                        if f in tf_ref:
                            sc_aucs[f"{f}|{t_}"] = roc_auc_score(y, tf_ref.loc[pd.notna(L1n), f])
            r["median_scTF_AUROC"] = float(np.median(list(sc_aucs.values()))) if sc_aucs else np.nan
            for k, v in sc_aucs.items():
                auc_rows.append(dict(window=win, seg=seg, set=s, pair=k, auroc=v, source="scRNA"))
            r["TF_scRNA_concordance"] = E.tf_sc_concordance(tf_ref, L1n, SC)
            top = tf.var().sort_values(ascending=False).index[:200]
            r["TF_celltype_bal_acc"] = E.tf_celltype_accuracy(tf_ref[top].to_numpy()[sub], L1n[sub], groups=block[sub])
            # domains against reference compartments / tumour periphery (on reference bins)
            # pathologist regions: TF-based region prediction + mean TF per region
            PATn = np.where(near, PAT, None)
            vc = pd.Series(PATn[pd.notna(PATn)]).value_counts()
            if (vc >= 30).sum() >= 2:
                psub = np.where(pd.notna(PATn))[0]
                psub = rng.choice(psub, min(6000, len(psub)), replace=False)
                r["TF_region_bal_acc"] = E.tf_celltype_accuracy(tf_ref[top].to_numpy()[psub], PATn[psub], groups=block[psub])
            okp = pd.notna(PATn)
            gm = tf_ref[okp].groupby(PATn[okp].astype(str)).mean()
            gm["n_bins"] = pd.Series(PATn[okp].astype(str)).value_counts().reindex(gm.index).to_numpy()
            region_rows.append(gm.reset_index(names="region").assign(window=win, seg=seg, set=s))
            for refcol in ("compartment", "periphery", "patho"):
                lab = ref[refcol].to_numpy(dtype=object); ok = pd.notna(lab) & (lab != "None") & near
                r[f"domain_NMI_{refcol}"] = normalized_mutual_info_score(lab[ok].astype(str), dom[ok])
                r[f"domain_ARI_{refcol}"] = adjusted_rand_score(lab[ok].astype(str), dom[ok])
                r[f"domain_homog_{refcol}"] = homogeneity_score(lab[ok].astype(str), dom[ok])
            pd.DataFrame({"dom": dom}).to_parquet(OUT / f"dom_{win}__{seg}__{s}.parquet")
            rows.append(r)
        print(f"{win} {seg} done ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"metrics_{win}.csv", index=False)
    pd.DataFrame(auc_rows).to_csv(OUT / f"tf_auroc_pairs_{win}.csv", index=False)
    pd.concat(region_rows).to_parquet(OUT / f"region_tf_{win}.parquet")
# combine whatever windows are evaluated so far
import glob
pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(OUT / "metrics_*.csv")))]).to_csv(OUT / "metrics.csv", index=False)
pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(OUT / "tf_auroc_pairs_*.csv")))]).to_csv(OUT / "tf_auroc_pairs.csv", index=False)
print("done", f"{time.time() - t0:.0f}s")
