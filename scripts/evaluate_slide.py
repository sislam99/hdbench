"""Score a stitched whole-slide run against independent truth.

    python scripts/evaluate_slide.py <wholeslide config> crc     # pathologist regions + RCTD + matched scRNA
    python scripts/evaluate_slide.py <wholeslide config> tonsil  # same-section IF protein
    python scripts/evaluate_slide.py <wholeslide config> spatch  # SPATCH COAD: CODEX cell types / niches (adjacent section)

Reads <workdir>/slide/<arm>__<set>.h5ad (from `hdbench stitch`) and writes <workdir>/slide_eval/:
metrics.csv, dom_<arm>__<set>.parquet (domain per reference 8 um bin), ref.parquet,
and for CRC edge_profiles.parquet (TF / LR vs signed distance to the pathologist tumour edge).
Reference data are looked up next to the Space Ranger folder (../reference_10x, ../reference_spacehack
for CRC; ../overview for tonsil).
"""
import json
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors

from hdbench import evaluate as E
from hdbench.lr import local_lr
from hdbench.utils import get_counts

cfg = yaml.safe_load(open(sys.argv[1])); KIND = sys.argv[2]
WD = Path(cfg["workdir"]); SL = WD / "slide"; OUT = WD / "slide_eval"; OUT.mkdir(exist_ok=True)
D = Path(cfg["data"]["path"]); ROOT = D.parent
SF = json.loads((D / "binned_outputs/square_002um/spatial/scalefactors_json.json").read_text())
PX_UM = 1 / SF["microns_per_pixel"]
ARMS = [a["name"] for a in cfg["segmentation_arms"]]
SETS = ["units"] + [f"{m}_g{g}" for g in cfg["metaspot"]["gammas"] for m in cfg["metaspot"]["methods"]]
t0 = time.time()

# ------------------------------------------------------------------ reference bins (whole slide)
pos8 = pd.read_parquet(D / "binned_outputs/square_008um/spatial/tissue_positions.parquet")
if KIND == "crc":
    meta = sorted((ROOT / "reference_10x").glob("P*CRC_Metadata.parquet"))[0]          # P1CRC / P2CRC / P5CRC
    ref = E.load_reference(meta, ROOT / "reference_10x/SingleCell_MetaData.csv.gz",
                           D / "binned_outputs/square_008um/spatial/tissue_positions.parquet")
    sh = ROOT / "reference_spacehack/8um_squares_annotation.csv"
    if sh.exists():   # independent pathologist annotation (only published for P2CRC)
        pat = pd.read_csv(sh, sep="\t", header=None, names=["barcode", "region"]).set_index("barcode")["region"]
        pat = pat.replace({"Vessel": "Vessels", "Veins": "Vessels", "Outside": np.nan})
        ref["truth_region"] = pat.reindex(ref.index).to_numpy()
        TRUTH_KIND = "pathologist"
    else:             # fallback: tissue compartments = majority RCTD type within 50 um (+ tumour from 10x periphery)
        comp = E.compartments(ref, 50)
        ref["truth_region"] = np.where(ref["periphery"].astype(str) == "Tumor", "Neoplasm", comp)
        TRUTH_KIND = "rctd_compartments"
    print("domain truth:", TRUTH_KIND, flush=True)
    ref["truth_class"] = ref["L1"]
    SC = pd.read_csv(ROOT / "reference_10x/sc_tf_by_type.csv", index_col=0)   # from scripts/sc_reference.py
    EXPECTED = E.sc_marker_tfs(SC.drop(columns=["Neuronal"]), 3) if SC is not None else E.EXPECTED_TFS
    LR_CONTROLS = {}
elif KIND == "spatch":
    # SPATCH COAD: CODEX (16-plex, adjacent section, registered by SPATCH) cell types + niches as protein truth
    tr = json.loads((ROOT / "he_to_codex.json").read_text()); A3 = np.asarray(tr["he_to_codex_affine_3x2"])
    um_px = tr["codex_um_per_px"]
    cod = ad.read_h5ad(ROOT / "proteome/adata_codex.h5ad")
    GROUP = {"CD4T": "T/NK", "CD8T": "T/NK", "T": "T/NK", "Treg": "T/NK", "NK": "T/NK"}
    ctype = cod.obs["annotation"].astype(str).map(lambda v: GROUP.get(v, v)).to_numpy()
    niche = ("niche_" + cod.obs["spatial_cluster"].astype(str)).to_numpy()
    pos8 = pos8[pos8.in_tissue == 1].copy()
    hxy = pos8[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy()
    cxy = np.column_stack([hxy, np.ones(len(hxy))]) @ A3
    nn = NearestNeighbors().fit(np.asarray(cod.obsm["spatial"]))

    def majority(labels, radius_um):
        ind = nn.radius_neighbors(cxy, radius=radius_um / um_px, return_distance=False)
        out = np.empty(len(ind), dtype=object)
        for i, nb in enumerate(ind):
            out[i] = pd.Series(labels[nb]).value_counts().index[0] if len(nb) else None
        return out
    pos8["truth_class"] = majority(ctype, 8.0)        # protein-defined cell type at the bin (adjacent section)
    pos8["truth_region"] = majority(niche, 30.0)      # CODEX niche (SPATCH spatial_cluster) = domain truth
    ref = pos8.rename(columns={"pxl_col_in_fullres": "x", "pxl_row_in_fullres": "y"}).set_index("barcode")
    SC = None
    EXPECTED = {"Epithelial": ["CDX2", "ELF3", "KLF5", "HNF4A"], "Fibroblast": ["TWIST1", "PRRX1", "TWIST2"],
                "Endothelial": ["ERG", "SOX17", "FLI1"], "Macrophage": ["SPI1", "CEBPB", "IRF8"],
                "B": ["PAX5", "SPIB", "POU2AF1"], "T/NK": ["TBX21", "RUNX3", "EOMES"]}
    LR_CONTROLS = {}
else:
    import cv2
    from skimage.filters import threshold_multiotsu
    from hdbench.io import read_image_region
    CH = cfg["data"]["if_channels"]
    pos8 = pos8[pos8.in_tissue == 1].copy()
    region = np.load(ROOT / "overview/region_ds16.npy")
    x, y = pos8.pxl_col_in_fullres.to_numpy(), pos8.pxl_row_in_fullres.to_numpy()
    ov = {k: np.load(ROOT / f"overview/ch{CH[k]}_ds16.npy") for k in ("CD45", "aSMA", "CD20")}   # 5.2 um/px
    for k, a in ov.items():
        m = cv2.blur(np.log1p(a.astype(np.float32)), (3, 3))                                    # ~ 8 um box
        pos8[k] = m[np.clip((y / 16).astype(int), 0, m.shape[0] - 1), np.clip((x / 16).astype(int), 0, m.shape[1] - 1)]
    TH = {k: threshold_multiotsu(pos8[k].to_numpy(), 3) for k in ("CD20", "aSMA", "CD45")}
    pos8["truth_class"] = np.where(pos8.CD20 > TH["CD20"][1], "B cell (CD20+)",
                                   np.where(pos8.aSMA > TH["aSMA"][1], "aSMA high",
                                            np.where(pos8.CD45 > TH["CD45"][0], "Other immune (CD45+)", "CD45-negative")))
    r = region[np.clip((y / 16).astype(int), 0, region.shape[0] - 1), np.clip((x / 16).astype(int), 0, region.shape[1] - 1)]
    pos8["truth_region"] = np.where(r == "", None, r)
    ref = pos8.rename(columns={"pxl_col_in_fullres": "x", "pxl_row_in_fullres": "y"}).set_index("barcode")
    SC = None
    EXPECTED = {"B cell (CD20+)": ["PAX5", "SPIB", "POU2AF1", "EBF1", "BCL6"], "aSMA high": ["MYOCD", "SRF"],
                "CD45-negative": ["GRHL2", "ELF3"]}
    LR_CONTROLS = {"CXCL13^CXCR5": "Follicle", "CCL19^CCR7": "Interfollicular", "CCL21^CCR7": "Interfollicular"}
ref.to_parquet(OUT / "ref.parquet")
rxy = ref[["x", "y"]].to_numpy()
CLS = ref["truth_class"].to_numpy(dtype=object); REG = ref["truth_region"].to_numpy(dtype=object)
block = np.floor(rxy[:, 0] / (200 * PX_UM)).astype(int) * 10000 + np.floor(rxy[:, 1] / (200 * PX_UM)).astype(int)
rng = np.random.default_rng(0)
print("reference", len(ref), f"{time.time() - t0:.0f}s", flush=True)

# signed distance to pathologist tumour edge (CRC)
if KIND == "crc":
    tum = (ref.truth_region.astype(str) == "Neoplasm").to_numpy(); okr = pd.notna(REG)
    dt = NearestNeighbors(n_neighbors=1).fit(rxy[tum]).kneighbors(rxy)[0][:, 0]
    dn = NearestNeighbors(n_neighbors=1).fit(rxy[okr & ~tum]).kneighbors(rxy)[0][:, 0]
    DIST = np.where(tum, -dn, dt) / PX_UM
    EDGES = np.arange(-100, 221, 20)
    DB = pd.cut(DIST, EDGES, labels=EDGES[:-1] + 10).astype(float)
    EDGE_TF = ["MYC", "E2F1", "NFKB1", "RELA", "IRF1", "STAT1", "SPI1", "SMAD3", "TWIST1", "SNAI2"]
    EDGE_LR = ["EREG^EGFR", "AREG^EGFR", "SPP1^CD44", "TNC^ITGA5", "CXCL12^CXCR4", "MIF^CD74"]

rows, prof = [], []
for arm in ARMS:
    units_p = SL / f"{arm}__units.h5ad"
    if not units_p.exists():
        continue
    units = ad.read_h5ad(units_p)
    uxy = np.asarray(units.obsm["spatial"])[:, :2]
    uidx, unear = E.nearest_unit(uxy, rxy, 15 * PX_UM)
    bidx, close = E.nearest_unit(rxy, uxy, 6 * PX_UM)
    unit_cls = np.where(close, CLS[bidx], None); unit_reg = np.where(close, REG[bidx], None)
    tile = pd.Index(units.obs_names).str.extract(r"^(t\d{3})_")[0].to_numpy()
    for s in SETS:
        p = SL / f"{arm}__{s}.h5ad"
        if not p.exists():
            continue
        u = units if s == "units" else ad.read_h5ad(p)
        if s == "units":
            idx = uidx; memb = None
        else:   # membership: tile prefix + local metaspot index -> stitched metaspot row
            loc = units.obs[f"ms_{s}"].astype(int).to_numpy()
            names = pd.Index([f"{t}_MS{i:07d}" for t, i in zip(tile, loc)])
            memb = pd.Index(u.obs_names).get_indexer(names)
            idx = memb[uidx]
        X = get_counts(u); ng = np.diff(X.indptr)
        tf = pd.DataFrame(np.asarray(u.obsm["tf_ulm"], dtype=np.float32), columns=u.uns["tf_ulm_names"])
        T = tf.iloc[idx].reset_index(drop=True)
        r_ = dict(arm=arm, set=s, n_units=u.n_obs, median_genes=float(np.median(ng)))
        if memb is not None:
            for nm, lab in (("class_purity", unit_cls), ("region_purity", unit_reg)):
                df = pd.DataFrame({"ms": memb, "lab": lab}).dropna()
                r_[nm] = float(df.groupby("ms")["lab"].agg(lambda x_: x_.value_counts().iloc[0]).sum() / len(df))
        Cn = np.where(unear, CLS, None); Rn = np.where(unear, REG, None)
        top = tf.var().sort_values(ascending=False).index[:200]
        sub = rng.choice(np.where(pd.notna(Cn))[0], min(20000, int(pd.notna(Cn).sum())), replace=False)
        r_["TF_class_bal_acc"] = E.tf_celltype_accuracy(T[top].to_numpy()[sub], Cn[sub], groups=block[sub])
        subr = rng.choice(np.where(pd.notna(Rn))[0], min(20000, int(pd.notna(Rn).sum())), replace=False)
        r_["TF_region_bal_acc"] = E.tf_celltype_accuracy(T[top].to_numpy()[subr], Rn[subr], groups=block[subr])
        aucs = []
        ok = pd.notna(Cn)
        for t_, tfs in EXPECTED.items():
            yb = Cn[ok] == t_
            if 50 <= yb.sum() <= len(yb) - 50:
                aucs += [roc_auc_score(yb, T.loc[ok, f]) for f in tfs if f in T]
        r_["median_marker_TF_AUROC"] = float(np.median(aucs)) if aucs else np.nan
        if SC is not None:
            r_["TF_scRNA_concordance"] = E.tf_sc_concordance(T, Cn, SC)
        if KIND == "tonsil" and "PAX5" in T:
            r_["rho_PAX5_CD20"] = spearmanr(T.loc[unear, "PAX5"], ref.CD20.to_numpy()[unear])[0]
        dom = u.obs["domain"].astype(str).to_numpy()[idx]
        okd = pd.notna(Rn)
        r_["domain_NMI"] = normalized_mutual_info_score(Rn[okd].astype(str), dom[okd])
        r_["domain_ARI"] = adjusted_rand_score(Rn[okd].astype(str), dom[okd])
        pd.DataFrame({"dom": dom}).to_parquet(OUT / f"dom_{arm}__{s}.parquet")
        pairs = list(LR_CONTROLS) + (EDGE_LR if KIND == "crc" else [])
        L = local_lr(u, pairs).iloc[idx].reset_index(drop=True)
        for pr, reg_ in LR_CONTROLS.items():
            if pr in L:
                yb = (REG == reg_)[okd]
                r_[f"LR_AUROC_{pr}"] = roc_auc_score(yb, L.loc[okd, pr]) if 0 < yb.sum() < len(yb) else np.nan
        if KIND == "crc":
            okp = unear & np.isfinite(DB)
            feats = [f for f in EDGE_TF if f in T]
            P = pd.concat([T.loc[okp, feats], L.loc[okp, [c for c in EDGE_LR if c in L]]], axis=1).groupby(DB[okp]).mean()
            prof.append(P.reset_index(names="dist_um").assign(arm=arm, set=s))
            for f in ["NFKB1", "IRF1", "STAT1", "SPI1", "SPP1^CD44"]:
                if f in P:
                    pr_ = P[f]; sd = (T[f] if f in T else L[f])[okp].std()
                    r_[f"rim_{f}"] = float((pr_.loc[[10, 30]].mean() - pr_.loc[110:].mean()) / sd)
        rows.append(r_)
        pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False)
        print(arm, s, f"{time.time() - t0:.0f}s", flush=True)
if prof:
    pd.concat(prof, ignore_index=True).to_parquet(OUT / "edge_profiles.parquet")
print("done", f"{time.time() - t0:.0f}s")
