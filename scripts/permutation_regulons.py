"""Random-regulon null for TF activity: is a real CollecTRI regulon better than a random gene set of the same size?

    python scripts/permutation_regulons.py <wholeslide config> <crc|tonsil|spatch> [n_perm=1000]

For ENACT +4 um cells and SuperSpot g2 metaspots, each focus TF's regulon weights are kept but assigned to random
expressed genes (n_perm times); ULM is recomputed exactly as hdbench does (log-normalised counts, all non-empty genes
as universe).  The statistic per TF is the same one used in the paper:
  * marker TFs: AUROC of the TF score for its expected reference class (on reference 8 um bins);
  * tonsil: also Spearman rho of PAX5 with CD20 protein; SPATCH: CDX2/TWIST1/SPI1 with PanCK/SMA/CD68 (CODEX).
Empirical one-sided p = (1 + #null >= observed) / (n_perm + 1), and the z-score of the observed value.
Writes <workdir>/slide_eval/perm_regulons.csv.
"""
import json
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from hdbench import evaluate as E
from hdbench.utils import log_normalize
from hdbench.tf import load_net
from hdbench.utils import get_counts

cfg = yaml.safe_load(open(sys.argv[1])); KIND = sys.argv[2]
NP = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
WD = Path(cfg["workdir"]); SL = WD / "slide"; EV = WD / "slide_eval"
D = Path(cfg["data"]["path"]); ROOT = D.parent
PX = 1 / json.loads((D / "binned_outputs/square_002um/spatial/scalefactors_json.json").read_text())["microns_per_pixel"]
ARM = "enact_area_exp4um"; rng = np.random.default_rng(0); t0 = time.time()
ref = pd.read_parquet(EV / "ref.parquet"); rxy = ref[["x", "y"]].to_numpy()
CLS = ref["truth_class"].to_numpy(dtype=object)
net = load_net(cfg["tf"]["net"], "human")

if KIND == "crc":
    SC = pd.read_csv(ROOT / "reference_10x/sc_tf_by_type.csv", index_col=0)
    EXPECTED = E.sc_marker_tfs(SC.drop(columns=[c for c in ["Neuronal"] if c in SC]), 3)
    PROT = {}
elif KIND == "tonsil":
    EXPECTED = {"B cell (CD20+)": ["PAX5", "SPIB", "POU2AF1", "EBF1", "BCL6"], "aSMA high": ["MYOCD", "SRF"],
                "CD45-negative": ["GRHL2", "ELF3"], "Other immune (CD45+)": ["GATA3", "TCF7", "LEF1", "RUNX3", "TBX21"]}
    PROT = {"PAX5": ref["CD20"].to_numpy()}
else:
    EXPECTED = {"Epithelial": ["CDX2", "ELF3", "KLF5", "HNF4A"], "Fibroblast": ["TWIST1", "PRRX1", "TWIST2"],
                "Endothelial": ["ERG", "SOX17", "FLI1"], "Macrophage": ["SPI1", "CEBPB", "IRF8"],
                "B": ["PAX5", "SPIB", "POU2AF1"], "T/NK": ["TBX21", "RUNX3", "EOMES"]}
    maps = pd.read_parquet(EV / "maps.parquet") if (EV / "maps.parquet").exists() else None
    PROT = {}
    if maps is not None:
        mp = maps.reindex(ref.index)
        PROT = {"CDX2": mp["codex_Pan-Cytokeratin"].to_numpy(), "TWIST1": mp["codex_SMA"].to_numpy(), "SPI1": mp["codex_CD68"].to_numpy()}

units = ad.read_h5ad(SL / f"{ARM}__units.h5ad")
uidx, unear = E.nearest_unit(np.asarray(units.obsm["spatial"])[:, :2], rxy, 15 * PX)
tile = pd.Index(units.obs_names).str.extract(r"^(t\d{3})_")[0].to_numpy()
# evaluation bins: a fixed random sample of labelled bins near a unit
ev = np.where(unear & pd.notna(CLS))[0]; ev = np.sort(rng.choice(ev, min(60000, len(ev)), replace=False))


def ulm_t(Xc, sx, xvar, W, G):
    sw = np.asarray(W.sum(0)).ravel(); sww = np.asarray(W.multiply(W).sum(0)).ravel(); wvar = sww - sw ** 2 / G
    cov = (Xc @ W).toarray() - np.outer(sx, sw) / G
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.clip(np.nan_to_num(cov / np.sqrt(np.outer(xvar, wvar))), -0.999999, 0.999999)
    return r * np.sqrt((G - 2) / (1 - r ** 2))


def stat(v_bins, tf, cls):
    out = {}
    y = (CLS[ev] == cls)
    if 50 <= y.sum() <= len(y) - 50:
        out["AUROC"] = roc_auc_score(y, v_bins)
    if tf in PROT:
        pv = PROT[tf][ev]; ok = np.isfinite(pv)
        out["rho_protein"] = np.corrcoef(rankdata(v_bins[ok]), rankdata(pv[ok]))[0, 1]
    return out


rows = []
for s in ["units", "superspot_g2"]:
    u = units if s == "units" else ad.read_h5ad(SL / f"{ARM}__{s}.h5ad")
    if s == "units":
        idx = uidx[ev]
    else:
        loc = units.obs[f"ms_{s}"].astype(int).to_numpy()
        idx = pd.Index(u.obs_names).get_indexer(pd.Index([f"{t}_MS{i:07d}" for t, i in zip(tile, loc)]))[uidx][ev]
    uu, inv = np.unique(idx, return_inverse=True)            # units actually needed
    X = log_normalize(get_counts(u)).tocsr()
    nonempty = np.asarray(X.getnnz(axis=0)).ravel() > 0          # universe = all non-empty genes over the WHOLE slide
    genes = pd.Index(u.var_names)[nonempty]; X = X[:, np.where(nonempty)[0]][uu].astype(np.float64)
    G = len(genes); sx = np.asarray(X.sum(1)).ravel(); xvar = np.asarray(X.multiply(X).sum(1)).ravel() - sx ** 2 / G
    nt = net[net.target.isin(genes)]
    for cls, tfs in EXPECTED.items():
        for tf in tfs:
            reg = nt[nt.source == tf]
            if len(reg) < 5:
                continue
            gi = genes.get_indexer(reg.target); w = reg.weight.to_numpy(float)
            W0 = sp.csr_matrix((w, (gi, np.zeros(len(gi), int))), shape=(G, 1))
            obs = stat(ulm_t(X, sx, xvar, W0, G)[:, 0][inv], tf, cls)
            if not obs:
                continue
            null = {k: [] for k in obs}
            for b0 in range(0, NP, 100):
                nb = min(100, NP - b0)
                ri = np.concatenate([rng.choice(G, len(gi), replace=False) for _ in range(nb)])
                ci = np.repeat(np.arange(nb), len(gi))
                Wp = sp.csr_matrix((np.tile(w, nb), (ri, ci)), shape=(G, nb))
                T = ulm_t(X, sx, xvar, Wp, G)[inv]
                for j in range(nb):
                    for k, v in stat(T[:, j], tf, cls).items():
                        null[k].append(v)
            for k, v in obs.items():
                nl = np.array(null[k])
                rows.append(dict(set=s, cls=cls, tf=tf, n_targets=len(gi), stat=k, observed=v, null_mean=nl.mean(), null_sd=nl.std(),
                                 null_q95=np.quantile(nl, 0.95), z=(v - nl.mean()) / nl.std(), p_perm=(1 + (nl >= v).sum()) / (len(nl) + 1)))
            print(s, cls, tf, {k: round(v, 3) for k, v in obs.items()}, f"{time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(EV / "perm_regulons.csv", index=False)
print("done", f"{time.time() - t0:.0f}s")
