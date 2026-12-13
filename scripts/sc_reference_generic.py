"""Per-cell-type TF activity from a patient's Chromium Flex lanes (10x CRC atlas, GSE280318).

python scripts/sc_reference_generic.py <patient e.g. P1CRC> <folder with *_<patient>_*.h5> <SingleCell_MetaData.csv.gz> <out.csv>
Barcode suffixes in the 10x metadata differ per lane; each lane is matched to the suffix with most overlap.
"""
import glob
import sys

import anndata as ad
import pandas as pd
import scanpy as sc

import hdbench as hd

pat, folder, meta_p, out = sys.argv[1:5]
meta = pd.read_csv(meta_p); meta = meta[meta.Patient == pat]
meta["core"] = meta.Barcode.str.rsplit("-", n=1).str[0]; meta["suf"] = meta.Barcode.str.rsplit("-", n=1).str[1]
parts = []
for f in sorted(glob.glob(f"{folder}/*_{pat}_*.h5")):
    a = sc.read_10x_h5(f); a.var_names_make_unique()
    core = pd.Index([b.rsplit("-", 1)[0] for b in a.obs_names])
    best = max(meta.suf.unique(), key=lambda s_: core.isin(meta.core[meta.suf == s_]).sum())
    a.obs_names = [c + "-" + best for c in core]
    print(f.split("/")[-1], a.n_obs, "suffix", best, "matched", core.isin(meta.core[meta.suf == best]).sum())
    parts.append(a)
A = ad.concat(parts, join="inner")
A.obs = A.obs.join(meta.set_index("Barcode")[["Level1", "Level2"]], how="left")
A = A[A.obs.Level1.notna() & (A.obs.Level1 != "QC_Filtered")].copy()
A.layers["counts"] = A.X.copy()
tf = hd.infer_tf_activity(A, net=sys.argv[5] if len(sys.argv) > 5 else "collectri")
T = pd.DataFrame(tf.X, index=A.obs_names, columns=tf.var_names)
T.groupby(A.obs.Level1.to_numpy()).mean().T.to_csv(out)
print(A.obs.Level1.value_counts())
