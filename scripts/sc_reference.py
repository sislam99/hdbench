"""Matched Chromium Flex scRNA (P2CRC, GSE280318 lanes P1L1-4, BC1) -> per-cell-type TF activity reference.

-> runs/windows/eval/sc_tf_by_type.csv  (TFs x Level1 types, mean ULM t over cells)
   runs/windows/eval/sc_ref_P2CRC.h5ad  (QC-passed cells with Level1 / Level2)
"""
import glob
import re

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

import hdbench as hd

REF = "../crc_data/reference_10x"
OUT = "runs/windows/eval"
meta = pd.read_csv(f"{REF}/SingleCell_MetaData.csv.gz")
meta = meta[meta.Patient == "P2CRC"].set_index("Barcode")
parts = []
for f in sorted(glob.glob(f"{REF}/flex_P2CRC/*_P2CRC_*.h5")):
    lane = int(re.search(r"_P1L(\d)_", f).group(1))
    a = sc.read_10x_h5(f); a.var_names_make_unique()
    a.obs_names = [b.rsplit("-", 1)[0] + f"-{2 * lane - 1}" for b in a.obs_names]   # metadata suffix -1/-3/-5/-7
    parts.append(a)
A = ad.concat(parts, join="inner")
A.obs = A.obs.join(meta[["Level1", "Level2", "QCFilter"]], how="left")
print("cells", A.n_obs, "with metadata", A.obs.Level1.notna().sum())
A = A[A.obs.Level1.notna() & (A.obs.Level1 != "QC_Filtered")].copy()
A.layers["counts"] = A.X.copy()
tf = hd.infer_tf_activity(A, net="collectri")
T = pd.DataFrame(tf.X, index=A.obs_names, columns=tf.var_names)
prof = T.groupby(A.obs.Level1.to_numpy()).mean().T
prof.to_csv(f"{OUT}/sc_tf_by_type.csv")
A.obs[["Level1", "Level2"]].value_counts("Level1").to_csv(f"{OUT}/sc_celltype_counts.csv")
A.write_h5ad(f"{OUT}/sc_ref_P2CRC.h5ad")
print(prof.shape); print(A.obs.Level1.value_counts())
for t in ["CDX2", "HNF4A", "TWIST1", "SPI1", "PAX5", "ERG", "MYOCD", "TBX21"]:
    if t in prof.index:
        print(t, prof.loc[t].sort_values(ascending=False).head(3).round(2).to_dict())
