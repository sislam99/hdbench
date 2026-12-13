"""Cache the small real-data crops used in the Fig. 1b workflow thumbnails (CRC P2, tumor_boundary window, ENACT +4 um)."""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp
import tifffile

sys.path.insert(0, str(Path(__file__).parent))
from style import RUNS  # noqa: E402

W = RUNS / "windows/tumor_boundary"
OUT = RUNS / "additions/fig1_workflow_cache.npz"
X0, Y0, WX, WY = 1760, 1800, 120, 120          # he.tiff px (0.5 um/px): 60 x 60 um; field chosen (scan) where gamma5 visibly merges gamma2 metaspots

he = tifffile.imread(W / "_labels/he.tiff")
z = np.load(W / "_labels/he_expanded_4um.npz", allow_pickle=True)
L = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"])).toarray()
u = ad.read_h5ad(W / "enact_area_exp4um/units.h5ad", backed="r")
lab = u.obs.label_id.to_numpy()
tf = np.asarray(u.obsm["tf_ulm"])[:, list(u.uns["tf_ulm_names"]).index("MYC")]
n = L.max() + 1


def lut(vals, fill=-1):
    a = np.full(n, fill, dtype=float); a[lab] = vals; return a


g2, g5 = lut(u.obs["ms_superspot_g2"].to_numpy()), lut(u.obs["ms_superspot_g5"].to_numpy())
dom = lut(u.obs["domain"].to_numpy().astype(float))
myc = lut(tf, np.nan)
Lc = L[Y0:Y0 + WY, X0:X0 + WX]; Ld = L[::4, ::4]
np.savez_compressed(OUT, he=he[Y0:Y0 + WY, X0:X0 + WX], lab=Lc, g2=g2[Lc], g5=g5[Lc],
                    dom_whole=np.where(Ld > 0, dom[Ld], -1), myc_whole=np.where(Ld > 0, myc[Ld], np.nan))
print("saved", OUT)
