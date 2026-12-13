"""StarDist probability-threshold sweep on SPATCH's five hand-annotated 500 um fields (H&E, 0.5 um/px).

Usage:
    python scripts/stardist_threshold_vs_manual.py <data dir: HE.tif, manual_tiles_in_HE.json, manual_segmentation/> <out.csv>
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.draw import polygon as draw_polygon
from skimage.segmentation import expand_labels

sys.path.insert(0, str(Path(__file__).parent))
from segmentation_vs_manual_core import match  # noqa: E402
from hdbench.io import read_image_region

DD = Path(sys.argv[1]); OUT = sys.argv[2]
MPP_FULL, MPP = 0.26194, 0.5; SC = MPP_FULL / MPP
from stardist.models import StarDist2D
from csbdeep.utils import normalize
model = StarDist2D.from_pretrained("2D_versatile_he")
rows = []
for name, t in json.loads((DD / "manual_tiles_in_HE.json").read_text()).items():
    pad = int(40 / MPP_FULL)
    img, _ = read_image_region(str(DD / "HE.tif"), t["y0"] - pad, t["y0"] + t["size"] + pad, t["x0"] - pad, t["x0"] + t["size"] + pad)
    img = cv2.resize(img, (int(img.shape[1] * SC), int(img.shape[0] * SC)), interpolation=cv2.INTER_AREA)
    x = normalize(img.astype(np.float32), 3, 99.8, axis=(0, 1, 2))
    p0, n = int(pad * SC), int(t["size"] * SC)
    gt = np.zeros((n, n), np.int32)
    for i, shp in enumerate(json.loads((DD / "manual_segmentation" / t["json"]).read_text())["shapes"], 1):
        pts = np.asarray(shp["points"], float) * SC
        rr, cc = draw_polygon(pts[:, 1], pts[:, 0], shape=gt.shape); gt[rr, cc] = i
    for th in (0.01, 0.1, 0.3, 0.5, 0.692):
        lab, _ = model.predict_instances(x, prob_thresh=th)
        for exp_um in (0, 2, 4):
            L = expand_labels(lab, int(exp_um / MPP)) if exp_um else lab
            pr = L[p0:p0 + n, p0:p0 + n]
            ious, ng, npr = match(gt, pr)
            r = dict(field=name, prob_thresh=th, expand_um=exp_um, n_manual=ng, n_pred=npr,
                     mean_iou_matched=float(ious.mean()) if len(ious) else np.nan)
            for q in (0.5, 0.3):
                tp = int((ious >= q).sum()); P, R = tp / max(npr, 1), tp / max(ng, 1)
                r.update({f"precision@{q}": P, f"recall@{q}": R, f"F1@{q}": 2 * P * R / max(P + R, 1e-9)})
            rows.append(r)
        print(name, th, "done", flush=True)
df = pd.DataFrame(rows); df.to_csv(OUT, index=False)
print(df.groupby(["prob_thresh", "expand_um"])[["n_pred", "precision@0.5", "recall@0.5", "F1@0.5", "F1@0.3", "mean_iou_matched"]].mean().round(3))
