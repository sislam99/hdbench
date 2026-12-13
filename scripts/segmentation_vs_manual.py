"""Segmentation accuracy against SPATCH's hand-drawn cells (five 500 x 500 um H&E fields).

python scripts/segmentation_vs_manual.py <wholeslide config> <data dir with manual_tiles_in_HE.json + manual_segmentation/>

For each manual field, the whole-slide tile whose H&E crop contains it is found, and three
segmentations are compared with the manual objects on the same 0.5 um/px grid:
  StarDist nuclei (shared by all arms), ENACT nuclei + 4 um, Bin2cell cells (2 um bins, expanded + GEX).
Objects are matched one-to-one (greedy, highest IoU first); precision / recall / F1 at IoU >= 0.5 and 0.3,
mean IoU of matched pairs, and median object area are reported -> <workdir>/slide_eval/segmentation_vs_manual.csv
"""
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml
from skimage.draw import polygon as draw_polygon

cfg = yaml.safe_load(open(sys.argv[1])); DD = Path(sys.argv[2])
WD = Path(cfg["workdir"]); OUT = WD / "slide_eval"; OUT.mkdir(exist_ok=True)
D = Path(cfg["data"]["path"])
mpp_full = json.loads((D / "binned_outputs/square_002um/spatial/scalefactors_json.json").read_text())["microns_per_pixel"]
MPP = cfg.get("segmentation_defaults", {}).get("mpp", 0.5)
SC = mpp_full / MPP                                   # full-res px -> label px
tiles_meta = json.loads((DD / "manual_tiles_in_HE.json").read_text())
pos2 = pd.read_parquet(D / "binned_outputs/square_002um/spatial/tissue_positions.parquet").set_index("barcode")


def crop_box(td):
    for arm in ("enact_area_exp4um", "bin2cell", "enact_area"):
        p = td / arm / "units.h5ad"
        if p.exists():
            u = ad.read_h5ad(p, backed="r"); b = u.uns["hdbench_crop"]["he_crop_box_fullres"]; u.file.close()
            return [int(v) for v in b]


def match(gt, pr):
    """one-to-one greedy IoU matching between two label images -> (ious of matches, n_gt, n_pr)"""
    m = (gt > 0) | (pr > 0)
    g, p = gt[m], pr[m]
    gi, gl = np.unique(g, return_inverse=True); pi, pl = np.unique(p, return_inverse=True)
    C = sp.coo_matrix((np.ones(len(g)), (gl, pl)), shape=(len(gi), len(pi))).tocsr()
    ga = np.asarray(C.sum(1)).ravel(); pa = np.asarray(C.sum(0)).ravel()
    C = C.tocoo(); keep = (gi[C.row] > 0) & (pi[C.col] > 0)
    r, c, inter = C.row[keep], C.col[keep], C.data[keep]
    iou = inter / (ga[r] + pa[c] - inter)
    order = np.argsort(-iou); used_g, used_p, ious = set(), set(), []
    for k in order:
        if iou[k] < 0.1:
            break
        if r[k] in used_g or c[k] in used_p:
            continue
        used_g.add(r[k]); used_p.add(c[k]); ious.append(iou[k])
    return np.array(ious), int((gi > 0).sum()), int((pi > 0).sum())


rows = []
tdirs = sorted((WD / "tiles").glob("tile_*"))
for name, t in tiles_meta.items():
    x0, y0, size = t["x0"], t["y0"], t["size"]
    # host = whole-slide tile whose H&E crop overlaps the field most (fields can straddle tile borders);
    # evaluation is restricted to the overlap, minus a 10 um margin at the crop border
    best = None
    for td in tdirs:
        b = crop_box(td)
        if not b:
            continue
        ix = max(0, min(b[2], x0 + size) - max(b[0], x0)); iy = max(0, min(b[3], y0 + size) - max(b[1], y0))
        if best is None or ix * iy > best[0]:
            best = (ix * iy, td, b)
    if best is None or best[0] == 0:
        print(name, "no overlapping tile; skipped"); continue
    _, host, box = best
    lab_he = sp.load_npz(host / "_labels/he.npz").toarray()
    r0, c0 = int((y0 - box[1]) * SC), int((x0 - box[0]) * SC)
    n = int(size * SC)
    gt_full = np.zeros((n, n), np.int32)
    js = json.loads((DD / "manual_segmentation" / t["json"]).read_text())
    for i, shp in enumerate(js["shapes"], 1):
        pts = np.asarray(shp["points"], float) * SC
        rr, cc = draw_polygon(pts[:, 1], pts[:, 0], shape=gt_full.shape)
        gt_full[rr, cc] = i
    # valid window inside both the field and the host label image (10 um margin from the crop edge)
    mg = int(10 / MPP)
    va = (max(0, mg - r0), min(n, lab_he.shape[0] - mg - r0), max(0, mg - c0), min(n, lab_he.shape[1] - mg - c0))
    gt = np.zeros_like(gt_full); gt[va[0]:va[1], va[2]:va[3]] = gt_full[va[0]:va[1], va[2]:va[3]]
    frac_eval = float((va[1] - va[0]) * (va[3] - va[2]) / n / n)

    def crop_pred(L):
        out = np.zeros((n, n), L.dtype)
        rs, re_ = max(r0, 0), min(r0 + n, L.shape[0]); cs, ce = max(c0, 0), min(c0 + n, L.shape[1])
        out[rs - r0:re_ - r0, cs - c0:ce - c0] = L[rs:re_, cs:ce]
        m = np.zeros_like(out); m[va[0]:va[1], va[2]:va[3]] = out[va[0]:va[1], va[2]:va[3]]
        return m
    preds = {"StarDist nuclei": crop_pred(lab_he)}
    exp = host / "_labels/he_expanded_4um.npz"
    if exp.exists():
        preds["ENACT nuclei + 4 um"] = crop_pred(sp.load_npz(exp).toarray())
    b2l = host / "bin2cell/work/bin_labels_bin2cell.parquet"
    if b2l.exists():
        bl = pd.read_parquet(b2l); lab = bl.iloc[:, 0].astype(int)
        pp = pos2.reindex(bl.index)
        bx = ((pp.pxl_col_in_fullres.to_numpy() - box[0]) * SC) - c0
        by = ((pp.pxl_row_in_fullres.to_numpy() - box[1]) * SC) - r0
        R = np.zeros((n, n), np.int64)
        ok = (bx >= -2) & (bx < n + 2) & (by >= -2) & (by < n + 2) & (lab.to_numpy() > 0)
        for dy in range(-2, 2):
            for dx in range(-2, 2):
                yy = np.clip(np.rint(by[ok]).astype(int) + dy, 0, n - 1); xx = np.clip(np.rint(bx[ok]).astype(int) + dx, 0, n - 1)
                R[yy, xx] = lab.to_numpy()[ok]
        m_ = np.zeros_like(R); m_[va[0]:va[1], va[2]:va[3]] = R[va[0]:va[1], va[2]:va[3]]
        preds["Bin2cell cells"] = m_
    for meth, pr in preds.items():
        ious, ng, npr = match(gt, pr)
        area_pr = np.bincount(pr[pr > 0].ravel())
        row = dict(field=name, method=meth, frac_field_evaluated=frac_eval, n_manual=ng, n_pred=npr,
                   median_area_manual_um2=float(np.median(np.bincount(gt[gt > 0].ravel())[1:][np.bincount(gt[gt > 0].ravel())[1:] > 0])) * MPP ** 2,
                   median_area_pred_um2=float(np.median(area_pr[area_pr > 0])) * MPP ** 2 if area_pr.size else np.nan,
                   mean_iou_matched=float(ious.mean()) if len(ious) else np.nan)
        for th in (0.5, 0.3):
            tp = int((ious >= th).sum())
            pr_, rc_ = tp / max(npr, 1), tp / max(ng, 1)
            row.update({f"precision@{th}": pr_, f"recall@{th}": rc_, f"F1@{th}": 2 * pr_ * rc_ / max(pr_ + rc_, 1e-9)})
        rows.append(row); print(row, flush=True)
pd.DataFrame(rows).to_csv(OUT / "segmentation_vs_manual.csv", index=False)
print("done")
