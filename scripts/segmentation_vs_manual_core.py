"""shared IoU matching for segmentation benchmarks"""
import numpy as np
import scipy.sparse as sp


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

