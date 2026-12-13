import numpy as np, scipy.sparse as sp, pandas as pd
from hdbench import assign as A

class _Fake:  # minimal object with .obs/.obsm for sample_bins
    def __init__(self, obs, obsm): self.obs, self.obsm = obs, obsm

def _grid(n=40, pitch=8.0, rot_deg=4.0):
    rr, cc = np.mgrid[0:n, 0:n]
    r, c = rr.ravel(), cc.ravel()
    th = np.deg2rad(rot_deg); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    xy = (np.column_stack([c, r]) * pitch) @ R.T + np.array([60.0, 70.0])
    obs = pd.DataFrame({"array_row": r, "array_col": c})
    return _Fake(obs, {"spatial_cropped_150_buffer": xy}), xy

def _label_img(shape, discs):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    img = np.zeros(shape, int)
    for i, (cx, cy, rad) in enumerate(discs, 1):
        img[(xx - cx) ** 2 + (yy - cy) ** 2 <= rad ** 2] = i * 7  # non-contiguous ids on purpose
    return img

def test_affine_and_overlap():
    ad, xy = _grid()
    B = A.fit_bin_affine(ad.obs.array_col, ad.obs.array_row, xy)
    assert np.allclose(np.linalg.norm(B[:2], axis=1), 8.0, atol=1e-6)
    img = _label_img((420, 420), [(150, 160, 30), (210, 170, 30)])
    s = A.sample_bins(ad, A.array_label_sampler(img), n_sub=3)
    ov, ids = A.overlap_from_samples(s)
    assert list(ids) == [7, 14]
    assert ov.sum(axis=1).max() <= 1 + 1e-9
    assert (np.diff(ov.indptr) > 1).sum() > 0            # some bins are shared
    assert np.isclose(ov.max(), 1.0)                      # fully-covered bins exist

def _toy():
    # 2 cells; bins 0-3 unique to cell0 (gene A), 4-7 unique to cell1 (gene B), bin 8 shared 70/30
    ov = sp.lil_matrix((9, 2))
    ov[:4, 0] = 1; ov[4:8, 1] = 1; ov[8, 0] = 0.7 / 1; ov[8, 1] = 0.3
    X = sp.lil_matrix((9, 3)); X[:4, 0] = 5; X[4:8, 1] = 5; X[8, 0] = 10; X[8, 1] = 10; X[8, 2] = 4
    return ov.tocsr(), X.tocsr()

def test_toy_methods():
    ov, X = _toy()
    n, _ = A.assign_bins_to_cells(X, ov, "naive"); n = n.toarray()
    assert np.allclose(n, [[20, 0, 0], [0, 20, 0]])
    g, _ = A.assign_bins_to_cells(X, ov, "weighted_by_gene"); g = g.toarray()
    # gene A only seen in cell0's unique bins -> all shared A to cell0; gene B -> cell1;
    # gene C unseen anywhere -> falls back to the 70/30 area split
    assert np.allclose(g, [[20 + 10, 0, 4 * 0.7], [0, 20 + 10, 4 * 0.3]]), g
    c, _ = A.assign_bins_to_cells(X, ov, "weighted_by_cluster", n_clusters=2); c = c.toarray()
    # <10 cells -> single cluster -> identical profiles -> 50/50 split of the shared bin
    assert np.allclose(c, [[25, 5, 2.8], [5, 25, 1.2]]), c  # gene C unseen -> area fallback

def test_cluster_two_types():
    # 40 cells, two types with disjoint markers; every shared bin pairs an A cell with a B cell
    C = 40; rng = np.random.default_rng(1)
    rows, cols, vals, orows, ocols, ovals = [], [], [], [], [], []
    b = 0
    for cell in range(C):
        for _ in range(6):                                  # 6 unique bins per cell
            g = 0 if cell < 20 else 1
            rows += [b, b]; cols += [g, 2 + rng.integers(0, 3)]; vals += [rng.integers(3, 8), 1]
            orows.append(b); ocols.append(cell); ovals.append(1.0); b += 1
    for i in range(20):                                     # shared bin A_i / B_i
        rows += [b, b]; cols += [0, 1]; vals += [6, 6]
        orows += [b, b]; ocols += [i, 20 + i]; ovals += [0.5, 0.5]; b += 1
    X = sp.csr_matrix((vals, (rows, cols)), shape=(b, 5), dtype=float)
    ov = sp.csr_matrix((ovals, (orows, ocols)), shape=(b, C))
    for m in ("weighted_by_gene", "weighted_by_cluster"):
        out, _ = A.assign_bins_to_cells(X, ov, m, n_clusters=2); out = out.toarray()
        naive, _ = A.assign_bins_to_cells(X, ov, "naive"); naive = naive.toarray()
        extra = out - naive
        assert np.allclose(extra[:20, 1], 0) and np.allclose(extra[20:, 0], 0), m   # no leakage of the wrong marker
        assert np.allclose(extra[:20, 0], 6) and np.allclose(extra[20:, 1], 6), m
        assert np.isclose(out.sum(), X.sum())

def test_area_exact():
    ov, X = _toy()
    a, _ = A.assign_bins_to_cells(X, ov, "weighted_by_area"); a = a.toarray()
    # shared bin: gene0 10 -> 7/3, gene1 10 -> 7/3, gene2 4 -> 2.8/1.2
    assert np.allclose(a, [[20 + 7, 7, 2.8], [3, 20 + 3, 1.2]]), a

def test_conservation_random():
    rng = np.random.default_rng(0)
    ad, xy = _grid(60)
    img = _label_img((560, 560), [(100 + 55 * i, 120 + 50 * j, 22 + (i + j) % 3 * 4) for i in range(7) for j in range(8)])
    s = A.sample_bins(ad, A.array_label_sampler(img), n_sub=4)
    ov, ids = A.overlap_from_samples(s)
    X = sp.csr_matrix(rng.poisson(0.3, (3600, 120)).astype(float))
    touch = np.diff(ov.indptr) > 0
    for m in A.METHODS:
        c, info = A.assign_bins_to_cells(X, ov, m, n_clusters=3)
        want = X[touch].sum() if m != "naive" else X[np.diff(ov.indptr) == 1].sum()
        assert np.isclose(c.sum(), want, rtol=1e-5), (m, c.sum(), want)
        assert c.shape == (len(ids), 120) and c.min() >= 0
    assert info["frac_shared"] > 0
