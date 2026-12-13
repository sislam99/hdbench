import sys, types
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy import stats
from sklearn.metrics import adjusted_rand_score as ARI

from pathlib import Path
_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here.parent)); sys.path.insert(0, str(_here))
import fake_anndata
sys.modules["anndata"] = fake_anndata        # tests only
AD = fake_anndata.AnnData

from hdbench import tf as TF, metaspot as MS, domains as DM, segment as SG, qc as QC, assign as A


def _tissue(n=36, n_dom=3, G=150, seed=0, depth=6.0):
    """Grid of units with 3 vertical-stripe domains; domain-specific gene programs."""
    rng = np.random.default_rng(seed)
    rr, cc = np.mgrid[0:n, 0:n]; r, c = rr.ravel(), cc.ravel()
    dom = np.minimum(c // (n // n_dom), n_dom - 1)
    prog = rng.gamma(2.0, 1.0, (n_dom, G)); prog[:, :] *= (rng.random((n_dom, G)) < 0.4)
    lam = depth * prog[dom] / prog[dom].sum(1, keepdims=True) * 30 + 0.05
    X = sp.csr_matrix(rng.poisson(lam).astype(float))
    obs = pd.DataFrame({"dom": dom.astype(str), "array_row": r, "array_col": c}, index=[f"u{i}" for i in range(len(r))])
    var = pd.DataFrame(index=[f"G{i}" for i in range(G)])
    ad = AD(X, obs, var, obsm={"spatial": np.column_stack([c, r]).astype(float) * 10.0 + 5.0})
    ad.layers["counts"] = X.copy()
    ad.obsm["pixel_feat"] = (np.column_stack([dom, dom * 0.5, np.zeros(len(dom))]) * 20 + rng.normal(0, 3, (len(dom), 3)))
    return ad, dom


# ------------------------------------------------------------------ TF
def test_ulm_matches_pearson_t():
    rng = np.random.default_rng(1)
    G, n = 300, 25
    genes = [f"G{i}" for i in range(G)]
    rows = []
    for t in range(6):
        tg = rng.choice(G, 25, replace=False)
        rows += [(f"TF{t}", genes[g], rng.choice([-1.0, 1.0])) for g in tg]
    net = pd.DataFrame(rows, columns=["source", "target", "weight"])
    X = sp.csr_matrix(rng.poisson(2.0, (n, G)).astype(float))
    for universe in ("targets", "all"):
        S, tfs, nt = TF.ulm_scores(X, genes, net, min_n=5, universe=universe)
        used = pd.Index(net.target.unique()) if universe == "targets" else pd.Index(genes)
        _check_ulm(S, tfs, X, genes, net, used)


def _check_ulm(S, tfs, X, genes, net, used):
    cols = pd.Index(genes).get_indexer(used)
    Xd = X.toarray()[:, cols]
    for j in (0, 3):
        w = pd.Series(net[net.source == tfs[j]].set_index("target").weight).reindex(used).fillna(0).to_numpy()
        for i in (0, 7, 20):
            r = stats.pearsonr(Xd[i], w)[0]
            want = r * np.sqrt((len(used) - 2) / (1 - r**2))
            assert abs(S[i, j] - want) < 1e-3, (S[i, j], want)


def test_infer_tf_activity_recovers_domain_tf():
    ad, dom = _tissue()
    genes = list(ad.var_names)
    # TF_d regulates genes enriched in domain d  (take top genes of that domain's mean expression)
    Xn = ad.X.toarray(); rows = []
    for d in range(3):
        mu = Xn[dom == d].mean(0) - Xn[dom != d].mean(0)
        for g in np.argsort(mu)[::-1][:20]: rows.append((f"TF{d}", genes[g], 1.0))
    net = pd.DataFrame(rows, columns=["source", "target", "weight"])
    tf = TF.infer_tf_activity(ad, net=net, min_n=5)
    assert tf.X.shape == (ad.n_obs, 3) and "tf_ulm" in ad.obsm
    m = TF.tf_by_group(tf, "dom")
    for d in range(3):
        assert m.loc[f"TF{d}"].idxmax() == str(d)
    I = TF.morans_i(tf.X, tf.obsm["spatial"])
    assert (I > 0.5).all(), I      # domain-structured activity is strongly spatially autocorrelated
    rnd = TF.morans_i(np.random.default_rng(0).normal(size=(ad.n_obs, 3)), tf.obsm["spatial"])
    assert np.abs(rnd).max() < 0.1


# ------------------------------------------------------------------ metaspots
def _check_ms(ms, ad, gamma):
    assert np.isclose(ms.X.sum(), ad.layers["counts"].sum())             # raw counts conserved
    assert ms.obs["n_units"].sum() == ad.n_obs
    assert abs(ms.n_obs - ad.n_obs / gamma) <= 0.1 * ad.n_obs / gamma + 3
    assert (ms.layers["counts"].toarray() >= 0).all()

def test_metaspots_all_methods_ward():
    ad, dom = _tissue()
    X0 = ad.X.copy()
    for method in ("spatial", "superspot", "morph"):
        ms = MS.make_metaspots(ad, method=method, gamma=4, clustering="ward", k=8)
        _check_ms(ms, ad, 4)
        assert (ad.X != X0).nnz == 0          # input untouched
        assert ms.uns["metaspot"]["gamma_effective"] > 3
    # expression-aware methods give purer metaspots than spatial-only
    def purity(ms_):
        lab = ad.obs["metaspot"].astype(int).to_numpy()
        return np.mean([np.bincount(dom[lab == g]).max() / (lab == g).sum() for g in np.unique(lab)])
    MS.make_metaspots(ad, "spatial", 6, clustering="ward"); p_sp = purity(None)
    MS.make_metaspots(ad, "superspot", 6, clustering="ward"); p_ss = purity(None)
    assert p_ss >= p_sp - 0.02

def test_metaspots_split_by_annotation_is_pure_and_connected():
    ad, dom = _tissue()
    ms = MS.make_metaspots(ad, "spatial", 6, clustering="ward", split_by="dom")
    lab = ad.obs["metaspot"].astype(int).to_numpy()
    for g in np.unique(lab):
        assert len(np.unique(dom[lab == g])) == 1                      # pure
    assert ms.uns["metaspot"]["gamma_effective"] <= 6.0 + 1e-9         # splitting can only lower gamma
    _check_ms(ms, ad, ms.uns["metaspot"]["gamma_effective"])

def test_metaspots_graph_clustering_needs_igraph_message():
    ad, _ = _tissue(n=12)
    try:
        import igraph  # noqa
        return
    except ImportError:
        pass
    try:
        MS.make_metaspots(ad, "superspot", 4, clustering="walktrap")
        assert False
    except ImportError as e:
        assert "igraph" in str(e)

def test_edge_weights_and_dropping():
    a = np.array([0, 1, 2, 3]); b = np.array([1, 2, 3, 4]); d = np.array([1., 1, 1, 5.])
    assert MS.drop_longest(a, b, d, 0.25).tolist() == [True, True, True, False]
    pcs = np.array([[0., 0], [0, 1], [0, 2], [5, 5], [5, 6]])
    w = MS.edge_weights(a, b, pcs=pcs)
    assert w[2] < w[0] and (w > 0).all() and w.max() <= 1


# ------------------------------------------------------------------ domains
def test_domains_recover_stripes():
    ad, dom = _tissue(n=40, depth=3.0)
    for method in ("kmeans", "ward"):
        DM.find_domains(ad, method=method, n_domains=3)
        assert ARI(dom, ad.obs["domain"].to_numpy()) > 0.8, method
    DM.find_domains(ad, method="ward", n_domains=3, morph_key="pixel_feat")
    assert ARI(dom, ad.obs["domain"].to_numpy()) > 0.8

def test_resolution_search_hits_target():
    fn = lambda res: np.arange(1000) // max(1, int(1000 / (3 + 20 * res)))
    res, lab = DM.search_resolution(fn, 8)
    assert abs(len(np.unique(lab)) - 8) <= 1

def test_domains_on_metaspots():
    ad, dom = _tissue(n=40, depth=3.0)
    ms = MS.make_metaspots(ad, "superspot", 4, clustering="ward")
    DM.find_domains(ms, method="ward", n_domains=3, k=10)
    lab = ad.obs["metaspot"].astype(int).to_numpy()
    ms_dom = np.array([np.bincount(dom[lab == g]).argmax() for g in range(ms.n_obs)])
    assert ARI(ms_dom, ms.obs["domain"].to_numpy()) > 0.75


# ------------------------------------------------------------------ segment helpers
def test_grid_units_and_enact_cells():
    ad, dom = _tissue(n=40)
    g = SG.segment_cells(ad, method="grid", bin_um=8)               # 4x4 pooling of the toy 'bins'
    assert g.n_obs == 100 and np.isclose(g.X.sum(), ad.X.sum()) and (g.obs["n_bins"] == 16).all()
    # ENACT-style cells from label samples
    class F:  # fake bins with affine-consistent coordinates
        pass
    n = 40; rr, cc = np.mgrid[0:n, 0:n]
    ad2 = ad.copy(); ad2.obsm["spatial_cropped_150_buffer"] = ad2.obsm["spatial"].copy()
    yy, xx = np.mgrid[0:420, 0:420]; img = np.zeros((420, 420), int)
    for k, (cx, cy) in enumerate([(100, 100), (160, 100), (100, 200), (250, 250)], 1):
        img[(xx - cx) ** 2 + (yy - cy) ** 2 <= 26 ** 2] = k
    s = A.sample_bins(ad2, A.array_label_sampler(img), n_sub=3)
    cells = SG.cells_from_samples(ad2, s, "weighted_by_area")
    assert cells.n_obs == 4 and (cells.obs["n_bins"] > 5).all()
    cx = cells.obsm["spatial"]; assert abs(cx[0, 0] - 100) < 8 and abs(cx[0, 1] - 100) < 8
    cells2 = SG._finalize(cells, ad2, 1)
    assert "counts" in cells2.layers
    q = QC.unit_qc(cells2, "enact_area"); assert q["n_units"] == 4


def test_enact_cells_respect_destriped_layer():
    ad, _ = _tissue(n=40)
    ad.obsm["spatial_cropped_150_buffer"] = ad.obsm["spatial"].copy()
    ad.layers["destriped"] = ad.X * 2.0
    yy, xx = np.mgrid[0:420, 0:420]; img = np.zeros((420, 420), int)
    img[(xx - 100) ** 2 + (yy - 100) ** 2 <= 26 ** 2] = 1
    s = A.sample_bins(ad, A.array_label_sampler(img), n_sub=3)
    raw = SG.cells_from_samples(ad, s, "weighted_by_area")
    des = SG.cells_from_samples(ad, s, "weighted_by_area", layer="destriped")
    assert np.isclose(des.X.sum(), 2 * raw.X.sum())
