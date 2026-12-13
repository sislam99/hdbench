"""Minimal AnnData stand-in so the wrappers can be exercised where `anndata` is not
installed (tests only; real runs use the real package)."""
import copy
import numpy as np
import pandas as pd
import scipy.sparse as sp


class AnnData:
    def __init__(self, X=None, obs=None, var=None, obsm=None, layers=None, uns=None):
        self.X = X
        n, g = X.shape
        self.obs = obs if obs is not None else pd.DataFrame(index=[str(i) for i in range(n)])
        self.var = var if var is not None else pd.DataFrame(index=[f"g{i}" for i in range(g)])
        self.obsm, self.layers, self.uns = dict(obsm or {}), dict(layers or {}), dict(uns or {})

    n_obs = property(lambda s: s.X.shape[0])
    n_vars = property(lambda s: s.X.shape[1])
    obs_names = property(lambda s: s.obs.index)
    var_names = property(lambda s: s.var.index)

    def copy(self):
        return copy.deepcopy(self)

    def __getitem__(self, m):
        m = np.asarray(m)
        idx = np.where(m)[0] if m.dtype == bool else m
        new = AnnData(self.X[idx], self.obs.iloc[idx].copy(), self.var.copy(),
                      {k: v[idx] for k, v in self.obsm.items()}, {k: v[idx] for k, v in self.layers.items()},
                      copy.deepcopy(self.uns))
        return new
