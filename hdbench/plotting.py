"""Quick maps of unit-level values (TF activity, domains) for checking a run."""
from pathlib import Path

import numpy as np


def plot_units(adata, key, out=None, s=None, cmap=None, title=None):
    """Scatter units at their spatial position coloured by `key`: an obs column (categorical -> domains) or a TF
    name in obsm['tf_ulm'].  Saves to `out` when given; returns the matplotlib figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    xy = np.asarray(adata.obsm["spatial"])[:, :2]
    fig, ax = plt.subplots(figsize=(5, 5))
    s = s if s is not None else max(0.2, 2e4 / max(adata.n_obs, 1))
    if key in adata.obs:
        v = adata.obs[key]
        if not pd.api.types.is_numeric_dtype(v):
            cats = pd.Categorical(v); pal = plt.cm.tab20(np.arange(len(cats.categories)) % 20)
            ax.scatter(xy[:, 0], xy[:, 1], c=pal[cats.codes], s=s, lw=0)
            ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=pal[i], label=str(c)) for i, c in enumerate(cats.categories)],
                      fontsize=6, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
        else:
            sc = ax.scatter(xy[:, 0], xy[:, 1], c=v, s=s, lw=0, cmap=cmap or "viridis"); fig.colorbar(sc, ax=ax, shrink=0.6)
    else:
        names = list(adata.uns["tf_ulm_names"]); v = np.asarray(adata.obsm["tf_ulm"])[:, names.index(key)]
        lo, hi = np.percentile(v, [2, 98])
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=v, s=s, lw=0, cmap=cmap or "magma", vmin=lo, vmax=hi)
        fig.colorbar(sc, ax=ax, shrink=0.6, label=f"{key} activity (ULM t)")
    ax.set_aspect("equal"); ax.invert_yaxis(); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title or key)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True); fig.savefig(out, dpi=200, bbox_inches="tight")
    return fig
