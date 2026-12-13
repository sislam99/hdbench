"""Config-driven grid:  segmentation arms x metaspot arms x (TF head, domain head).

Writes, for every arm,  <workdir>/<seg>/<unit>.h5ad  (units with obsm['tf_ulm'],
obs['domain']) and a single  <workdir>/manifest.csv  with intrinsic QC numbers and
per-step wall-clock seconds.  StarDist labels are cached once in <workdir>/_labels and
shared by every bin2cell / ENACT arm.  Evaluation against references
(Xenium/scRNA/pathology) is a separate, later step.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd


def load_bins(cfg: dict):
    """2 um bins for the configured window (memory-light reader when `crop` is set)."""
    from .io import read_visium_hd, read_visium_hd_window

    d = cfg["data"]
    if d.get("crop"):
        return read_visium_hd_window(d["path"], tuple(d["crop"]["rows"]), tuple(d["crop"]["cols"]),
                                     d.get("resolution", "square_002um"), d.get("image"))
    # whole slide: bin2cell loader + full image -> needs a lot of RAM
    return read_visium_hd(d["path"], d.get("resolution", "square_002um"), d.get("image"))


def run(cfg: dict, arms: list[str] | None = None):
    from . import add_morphology_features, find_domains, infer_tf_activity, make_metaspots, segment_cells, unit_qc
    from .io import slim_uns
    from .segment import scaled_he_crop

    wd = Path(cfg["workdir"]); wd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    bins = load_bins(cfg)
    if cfg["data"].get("image_type", "he") == "if":
        bins.uns["hdbench_image"] = {"type": "if", "nuclear_channel": int(cfg["data"].get("nuclear_channel", 0))}
    seg_defaults = cfg.get("segmentation_defaults", {})
    scaled_he_crop(bins, mpp=seg_defaults.get("mpp", 0.5))   # one H&E crop for every arm (morph features too)
    print(f"[bins] {bins.n_obs} bins x {bins.n_vars} genes ({time.time() - t0:.0f}s)")
    ms_cfg, tf_cfg, dom_cfg = cfg.get("metaspot", {}), cfg.get("tf", {}), cfg.get("domains", {})
    rows = []
    label_dir = str(wd / "_labels")

    for arm in cfg["segmentation_arms"]:
        arm = dict(arm); name = arm.pop("name")
        if arms and name not in arms:
            continue
        sd = wd / name; sd.mkdir(exist_ok=True)
        t0 = time.time()
        cells = segment_cells(bins.copy(), workdir=str(sd / "work"), label_dir=label_dir, **{**seg_defaults, **arm})
        t_seg = time.time() - t0
        print(f"[{name}] segmentation {t_seg:.0f}s -> {cells.n_obs} units")
        if "morph" in ms_cfg.get("methods", []):
            add_morphology_features(cells, window_um=ms_cfg.get("morph_window_um", 10.0))

        unit_sets = [("units", cells, t_seg)]
        for method in ms_cfg.get("methods", []):
            for gamma in ms_cfg.get("gammas", [5]):
                t0 = time.time()
                ms = make_metaspots(cells, method=method, gamma=gamma, k=ms_cfg.get("k", 8),
                                    clustering=ms_cfg.get("clustering", "walktrap"),
                                    split_by=ms_cfg.get("split_by"), seed=cfg.get("seed", 0),
                                    key_added=f"ms_{method}_g{gamma:g}")
                dt = time.time() - t0
                unit_sets.append((f"{method}_g{gamma:g}", ms, dt))
                print(f"[{name}] metaspot {method} gamma={gamma}: {ms.n_obs} ({dt:.0f}s)")

        for uname, u, t_build in unit_sets:
            t0 = time.time()
            infer_tf_activity(u, net=tf_cfg.get("net", "collectri"), organism=tf_cfg.get("organism", "human"),
                              min_n=tf_cfg.get("min_n", 5))
            t_tf = time.time() - t0; t0 = time.time()
            find_domains(u, method=dom_cfg.get("method", "leiden"), n_domains=dom_cfg.get("n_domains", 8),
                         k=dom_cfg.get("k", 15), morph_key=dom_cfg.get("morph_key"), seed=cfg.get("seed", 0))
            t_dom = time.time() - t0
            slim_uns(u).write_h5ad(sd / f"{uname}.h5ad")
            rows.append({"segmentation": name, "units": uname, **unit_qc(u), "n_domains": u.obs["domain"].nunique(),
                         "t_build_s": round(t_build, 1), "t_tf_s": round(t_tf, 1), "t_domains_s": round(t_dom, 1)})
            print(f"[{name}/{uname}] tf {t_tf:.1f}s domains {t_dom:.1f}s", flush=True)
        pd.DataFrame(rows).to_csv(wd / f"manifest{'_' + '_'.join(arms) if arms else ''}.csv", index=False)
    return pd.DataFrame(rows)
