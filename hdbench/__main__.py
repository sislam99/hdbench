import argparse

import yaml


def main():
    p = argparse.ArgumentParser(prog="hdbench")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the segmentation x metaspot x (TF, domains) grid")
    r.add_argument("config")
    r.add_argument("--arms", nargs="*", default=None, help="only these segmentation arms")
    r.add_argument("--windows", nargs="*", default=None, help="only these windows (multi-window configs)")
    t = sub.add_parser("tiles", help="whole slide: process tissue tiles (resumable; --tile N for one array task)")
    t.add_argument("config"); t.add_argument("--tile", type=int, default=None)
    t.add_argument("--list", action="store_true", help="only print the number of tissue tiles")
    s_ = sub.add_parser("stitch", help="whole slide: merge tiles, then domains + ligand-receptor on the slide")
    s_.add_argument("config")
    a_ = sub.add_parser("advise", help="median genes per unit and the recommended pooling level")
    a_.add_argument("h5ad")
    m_ = sub.add_parser("plot", help="map a TF activity or an obs column (e.g. domain) of a units/metaspots .h5ad")
    m_.add_argument("h5ad"); m_.add_argument("key"); m_.add_argument("-o", "--out", required=True)
    args = p.parse_args()
    if args.cmd in ("advise", "plot"):
        import anndata as ad
        a = ad.read_h5ad(args.h5ad)
        if args.cmd == "advise":
            from .advise import recommend_pooling
            for k, v in recommend_pooling(a).items():
                print(f"{k:28s} {v if isinstance(v, str) else round(v, 1)}")
        else:
            from .plotting import plot_units
            plot_units(a, args.key, out=args.out); print("saved", args.out)
        return
    if args.cmd in ("tiles", "stitch"):
        from . import tiles as T

        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        if args.cmd == "stitch":
            T.stitch(cfg); return
        tl = T.tissue_tiles(cfg["data"]["path"], cfg["data"].get("resolution", "square_002um"),
                            cfg["tiles"].get("size", 600), cfg["tiles"].get("overlap", 40), cfg["tiles"].get("min_tissue", 0.05),
                            cfg["tiles"].get("region"))
        if args.list:
            print(len(tl)); return
        for i in ([args.tile] if args.tile is not None else range(len(tl))):
            T.run_tile(cfg, i)
        return
    if args.cmd == "run":
        from .pipeline import run

        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        if "windows" in cfg:                       # one sub-run per window: <workdir>/<window>/...
            import copy
            base = cfg["workdir"]
            for wname, win in cfg["windows"].items():
                if args.windows and wname not in args.windows:
                    continue
                c = copy.deepcopy(cfg); c.pop("windows")
                c["workdir"] = f"{base}/{wname}"; c["data"]["crop"] = win
                print(f"===== window {wname} =====", flush=True)
                print(run(c, arms=args.arms).to_string(), flush=True)
        else:
            print(run(cfg, arms=args.arms).to_string())


if __name__ == "__main__":
    main()
