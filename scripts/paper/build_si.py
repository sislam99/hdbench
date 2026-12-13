"""Assemble the Supplementary Information: ordered figures with captions + one Excel workbook of tables.

python scripts/paper/build_si.py
"""
import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd

from style import HB, ROOT, RUNS, SLIDES

SI = HB / "paper/SI"; SI.mkdir(parents=True, exist_ok=True)
SUP = RUNS / "supplementary"; ADD = RUNS / "additions"


def caps_from(md):
    out = {}
    if Path(md).exists():
        for m in re.finditer(r"`([^`]+\.png)` — (.+?)(?=\n\n`|\Z)", Path(md).read_text(), re.S):
            out[m.group(1)] = m.group(2).strip()
    return out


CAP = {**caps_from(SUP / "captions.md"), **caps_from(ADD / "captions.md")}
CAP["Fig_tumour_vs_normal.png"] = (RUNS / "tumour_normal/Fig_tumour_vs_normal_caption.md").read_text().strip()
CAP["Fig_patients.png"] = "**Supplementary Figure | Replication across three colorectal tumours.** Depth, cell-type accuracy from TF activity, scRNA fidelity and marker-TF AUROC per segmentation strategy, and SuperSpot − spatial differences at γ = 2 and γ = 5, for CRC P1, P2 and P5 (whole slides). In **h**, line colour = slide and symbol fill = unit level (grey: cells; light blue: SuperSpot γ = 2; dark blue: γ = 5)."
CAP["Fig_depth_rule.png"] = (RUNS / "depth/Fig_depth_rule_caption.md").read_text().strip()
ORDER = [  # (source file, supports main figure)
    (SUP / "S_domains_all_windows.png", "Fig 2"), (RUNS / "patients/Fig_patients.png", "Fig 2"),
    (SUP / "S_tonsil_PAX5.png", "Fig 3"), (SUP / "S_tonsil_SPIB.png", "Fig 3"), (SUP / "S_spatch_CDX2.png", "Fig 3"),
    (SUP / "S_spatch_TWIST1.png", "Fig 3"), (SUP / "S_spatch_SPI1.png", "Fig 3"), (SUP / "S_crc_MYC.png", "Fig 3"),
    (SUP / "S_crc_TWIST1.png", "Fig 3"), (RUNS / "depth/Fig_depth_rule.png", "Fig 4"), (ADD / "Fig_depth_downsampling.png", "Fig 4"),
    (SUP / "S_patients_delta_heatmap.png", "Fig 5"), (ADD / "S_bootstrap_superspot.png", "Fig 5"), (ADD / "Fig_banksy.png", "Fig 5"),
    (SUP / "S_patients_domains.png", "Fig 5"), (SUP / "S_spatch_domains.png", "Fig 5"),
    (RUNS / "tumour_normal/Fig_tumour_vs_normal.png", "Fig 6"), (SUP / "S_P5_tumour_vs_normal_maps.png", "Fig 6"),
    (SUP / "S_edge_zooms.png", "Fig 6"), (SUP / "S_crc_SPI1.png", "Fig 6"), (SUP / "S_crc_IRF1.png", "Fig 6"),
    (SUP / "S_crc_SPP1-CD44.png", "Fig 6"), (SUP / "S_tonsil_CXCL13-CXCR5.png", "Fig 6"), (SUP / "S_P5_graining.png", "Fig 6"),
    (ADD / "S_perm_regulons.png", "Fig 2–3")]
ORDER = [ORDER[i - 1] for i in (2, 3, 4, 5, 6, 7, 8, 9, 23, 25, 10, 11, 12, 13, 14, 1, 15, 16, 18, 17, 19, 20, 21, 22, 24)]  # 8 Dec 2026: numbered by first citation
lines = ["# Supplementary Figures\n"]
for i, (f, supp) in enumerate(ORDER, 1):
    if not f.exists():
        print("missing", f); continue
    dst = SI / f"Figure_S{i:02d}.png"; shutil.copy(f, dst)
    cap = CAP.get(f.name, "").replace("**Supplementary Figure |", f"**Figure S{i} |").replace("**Figure |", f"**Figure S{i} |")
    lines.append(f"## Figure S{i} (supports main {supp})\n\n![]({dst.name})\n\n{cap}\n")
if "--captions" in sys.argv:   # since 12 Dec 2026 the legends are edited in the SI document and paper/SI/Supplementary_Figures.md is exported from it
    (SI / "Supplementary_Figures.md").write_text("\n".join(lines))

if "--tables" not in sys.argv:   # tables were renumbered by hand on 8 Dec 2026 (see paper/SI_old_numbering); rebuild them only on request
    sys.exit(0)
# ------------------------------------------------------------------ tables
T = {}
T["S1_datasets"] = pd.DataFrame([
    ["CRC P2", "Colorectal adenocarcinoma, FFPE", "10x Genomics (Oliveira et al. 2025)", "Pathologist annotation (SpaceHack 2023, Zenodo 11402686); RCTD; Chromium Flex scRNA (GSE280318)"],
    ["CRC P1", "Colorectal adenocarcinoma, FFPE", "10x Genomics (Oliveira et al. 2025)", "RCTD compartments; Chromium Flex scRNA"],
    ["CRC P5", "Colorectal adenocarcinoma, FFPE", "10x Genomics (Oliveira et al. 2025)", "RCTD compartments; Chromium Flex scRNA"],
    ["Normal P5", "Normal colon, same patient as CRC P5", "10x Genomics (Oliveira et al. 2025)", "Epithelial-edge analysis only"],
    ["Tonsil", "Human tonsil, fresh frozen", "10x Genomics dataset with same-section IF", "IF: CD20, CD45, αSMA, DAPI"],
    ["SPATCH colon", "Colon adenocarcinoma, FFPE", "Ren et al. 2025 (SPATCH)", "Adjacent-section CODEX (16-plex), niches; 7,052 hand-drawn nuclei"]],
    columns=["Slide", "Tissue", "Source", "Orthogonal reference"])
for n, p in SLIDES.items():
    m = pd.read_csv(p / "metrics.csv"); m.insert(0, "slide", n); T.setdefault("M", []).append(m)
    b = pd.read_csv(p / "bootstrap_metrics.csv"); b.insert(0, "slide", n); T.setdefault("B", []).append(b)
    d = pd.read_csv(p / "bootstrap_deltas.csv"); d.insert(0, "slide", n); T.setdefault("S4_paired_differences_95CI", []).append(d)
    k = pd.read_csv(p / "banksy_metrics.csv"); k.insert(0, "slide", n); T.setdefault("S7_domains_BANKSY", []).append(k)
for k in ("M", "B", "S4_paired_differences_95CI", "S7_domains_BANKSY"):
    T[k] = pd.concat(T[k], ignore_index=True)
# S3: all metrics, with the bootstrap 95 % interval next to each bootstrapped metric (12 Dec 2026: old S4 merged in).
# The two balanced accuracies are re-estimated on the bootstrap's fixed bin sample, so their bootstrap point estimate is kept as *_boot.
M, B = T.pop("M"), T.pop("B"); K = ["slide", "arm", "set"]
for met in B.metric.unique():
    q = B[B.metric == met][K + ["value", "lo", "hi"]]
    chk = M[K + [met]].merge(q, on=K).dropna()
    ren = {"lo": met + "_lo", "hi": met + "_hi"}
    if not np.allclose(chk[met], chk["value"], atol=1e-6):
        ren = {"value": met + "_boot", **ren}
    add = list(ren.values()); M = M.merge(q[K + list(ren)].rename(columns=ren), on=K, how="left")
    cols = [c for c in M.columns if c not in add]; i = cols.index(met); M = M[cols[:i + 1] + add + cols[i + 1:]]
T["S2_stardist_threshold"] = pd.read_csv(ROOT / "hd_spatch_coad/stardist_threshold_vs_manual.csv")
T["S3_metrics_all_95CI"] = M
T["S5_regulon_permutation"] = pd.read_csv(ADD / "perm_regulons_all.csv")
T["S6_depth_downsampling"] = pd.read_csv(ADD / "depth_downsampling.csv")
T["S8_rim_permutation"] = pd.read_csv(ADD / "perm_rim.csv")
ORDER_T = ["S1_datasets", "S2_stardist_threshold", "S3_metrics_all_95CI", "S4_paired_differences_95CI", "S5_regulon_permutation",
           "S6_depth_downsampling", "S7_domains_BANKSY", "S8_rim_permutation"]
T = {k: T[k] for k in ORDER_T}
RT = {}   # runtime and memory: reviewer-only file, not in the SI (12 Dec 2026)
# runtime and memory per step (SLURM sacct records)
s = Path(os.environ.get("HDBENCH_SACCT", "sacct.txt"))   # sacct -P export of the cluster jobs (optional)
if s.exists():
    d = pd.read_csv(s, sep="|", header=None, names=["id", "name", "el", "sec", "state", "cpu", "rss"])
    main = d[~d.id.str.contains(r"\.")]; st = d[d.id.str.endswith(".batch")].copy(); st["id"] = st.id.str.replace(".batch", "", regex=False)

    def gb(x):
        if not isinstance(x, str) or not x:
            return None
        u = x[-1]; v = float(x[:-1]) if u in "KMG" else float(x)
        return v / 1024 ** 2 if u == "K" else v / 1024 if u == "M" else v
    st["GB"] = st.rss.map(gb); m = main.merge(st[["id", "GB"]], on="id", how="left")
    m = m[m.name.str.startswith("hdbench") & (m.state == "COMPLETED")]
    m["step"] = m.name.map({"hdbench": "tile / stitch", "hdbench_eval": "scoring", "hdbench_boot": "block bootstrap",
                            "hdbench_banksy": "BANKSY domains", "hdbench_perm": "regulon permutation", "hdbench_edge": "edge profiles"})
    m.loc[(m.name == "hdbench") & (m.cpu == 4) & (m.sec > 120), "step"] = "one 1.2 mm tile (4 arms, all unit sets, TF)"
    m.loc[(m.name == "hdbench") & (m.cpu == 8), "step"] = "stitch whole slide (domains, LR)"
    m = m[m.step.notna() & (m.step != "tile / stitch")]
    RT["Runtime_memory"] = m.groupby("step").agg(jobs=("id", "size"), median_minutes=("sec", lambda v: round(v.median() / 60, 1)),
                                                    max_minutes=("sec", lambda v: round(v.max() / 60, 1)), max_memory_GB=("GB", lambda v: round(v.max(), 1)),
                                                    cpus=("cpu", "max")).reset_index()
with pd.ExcelWriter(SI / "Supplementary_Tables.xlsx") as xw:
    for k, v in T.items():
        v.to_excel(xw, sheet_name=k[:31], index=False)
print("figures", len(ORDER), "tables", list(T))
if RT:
    (SI / "reviewer_only").mkdir(exist_ok=True)
    with pd.ExcelWriter(SI / "reviewer_only/Runtime_memory.xlsx") as xw:
        RT["Runtime_memory"].to_excel(xw, sheet_name="Runtime_memory", index=False)
    print(RT["Runtime_memory"])
