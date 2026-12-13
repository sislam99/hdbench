# hdbench

**Visium HD from 2 µm bins to cells, metaspots and biology, with a benchmark to choose each step.**

![hdbench graphical abstract](docs/graphical_abstract.png)

hdbench reconstructs cells from Visium HD 2 µm bins, pools them into metaspots, and infers transcription-factor
(TF) activity, spatial domains and ligand–receptor signalling. Every step can be scored against orthogonal references
(pathology, immunofluorescence, CODEX, hand-drawn nuclei, matched scRNA).

```
2 µm bins ─► cells ──────────────► pooling ───────────────► readouts
             8 µm grid             single cells             TF activity (CollecTRI + ULM)
             Bin2cell              spatial pooling γ2/γ5     domains (Leiden, BANKSY)
             ENACT                 SuperSpot metaspots       ligand–receptor (local + Moran's I)
             ENACT + 4 µm
```

## Which settings should I use?

From five whole slides scored against orthogonal references (see link):

| choice | recommendation |
|---|---|
| StarDist probability threshold (H&E) | 0.1–0.3 (the Bin2cell default of 0.01 over-detects ~1.8×) |
| cell reconstruction | ENACT, area-weighted, + 4 µm nuclear expansion |
| pooling for cell types / cell–cell signals | γ = 2 below ~300 genes per cell; single cells above ~400 |
| pooling for tissue regions / domains | SuperSpot γ = 5 at any depth |
| metaspot type | expression-aware SuperSpot rather than spatial-only pooling |

## Install

Python 3.10–3.12.

```bash
git clone https://github.com/sislam99/hdbench.git && cd hdbench
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt     
pip install -e ".[all]"
pytest -q tests                          
```

Linux / cluster: `pip install -r cluster/requirements-linux.txt && pip install -e ".[all]"`.

## Quick start

```bash
hdbench run configs/crc_windows.yaml --windows tumor_boundary    
```
or open `tutorials/01_one_window_end_to_end.ipynb`. In Python:

```python
import hdbench as hb
bins  = hb.read_visium_hd_window(path, rows=(1200, 1800), cols=(1200, 1800))
cells = hb.segment_cells(bins, method="enact", assignment="weighted_by_area", expand_um=4, workdir="work")
ms    = hb.make_metaspots(cells, method="superspot", gamma=2)
hb.infer_tf_activity(ms, net="collectri")
hb.find_domains(ms, method="leiden", n_domains=10)
```

## Whole slides on a SLURM cluster

```bash
bash cluster/submit.sh cluster/crc_wholeslide.yaml         
sbatch cluster/eval_slide.sbatch cluster/crc_wholeslide.yaml crc   
```


## Data

All data are public: 10x Visium HD human colorectal cancer P1, P2, P5 and normal colon (Oliveira et al. 2025,
Nat Genet; GEO GSE280318), the P2 pathologist annotation (Zenodo 10.5281/zenodo.11402686), the 10x Visium HD
human tonsil with immunofluorescence, and the SPATCH colon dataset (Ren et al. 2025, Nat Commun).

## Citation

If you use hdbench, please cite:

> Islam S. Evidence-based reconstruction of cells and tissue domains from Visium HD resolves a tumour-specific
> signalling niche. *bioRxiv* (2026). doi: 
