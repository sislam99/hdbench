# Whole-slide runs on a SLURM cluster

The laptop stays free. Each slide is cut into 1.2 mm tiles, and each tile is one Slurm array task (4 CPUs, 16 GB, about 10 min each). One stitch job (64 GB) then merges the tiles and runs spatial domains and ligand–receptor on the whole slide. CRC has 31 tissue tiles and tonsil has 36.

## 0. Check once on the cluster

```bash
sinfo | head -20                   # available partitions
quota -s                           # where you have space (need about 60 GB)
module spider python 2>&1 | head -30
module spider miniconda 2>&1 | head -20
```

Below, `STORE` is a folder with about 60 GB free, for example a group project space. Replace it with your own path.

## 1. Copy code and data up (run on your laptop)

Run each command from your laptop terminal. Each one can be safely re-run: `rsync -P` resumes.

```bash
STORE=/vast/<your_group>/<user>     # a project space with ~60 GB free
H=<user>@<cluster login host>
ssh $H "mkdir -p $STORE/hdbench_project/data/crc $STORE/hdbench_project/data/tonsil $STORE/hdbench_project/runs"
```

```bash
rsync -avP --exclude .venv --exclude runs --exclude '__pycache__' \
  <local path>/hdbench  $H:$STORE/hdbench_project/
```

```bash
cd <local CRC data folder>
rsync -avP Visium_HD_Human_Colon_Cancer Visium_HD_Human_Colon_Cancer_tissue_image.btf reference_10x reference_spacehack \
  $H:$STORE/hdbench_project/data/crc/
```

```bash
cd <local tonsil data folder>
rsync -avP Visium_HD_Human_Tonsil_Fresh_Frozen_IF Visium_HD_Human_Tonsil_Fresh_Frozen_IF_tissue_image.tif overview \
  $H:$STORE/hdbench_project/data/tonsil/
```

That is about 18 GB in total: CRC image 10 GB, tonsil image 5.4 GB, Space Ranger outputs 2 GB, references 0.5 GB.

## 2. Environment, once (on the cluster)

```bash
ssh <user>@<cluster login host>
cd $STORE/hdbench_project/hdbench
module load python/3.11.9
python -m venv ../venv && source ../venv/bin/activate
pip install --no-cache-dir -r cluster/requirements-linux.txt && pip install --no-cache-dir --no-deps -e .
python tests/run_all.py        # should print: ALL PASSED
python -c "from stardist.models import StarDist2D as S; S.from_pretrained('2D_versatile_he'); S.from_pretrained('2D_versatile_fluo')"
python -c "import decoupler as dc; dc.op.collectri(organism='human')"; python -c "import liana as li; li.rs.select_resource('consensus')"
```

The scripts activate `../venv`. If you use conda instead, set `ENV_ACTIVATE` (see `cluster/submit.sh`).

## 3. Run (on the cluster, from `hdbench/`)

```bash
bash cluster/submit.sh cluster/crc_wholeslide.yaml
bash cluster/submit.sh cluster/tonsil_wholeslide.yaml
squeue -u $USER                  # watch
```

- **Expected time:** each slide takes about 30–60 minutes of wall time with 20 tiles in parallel, plus about 1 hour for the stitch.
- **If some tiles fail:** run the same `submit.sh` line again. Finished tiles are skipped.

## 4. Score against the orthogonal references (on the cluster, after the stitch jobs finish)

```bash
sbatch --mem=64G --cpus-per-task=8 --time=04:00:00 --output=../runs/logs/eval_crc.out --wrap \
  "module load python/3.11.9 && source ../venv/bin/activate && python scripts/evaluate_slide.py cluster/crc_wholeslide.yaml crc"
sbatch --mem=64G --cpus-per-task=8 --time=04:00:00 --output=../runs/logs/eval_tonsil.out --wrap \
  "module load python/3.11.9 && source ../venv/bin/activate && python scripts/evaluate_slide.py cluster/tonsil_wholeslide.yaml tonsil"
```

## 5. Copy results back (on your laptop)

These are small: only the scores and the stitched slide objects, a few GB.

```bash
rsync -avP $H:$STORE/hdbench_project/runs/crc_wholeslide/slide_eval    <local path>/hdbench/runs/crc_wholeslide/
rsync -avP $H:$STORE/hdbench_project/runs/tonsil_wholeslide/slide_eval <local tonsil folder>/runs/wholeslide/
rsync -avP $H:$STORE/hdbench_project/runs/crc_wholeslide/slide         <local path>/hdbench/runs/crc_wholeslide/
rsync -avP $H:$STORE/hdbench_project/runs/tonsil_wholeslide/slide      <local tonsil folder>/runs/wholeslide/
```

Then tell me. I'll make the whole-slide figures and update the summaries.
