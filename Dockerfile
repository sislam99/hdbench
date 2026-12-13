# hdbench: Visium HD bins -> cells -> metaspots -> TF activity / domains / ligand-receptor
# docker build -t hdbench .
# docker run --rm -v /path/to/data:/data -v $PWD/runs:/app/runs hdbench run configs/your_config.yaml
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt
COPY . .
RUN pip install --no-cache-dir --no-deps -e . \
    && python -c "import hdbench, bin2cell, stardist, decoupler, liana; print('hdbench ok')"
# StarDist / CollecTRI download their models / networks on first use; pre-fetch to make the image offline-capable:
RUN python -c "from stardist.models import StarDist2D as S; S.from_pretrained('2D_versatile_he'); S.from_pretrained('2D_versatile_fluo')" \
    && python -c "import decoupler as dc; dc.op.collectri(organism='human')" || true
ENTRYPOINT ["hdbench"]
