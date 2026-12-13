#!/bin/bash -l
# Download (login node; compute nodes have no internet) + extract + scRNA TF reference (as a batch job).
set -euo pipefail
P=${HDBENCH_PROJECT:?set HDBENCH_PROJECT to the project folder on the cluster}; D=$P/data/crc_p5; mkdir -p $D/reference_10x/flex && cd $D
B=https://cf.10xgenomics.com/samples/spatial-exp/3.0.0/Visium_HD_Human_Colon_Cancer_P5/Visium_HD_Human_Colon_Cancer_P5
for s in _metrics_summary.csv _spatial.tar.gz _tissue_image.btf _binned_outputs.tar.gz; do wget -q -c "${B}${s}"; done
for f in SingleCell_MetaData.csv.gz P5CRC_Metadata.parquet DeconvolutionResults_P5CRC.csv.gz; do wget -q -c -P reference_10x https://raw.githubusercontent.com/10XGenomics/HumanColonCancer_VisiumHD/main/MetaData/$f; done
cd reference_10x/flex
for g in 37 38 39 40; do f=$(curl -sL https://ftp.ncbi.nlm.nih.gov/geo/series/GSE280nnn/GSE280318/suppl/filelist.txt | awk -F'\t' '{print $2}' | grep "GSM85945${g}_.*P5CRC"); wget -q -c "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM8594nnn/GSM85945${g}/suppl/$f"; done
echo DOWNLOAD-DONE > $D/download.done
