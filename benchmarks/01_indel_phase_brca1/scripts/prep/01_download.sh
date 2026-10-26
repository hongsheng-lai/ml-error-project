#!/usr/bin/env bash
# Downloads used by the prep (run on 2026-10-07; ClinVar is a moving release, the benchmark used clinvar_20261004).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
mkdir -p data/raw/clinvar data/raw/ref data/annotation data/processed/ref
# ClinVar GRCh38 VCF (release file clinvar_20261004.vcf.gz, md5 c665dba2aa11f745fc38a6973af8025e)
( cd data/raw/clinvar && curl -sSO https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz \
  && curl -sSO https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz.md5 )
# GRCh38 chr17 (UCSC hg38; identical bases to the GENCODE GRCh38.p13 FASTA AlphaGenome uses)
( cd data/raw/ref && curl -sSO https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/chr17.fa.gz && zcat chr17.fa.gz > chr17.fa )
E=${TOOLS_BIN:-$(dirname "$(command -v samtools)")}   # dir holding samtools (and minimap2)
$E/samtools faidx data/raw/ref/chr17.fa
$E/samtools faidx data/raw/ref/chr17.fa chr17:41500001-44700000 | sed '1s/.*/>chr17_41500000_44700000/' > data/processed/ref/grch38_chr17_41.5-44.7M.fa
$E/samtools faidx data/processed/ref/grch38_chr17_41.5-44.7M.fa
# AlphaGenome's default human annotation + calibration files (so compute nodes need no internet)
B=https://storage.googleapis.com/alphagenome
( cd data/annotation && for u in reference/gencode/hg38/gencode.v46.annotation.gtf.gz.feather \
    reference/exon/hg38/polyadb_human_v3_exon3_contiguous_gtfv46.feather \
    reference/gencode/hg38/gencode.v46.splice_sites_starts.feather \
    reference/gencode/hg38/gencode.v46.splice_sites_ends.feather data/hg38/calibration_scores.pb; do curl -sSf -O $B/$u; done )
