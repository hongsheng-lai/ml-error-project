#!/usr/bin/env bash
# ClinVar records on chr17:40,000,000-45,999,999 (no header), read by prep/08 and prep/09 (Benign indel focal set).
# Reproduces data/raw/clinvar/chr17_40-46M.vcf byte-identically (md5 91b0b61d0248d9b3ef870212b162d52b, ClinVar 2026-10-04).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT/data/raw/clinvar"
zcat clinvar.vcf.gz | awk -F'\t' '!/^#/ && $1=="17" && $2>=40000000 && $2<46000000' > chr17_40-46M.vcf
