#!/usr/bin/env bash
# Align the 3.2 Mb GRCh38 context (query) to each local HPRC Year-1 haplotype assembly (target).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
E=${TOOLS_BIN:-$(dirname "$(command -v samtools)")}   # dir holding samtools (and minimap2)
ASM=${HPRC_ASM_DIR:?set HPRC_ASM_DIR to the dir holding <sample>.<hap>.f1_assembly_v2_genbank.fa (HPRC Year 1)}
mkdir -p data/processed/hprc_paf logs
ls $ASM/*.f1_assembly_v2_genbank.fa | xargs -n1 basename | sed 's/.f1_assembly_v2_genbank.fa//' > data/processed/hprc_paf/haps.txt
xargs -P 4 -I{} sh -c "$E/minimap2 -t 8 -cx asm5 --cs $ASM/{}.f1_assembly_v2_genbank.fa \
  data/processed/ref/grch38_chr17_41.5-44.7M.fa > data/processed/hprc_paf/{}.paf 2> logs/mm2_{}.log" < data/processed/hprc_paf/haps.txt
