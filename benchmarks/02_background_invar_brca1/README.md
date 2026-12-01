# Benchmark 02: background invariance vs. epistasis (BRCA1)

A variant's predicted effect should not move when unrelated benign variants are written into its genetic background,
and should move when the background truly interacts with it. This benchmark scores 1,497 focal BRCA1 SNVs in 13,174
focal–background pairs and measures the movement eps(F | B) = s(F | B) − s(F | 0). Negative controls are ClinVar
Benign / Likely benign SNVs (one at a time at distances from 2 bp to 135 kb; 1, 3 or 10 within 255 bp; and real
common 1000 Genomes haplotypes), where eps should be 0. Positive controls are interactions fixed by sequence logic: a
benign SNV in the same codon that gains or removes a stop, and masking of a pathogenic stop by a second stop in cis.
All backgrounds are SNVs, so no input changes length and benchmark 01's window-phase artefact cannot enter. The
dataset and the analysis (`scripts/03_analyze.py`) were fixed before any score was seen.

**Models:** AlphaGenome 1 (hosted API, `alphagenome1_api/`) and AlphaGenome 2 (hosted API, `alphagenome2_api/`).
The API cannot edit the context, so a background is sent as a composite variant, s(F | B) = score(B+F) − score(B);
`api_check_ag1/` validates this method.

**Note on GPN-Star:** code for GPN-Star is included in `gpn_star/`, but GPN-Star is not part of this benchmark, because its model structure is drastically different (an alignment-based model that reads a few hundred base pairs, not a sequence-to-function model).

## Reproduce

```bash
conda activate alphagenome2                       # environment/alphagenome2.yml; API key in <repo>/.env

# 1. dataset (needs data/raw/: ClinVar GRCh38 clinvar_20261004.vcf.gz, variant_summary_2026-10.txt.gz and
#    variation_allele.txt.gz; the BRCA1 region chr17:43,044,295-43,125,483 of the 1000 Genomes high-coverage
#    phased chr17 panel as data/raw/1kgp/brca1_1kgp_phased.vcf.gz)
python scripts/01_survey_clinvar.py
python scripts/02_build_dataset.py                # -> data/{focal,backgrounds,pairs,calls}.tsv
python alphagenome1_local/build_manifest.py       # -> alphagenome1_local/output/manifest.tsv (windows for every arm)

# 2. scoring + analysis (Slurm; each job scores through the API, normalises and writes results/metrics_<model>.json)
cd alphagenome1_api && sbatch step01_score.sh && cd ..
cd alphagenome2_api && sbatch step01_score.sh && cd ..
```

`alphagenome1_local/` scores the same calls with local AlphaGenome 1 weights (`sbatch step01_score.sh`, needs
`AG_CHECKPOINT` and `AG_ANNOTATION`).
