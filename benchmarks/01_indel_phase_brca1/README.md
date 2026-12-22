# Benchmark 01: Input Representation Shifts (BRCA1)

Where the input window starts, which strand is read, and whether an indel is left- or right-aligned should not alter a variant's predicted effect. This benchmark evaluates **1,992 ClinVar BRCA1 variants** (1,589 Pathogenic, 253 Benign indels, 150 Benign SNVs; GRCh38, ClinVar 2026-10-04) across **19,541 calls** spanning **4 shift families** (`window_offset`, `large_offset`, `reverse_complement`, `indel_alignment`) and **10 variant subgroups**.

**Models:** Hosted **AlphaGenome 1 API** (`alphagenome1_api/`, 371 BRCA1 RNA-seq tracks) and **AlphaGenome 2 API** (`alphagenome2_api/`, 5 breast-epithelium `UBERON:0008367` RNA-seq tracks). All metrics are computed in unnormalized raw score units via `evaluate_raw.py` (median/IQR relative change % and Spearman $\rho$; no MAD normalization). Two further arms are local rather than hosted: **Borzoi** (`borzoi/`, W = 524,288 bp, `johahi/borzoi-replicate-{0..3}`) and **Cerberus** (`cerberus/`, W = 786,432 bp, pooling to 32 bp instead of 128 bp), both scored as the mean logSED over their *BRCA1* RNA tracks on the MANE Select exon bins; their scorers live in [`models/`](../../models) and each arm directory holds the manifest builders, the analysis and the resulting per-call scores.

## Directory Layout

- `data/` — `variants.tsv`, `calls.tsv`, and `reference/grch38_chr17_41.5-44.7M.fa.gz`
- `benchmark_inputs.py` — model-agnostic REF/ALT sequence builder for any window length
- `evaluate_raw.py` — MAD-free evaluator writing `raw_scores_*`, `per_call_rel_change_*`, `subgroup_metrics_raw_*`, and `metrics_raw_*.json`
- `alphagenome1_api/` — `run_raw_tracks.py`, `results/` (all 371 raw tracks + derived raw metrics), `figures/` (gitignored)
- `alphagenome2_api/` — `run.py`, `step01_score.sh`, `output/` (5 raw tracks + derived raw metrics), `figures/` (gitignored)
- `bp_tracks_5variants/` — full 1-Mb window base-pair RNA-seq coverage tracks cropped to the BRCA1 MANE span (`chr17:43044294–43125364`, 81,070 bp) for 5 representative SNV/indel variants (`fetch_bp_tracks.py`, `selected_variants.tsv`, `SELECTED_VARIANTS.md`, `bp_tracks_alphagenome{1,2}_api.npz`)
- `scripts/prep/` — original dataset-construction scripts (ClinVar selection, HPRC projection, manifest validation)

## Reproduce

```bash
conda activate alphagenome2                       # environment/alphagenome2.yml; API key in <repo>/.env

# 1. Score raw tracks via hosted APIs (resumable / cached)
cd alphagenome1_api && python run_raw_tracks.py && cd ..
cd alphagenome2_api && sbatch step01_score.sh && cd ..

# 2. Compute MAD-free raw metrics (relative change % and Spearman rho)
python evaluate_raw.py --model alphagenome1_api
python evaluate_raw.py --model alphagenome2_api

# 3. Fetch 1-Mb base-pair coverage tracks for the 5 representative variants
cd bp_tracks_5variants && python fetch_bp_tracks.py && cd ..
```
