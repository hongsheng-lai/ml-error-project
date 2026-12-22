# Benchmark 02: Background Invariance vs. Epistasis (BRCA1)

A variant's predicted effect should remain invariant when unrelated benign variants sit in its genetic background, and should shift when a background variant mechanistically interacts with it. This benchmark evaluates **1,497 focal BRCA1 SNVs** across **13,174 focal–background pairs** (17,935 calls + 150 determinism replicates) organized into **6 tiers**:

| Tier | Role | Structure | Pairs |
|---|---|---|---:|
| **N1** | Null control | Single benign background SNV across 7 distance bands (`b1`–`b7`, 2 bp–135 kb) | 6,066 |
| **N2** | Null control | Common phased 1000 Genomes BRCA1 haplotypes (`hap1`–`hap3`) | 2,718 |
| **N3** | Null control | Multi-variant benign dose (`dose1`, `dose3`, `dose10`) within 255 bp | 2,575 |
| **P1** | Positive control | Same-codon cis-MNV (`stop_lost`, `stop_kept`, `aa_changed`, `aa_unchanged`, `stop_gained`) | 625 |
| **P2** | Positive control | Second premature stop codon (`second_stop_near`, `second_stop_far`) | 1,084 |
| **L1** | Descriptive | ClinVar-observed adjacent clinical MNVs split into symmetric `(focal, bg)` pairs | 106 |

**Models:** Hosted **AlphaGenome 1 API** (`alphagenome1_api/`, 371 BRCA1 RNA-seq tracks) and **AlphaGenome 2 API** (`alphagenome2_api/`, 5 breast-epithelium tracks). Because the hosted APIs score ALT against GRCh38, length-preserving SNV backgrounds are sent as composite variants using the exact identity $s(F \mid B) = \text{score}(B + F) - \text{score}(B)$. All metrics are computed in unnormalized raw score units by `evaluate_raw.py` (no MAD normalization). Two further arms are local rather than hosted: **Borzoi** (`borzoi/`, W = 524,288 bp, `johahi/borzoi-replicate-{0..3}`) and **Cerberus** (`cerberus/`, W = 786,432 bp, pooling to 32 bp instead of 128 bp), both scored as the mean logSED over their *BRCA1* RNA tracks on the MANE Select exon bins; their scorers live in [`models/`](../../models) and each arm directory holds the manifest builders, the analysis and the resulting per-call scores.

## Directory Layout

- `data/` — `focal.tsv`, `backgrounds.tsv`, `pairs.tsv`, `calls.tsv`, `processed/clinvar_brca1.tsv`, `inputs/` (and gitignored `raw/` ClinVar + 1000G downloads)
- `scripts/` — `01_survey_clinvar.py`, `02_build_dataset.py`
- `results/` — dataset build metadata (`clinvar_survey.json`, `dataset_summary.json`)
- `evaluate_raw.py` — MAD-free evaluator writing `raw_scores_*`, `per_pair_rel_change_*`, `tier_metrics_raw_*`, and `metrics_raw_*.json`
- `alphagenome1_api/` & `alphagenome2_api/` — `run.py`, `step01_score.sh`, `output/` (raw tracks + raw metrics), `figures/` (gitignored)
- `bp_tracks_6pairs/` — full 1-Mb window base-pair RNA-seq coverage tracks cropped to the BRCA1 MANE span (`chr17:43044294–43125364`, 81,070 bp) for 6 representative pairs (one per tier: `p01948`, `p08805`, `p08202`, `p11379`, `p12080`, `p13078`)

## Reproduce

```bash
conda activate alphagenome2                       # environment/alphagenome2.yml; API key in <repo>/.env

# 1. Build dataset (requires data/raw/ ClinVar 2026-10-04 + phased 1000G chr17 BRCA1 VCF)
python scripts/01_survey_clinvar.py
python scripts/02_build_dataset.py

# 2. Score raw tracks via hosted APIs (Slurm, cached & resumable)
cd alphagenome1_api && sbatch step01_score.sh && cd ..
cd alphagenome2_api && sbatch step01_score.sh && cd ..

# 3. Compute MAD-free raw metrics across all 6 tiers (13,174 pairs)
python evaluate_raw.py --model alphagenome1_api
python evaluate_raw.py --model alphagenome2_api

# 4. Fetch 1-Mb base-pair coverage tracks for the 6 representative pairs
cd bp_tracks_6pairs && python fetch_bp_tracks.py && cd ..
```
