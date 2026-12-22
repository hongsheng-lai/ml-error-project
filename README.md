# ml-error-project

Benchmarks for **context-shift errors of genomic sequence-to-function (S2F) models**—changes in variant effect predictions driven by how the input is presented rather than by biology (window offset, strand orientation, indel alignment, and neutral vs. interacting genetic backgrounds).

All evaluations operate directly on **unnormalized raw track-averaged RNA-seq scores** (no MAD normalization) using two standardized metrics:
1. **Per-call / per-pair relative score change (%):** $|s_{\text{shifted}} - s_0| / |s_0| \times 100$ (summarized by median and IQR; `NaN` when $s_0 = 0$)
2. **Spearman rank correlation ($\rho$):** rank stability between baseline $s_0$ and shifted scores

Reported models use the hosted APIs exclusively: **AlphaGenome 1 API** (`alphagenome1_api/`, 371 BRCA1 RNA-seq tracks) and **AlphaGenome 2 API** (`alphagenome2_api/`, 5 breast-epithelium `UBERON:0008367` RNA-seq tracks). Local-weight AlphaGenome 1 runs and legacy MAD-normalized files have been removed.

## Repository Overview

| Component | Path | Scope | Models |
|---|---|---|---|
| **Benchmark 01** | [`benchmarks/01_indel_phase_brca1`](benchmarks/01_indel_phase_brca1) | Input-representation shifts (window offset `+1..+129 bp`, `+100 kb`, reverse complement, indel alignment) across 1,992 ClinVar BRCA1 variants (19,541 calls) + 1-Mb base-pair tracks (`bp_tracks_5variants/`) | AlphaGenome 1 API & 2 API, Borzoi, Cerberus |
| **Benchmark 02** | [`benchmarks/02_background_invar_brca1`](benchmarks/02_background_invar_brca1) | Background invariance vs. epistasis across 6 tiers (`N1`–`N3`, `P1`–`P2`, `L1`; 1,497 focal BRCA1 SNVs, 13,174 pairs) + 1-Mb base-pair tracks (`bp_tracks_6pairs/`) | AlphaGenome 1 API & 2 API, Borzoi, Cerberus |
| **Per-Variant CQR** | [`cqr/`](cqr) | Residualized Mondrian conformalized quantile regression (`--mode variant`): one calibrated 90% simultaneous prediction interval per variant in raw score units + instability flag | AlphaGenome 1 API & 2 API |
| **Course Report** | [`course_report/`](course_report) | Background shifts in raw score units read against the `+128 bp` grid-aligned floor of Benchmark 01: one median absolute change per control, negative and positive controls matched by distance (same codon / near / far) | AlphaGenome 1 & 2 API, Borzoi, Cerberus |
| **Shared Clients & Scorers** | [`models/`](models) | Cached hosted API clients (`alphagenome1/client.py`, `alphagenome2/client.py`) and condition panels; the local Borzoi and Cerberus scorers (`borzoi/run_borzoi.py`, `cerberus/run_cerberus.py`) with their Slurm launchers; shared BRCA1 reference (`reference/`); `collect_logsed_scores.py` | — |
| **Pilot Study** | [`pilot_study/`](pilot_study) | Self-contained 12-variant BRCA1 sanity study comparing AlphaGenome splicing quantiles and AVI scores against ClinVar classes | — |

## Environments & Credentials

```bash
conda env create -f environment/alphagenome2.yml   # AlphaGenome 1/2 hosted APIs, raw evaluation, and CQR
```

Place your hosted API key in `<repo>/.env` (or `~/.env`):
```
ALPHAGENOME_API_KEY=...
```

## Quick Start

```bash
conda activate alphagenome2

# Benchmark 01: MAD-free raw evaluation (AG1 API & AG2 API)
cd benchmarks/01_indel_phase_brca1
python evaluate_raw.py --model alphagenome1_api
python evaluate_raw.py --model alphagenome2_api
python benchmark_inputs.py --length 131072 --head 3          # model-agnostic REF/ALT inputs

# Benchmark 02: MAD-free raw evaluation across all 6 tiers
cd ../02_background_invar_brca1
python evaluate_raw.py --model alphagenome1_api
python evaluate_raw.py --model alphagenome2_api

# Local arms (Borzoi, Cerberus): manifest -> GPU scoring -> one raw score per call
cd ../02_background_invar_brca1/borzoi
python manifests/02_manifest_bg.py . 524288
sbatch --array=0-7 ../../../models/borzoi/borzoi.sbatch --nshards 8 \
    --manifest data/manifest_bg.tsv --out results/bg
python ../../../models/collect_logsed_scores.py --mode scores --results results/bg \
    --out output/scores_borzoi.tsv

# Course report: background shifts in raw units vs the +128 bp floor (4 models)
cd ../../../course_report
python analysis_bg_raw.py

# Per-variant CQR (90% simultaneous prediction intervals in raw score units)
cd ../cqr
python run.py --pred alphagenome1_api_raw --mode variant
python run.py --pred alphagenome2_api_raw --mode variant
```
