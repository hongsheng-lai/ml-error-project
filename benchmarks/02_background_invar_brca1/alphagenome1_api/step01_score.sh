#!/bin/bash
#SBATCH --job-name=ag1api_bench02
#SBATCH --partition=shared
#SBATCH --cpus-per-task=6
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Benchmark 02 x AlphaGenome 1 (hosted API): score all calls through the API, then the scalar score and the
# pre-registered analysis. Submit from this directory: sbatch step01_score.sh. Resumable: responses are
# cached in models/alphagenome1/cache/, so a resubmitted job only scores what is missing.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source /jhpce/shared/jhpce/core/conda/miniconda3-24.3.0/etc/profile.d/conda.sh
conda activate alphagenome2
echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"

python run.py --workers "${SLURM_CPUS_PER_TASK:-6}"
python make_scores.py
cd .. && python scripts/03_analyze.py --model alphagenome --scores alphagenome1_api/output/scores_alphagenome1_api.tsv --out results/metrics_alphagenome1_api.json
echo "done at $(date)"
