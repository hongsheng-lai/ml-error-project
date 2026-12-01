#!/bin/bash
#SBATCH --job-name=ag2_bench01
#SBATCH --partition=shared
#SBATCH --cpus-per-task=6
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Benchmark 01 x AlphaGenome 2: score all 19,541 calls through the API, then the scalar score and metrics.
# Submit from this directory: sbatch step01_score.sh. Resumable: API responses are cached in
# models/alphagenome2/cache/, so a resubmitted job only scores the calls that are missing.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source /jhpce/shared/jhpce/core/conda/miniconda3-24.3.0/etc/profile.d/conda.sh
conda activate alphagenome2
echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"

python run.py --workers "${SLURM_CPUS_PER_TASK:-6}"
python make_scores.py
python ../evaluate.py --pred output/predictions_rna_alphagenome2.tsv --normalize none \
                      --json output/metrics_alphagenome2.json
echo "done at $(date)"
