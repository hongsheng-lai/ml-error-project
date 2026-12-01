#!/usr/bin/env bash

#SBATCH --job-name=gpn_step04_analyze
#SBATCH --partition=shared
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Step 04. analyze.py: output/scores_gpn_star_512bp.tsv -> metrics_gpn_star.json (asserts cli_avg == (offset0 + rc)/2).
# Submit from gpn_star/:   sbatch step04_analyze.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f config.sh ] || { echo "submit from the gpn_star/ directory (config.sh not found in $PWD)"; exit 1; }
source config.sh; job_banner
activate_env
python analyze.py --scores output/scores_gpn_star_512bp.tsv --json metrics_gpn_star.json "$@"
echo "end=$(date -Is)"
