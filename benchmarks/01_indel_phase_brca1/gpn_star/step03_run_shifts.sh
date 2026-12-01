#!/usr/bin/env bash

#SBATCH --job-name=gpn_step03_512bp
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Step 03. Score data/calls_gpn_star_512bp.tsv with run_shifts.py -> output/scores_gpn_star_512bp.tsv (+ output/errors_gpn_star_512bp.tsv).
# Resumable: resubmitting skips call_ids already in the scores file. Extra arguments go to run_shifts.py.
#   trial:
#       sbatch --time=01:00:00 step03_run_shifts.sh --limit 200
#   full (resumes after the trial):
#       sbatch step03_run_shifts.sh
# Never have two of these queued at once: both would append to the same scores file.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f config.sh ] || { echo "submit from the gpn_star/ directory (config.sh not found in $PWD)"; exit 1; }
source config.sh; job_banner
activate_env
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'"
mkdir -p output
python -u run_shifts.py --msa-path "$MSA_PATH" --n-species "$N_SPECIES" --model-path "$MODEL_PATH" \
  --device cuda --out output/scores_gpn_star_512bp.tsv --errors output/errors_gpn_star_512bp.tsv "$@"
echo "end=$(date -Is)"
