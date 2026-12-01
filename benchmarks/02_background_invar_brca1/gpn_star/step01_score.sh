#!/usr/bin/env bash
#SBATCH --job-name=gpn02_step01_score
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Step 01. Score benchmark 02 with GPN-Star (512-bp window) -> output/scores_gpn_star.tsv. Resumable.
# Needs the alignment store from benchmark 01 (gpn_star/step01_download_msa.sh).
# Submit from 02_background_invar_brca1/gpn_star/:   sbatch step01_score.sh  [--limit N]
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f config.sh ] || { echo "submit from 02_background_invar_brca1/gpn_star/ (config.sh not found in $PWD)"; exit 1; }
source config.sh; job_banner
activate_env
[ -f "$MSA_PATH/17/.zarray" ] || { echo "alignment store missing at $MSA_PATH: rerun benchmark 01 gpn_star step01"; exit 2; }
nvidia-smi --query-gpu=name,memory.total --format=csv
python -u run_background.py --msa-path "$MSA_PATH" --n-species "$N_SPECIES" --model-path "$MODEL_PATH" --device cuda "$@"
echo "end=$(date -Is)"
