#!/usr/bin/env bash

#SBATCH --job-name=gpn_step02_check_setup
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Step 02. Preflight with check_setup.py (5 forward passes): model loads, store opens, chr17 resolves,
# strand='avg' == mean(fwd, rev). Needs step01 finished.
# Submit from gpn_star/:   sbatch step02_check_setup.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f config.sh ] || { echo "submit from the gpn_star/ directory (config.sh not found in $PWD)"; exit 1; }
source config.sh; job_banner
activate_env
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
python check_setup.py --msa-path "$MSA_PATH" --n-species "$N_SPECIES" --model-path "$MODEL_PATH" --device cuda "$@"
echo "end=$(date -Is)"
