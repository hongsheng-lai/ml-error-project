#!/usr/bin/env bash
#SBATCH --job-name=ag_brca1
#SBATCH --partition=ica100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=46G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
# Account / QoS / partition / time / array are set on the sbatch command line by run/submit.sh.
set -euo pipefail
ROOT=${AG_ROOT:-$SLURM_SUBMIT_DIR}; cd "$ROOT"
module load "${ANACONDA_MODULE:-anaconda3/2024.02-1}"
eval "$(conda shell.bash hook)"
conda activate "${ENV_DIR:-$HOME/.conda/envs/alphagenome2}"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 TF_CPP_MIN_LOG_LEVEL=2 HF_HUB_OFFLINE=1
echo "host=$(hostname) job=${SLURM_JOB_ID} task=${SLURM_ARRAY_TASK_ID:-NA} start=$(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
python run/run_alphagenome.py "$@"
echo "end=$(date)"
