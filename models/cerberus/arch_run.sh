#!/bin/bash
#SBATCH --job-name=ce_run
#SBATCH --partition=a100,l40s,h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%A_%a.out
# Score one manifest on ARCH.  usage:
#   salz gpu submit --sbatch "--array=0-3 --time=3:00:00" run/arch_run.sh data/manifest_bg.tsv results/bg
set -eo pipefail
mkdir -p logs
source /etc/profile 2>/dev/null || true
module load gcc/12.3.0 cuda/12.6.3 || true
export CERBERUS_RELEASE=/projects/ssalzbe1/hlai21/cerberus/baskerville/releases/cerberus
export HF_HOME=/projects/ssalzbe1/hlai21/hf
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "manifest=$1 out=$2 shard=${SLURM_ARRAY_TASK_ID} start=$(date)"
/projects/ssalzbe1/hlai21/envs/cerberus/bin/python run/run_cerberus.py \
  --manifest "$1" --out "$2" --shard "${SLURM_ARRAY_TASK_ID}" --nshards "${SLURM_ARRAY_TASK_COUNT:-4}"
echo "RUN_END $(date)"
