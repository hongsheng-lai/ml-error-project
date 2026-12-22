#!/usr/bin/env bash
#SBATCH --job-name=cb_brca1
#SBATCH --partition=l40s,ica100,a100
#SBATCH --exclude=gpu01
#SBATCH --gres=gpu:1
#SBATCH --account=ssalzbe1_gpu
#SBATCH --qos=qos_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --output=logs/%x_%A_%a.out
# usage (from the project root on Rockfish):
#   sbatch --time=00:30:00 run/borzoi.sbatch --smoke 60
#   sbatch --time=01:15:00 --array=0-7 run/borzoi.sbatch --nshards 8
#   sbatch --time=01:15:00 --array=0-5 run/borzoi.sbatch --nshards 6 --manifest data/manifest_reps.tsv --out results/reps
set -eo pipefail
export HF_HOME=/data/ssalzbe1/hlai21/countthree/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
echo "host=$(hostname) job=${SLURM_JOB_ID} task=${SLURM_ARRAY_TASK_ID:-NA} start=$(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
~/envs/cerberus/bin/python run/run_cerberus.py "$@"
echo "end=$(date)"
