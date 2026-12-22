#!/bin/bash
#SBATCH --job-name=cb_verify
#SBATCH --partition=a100,l40s,h100
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%A.out
# Reproduction check after the ARCH rebuild: rescore a sample of benchmark offset-0
# calls and compare with the scores stored from the original Rockfish run.
set -eo pipefail
mkdir -p results/verify logs
source /etc/profile 2>/dev/null || true
module load gcc/12.3.0 cuda/12.6.3 || true
export CERBERUS_RELEASE=/projects/ssalzbe1/hlai21/cerberus/baskerville/releases/cerberus
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
/projects/ssalzbe1/hlai21/envs/cerberus/bin/python run/run_cerberus.py \
  --manifest data/manifest_core.tsv --out results/verify --smoke 200
echo VERIFY_RUN_END
