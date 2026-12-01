#!/usr/bin/env bash
#SBATCH --job-name=ag02_step01_score
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# AlphaGenome 1 (local weights) arm of benchmark 02. Needs AG_CHECKPOINT and AG_ANNOTATION (see README.md).
# Submit from 02_background_invar_brca1/alphagenome1_local/:
#   python build_manifest.py                                   # once, on a login node
#   sbatch --array=0-3 step01_score.sh --nshards 4             # shards run in parallel; resumable
#   python score_rna.py && python ../scripts/03_analyze.py --model alphagenome --scores output/scores_alphagenome.tsv
# Replicates and their originals share a var_idx, so they run in the same shard.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f run_ag.py ] || { echo "submit from 02_background_invar_brca1/alphagenome1_local/"; exit 1; }
: "${AG_CHECKPOINT:?set AG_CHECKPOINT to the local alphagenome-all-folds weights}"
AG_ENV=${AG_ENV:-alphagenome2}
module load conda; set +u; eval "$(conda shell.bash hook)"; conda activate "$AG_ENV"; set -u
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 TF_CPP_MIN_LOG_LEVEL=2 HF_HUB_OFFLINE=1
echo "host=$(hostname) job=${SLURM_JOB_ID:-NA} task=${SLURM_ARRAY_TASK_ID:-0} start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -u run_ag.py --shard "${SLURM_ARRAY_TASK_ID:-0}" "$@"
echo "end=$(date -Is)"
