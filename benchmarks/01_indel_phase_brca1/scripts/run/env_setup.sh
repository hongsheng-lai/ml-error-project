#!/usr/bin/env bash
# One-time setup on a cluster LOGIN node (needs internet).
#   conda env $ENV_DIR (default ~/.conda/envs/alphagenome2) from <repo>/environment/alphagenome2.yml
#   AlphaGenome weights (gated) -> ./weights/alphagenome-all-folds, using the global HF token
#   (~/.cache/huggingface/token; request access to google/alphagenome-all-folds on Hugging Face first).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
ENV_DIR=${ENV_DIR:-$HOME/.conda/envs/alphagenome2}
REPO=$(cd "$ROOT/../../.." && pwd)
module load conda 2>/dev/null || module load "${ANACONDA_MODULE:-anaconda3/2024.02-1}"
eval "$(conda shell.bash hook)"
[ -x "$ENV_DIR/bin/python" ] || conda env create -q -p "$ENV_DIR" -f "$REPO/environment/alphagenome2.yml"
conda activate "$ENV_DIR"
python -c "import jax, alphagenome_research, alphagenome; print('jax', jax.__version__, '| alphagenome_research OK')"
if [ ! -f weights/alphagenome-all-folds/.done ]; then
  python - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id="google/alphagenome-all-folds", local_dir="weights/alphagenome-all-folds")
open(f"{p}/.done", "w").write("ok\n"); print("weights in", p)
PY
fi
du -sh weights/alphagenome-all-folds "$ENV_DIR"
echo "files under $ROOT: $(find "$ROOT" | wc -l)"
echo "Setup done. Next: bash run/submit.sh"
