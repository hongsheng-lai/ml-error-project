#!/usr/bin/env bash
# One-time setup on a cluster LOGIN node (written for JHU Rockfish's anaconda module) (needs internet; compute nodes do not).
#   module anaconda3  -> conda env $ENV_DIR (default ~/envs/alphagenome_brca1, Python 3.11)
#                     -> jax[cuda12] + alphagenome_research (pinned)
# The env lives in HOME, not /data: the lab's /data group quota is ~4.19M files and was full
# (an env is ~50k files). Build caches go to local /tmp and are deleted afterwards.
#   AlphaGenome weights (gated) -> ./weights/alphagenome-all-folds, using the global HF token
#   (~/.cache/huggingface/token; request access to google/alphagenome-all-folds on Hugging Face first).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
AGR_COMMIT=8112c2b95352471f7cde9635b14a9f26cf47c5d0   # google-deepmind/alphagenome_research, 2026-10-06
ANACONDA_MODULE=${ANACONDA_MODULE:-anaconda3/2024.02-1}
ENV_DIR=${ENV_DIR:-$HOME/envs/alphagenome_brca1}
BUILD=$(mktemp -d /tmp/${USER}_agsetup.XXXX); trap 'rm -rf "$BUILD"' EXIT
export CONDA_PKGS_DIRS=$BUILD/conda_pkgs PIP_CACHE_DIR=$BUILD/pip_cache
module load "$ANACONDA_MODULE"
eval "$(conda shell.bash hook)"
[ -x "$ENV_DIR/bin/python" ] || conda create -y -q -p "$ENV_DIR" -c conda-forge python=3.11 pip git
conda activate "$ENV_DIR"
if ! python -c "import alphagenome_research" 2>/dev/null; then
  git clone -q https://github.com/google-deepmind/alphagenome_research.git "$BUILD/alphagenome_research"
  git -C "$BUILD/alphagenome_research" checkout -q $AGR_COMMIT
  python -m pip install -q --upgrade pip
  python -m pip install -q "jax[cuda12]"
  python -m pip install -q "$BUILD/alphagenome_research"   # non-editable: source dir is temporary
fi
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
