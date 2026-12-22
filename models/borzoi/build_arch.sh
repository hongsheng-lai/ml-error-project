#!/usr/bin/env bash
# Rebuild the Borzoi environment on ARCH. Run on the ARCH login node: bash run/build_arch.sh
set -x; umask 022
source /etc/profile 2>/dev/null || true
module load gcc/12.3.0 || true; module load cuda/12.6.3 || true; module load python/3.11.9 || true
ROOT=/projects/ssalzbe1/hlai21
ENV=$ROOT/envs/borzoi
export PIP_CACHE_DIR=$ROOT/.cache/pip; mkdir -p "$PIP_CACHE_DIR"
export HF_HOME=$ROOT/hf
python3.11 -m venv "$ENV" || exit 1
P=$ENV/bin/pip
$P install -q -U pip wheel "setuptools<81" || exit 1
$P install -q "torch>=2.11,<2.14" --index-url https://download.pytorch.org/whl/cu126 || { echo TORCH_FAIL; exit 2; }
$P install -q borzoi-pytorch pandas numpy || { echo BZPKG_FAIL; exit 3; }
$ENV/bin/python - <<'PY' || { echo IMPORT_FAIL; exit 4; }
import torch, borzoi_pytorch
from borzoi_pytorch import Borzoi
print("TORCH", torch.__version__, torch.version.cuda)
for r in range(4):
    Borzoi.from_pretrained(f"johahi/borzoi-replicate-{r}")
    print("fetched replicate", r, flush=True)
print("IMPORT_OK")
PY
echo BUILD_END
