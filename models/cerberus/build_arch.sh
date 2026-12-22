#!/usr/bin/env bash
# Rebuild the Cerberus (baskerville) environment on ARCH, after the Rockfish env was lost.
# Run on the ARCH login node:  bash run/build_arch.sh
set -x; umask 022
source /etc/profile
module load gcc/12.3.0 || true
module load cuda/12.6.3 || true
module load python/3.11.9 || true

ROOT=/projects/ssalzbe1/hlai21
ENV=$ROOT/envs/cerberus
export PIP_CACHE_DIR=$ROOT/.cache/pip; mkdir -p "$PIP_CACHE_DIR"
export HF_HOME=$ROOT/hf

python3.11 -m venv "$ENV" || exit 1
P=$ENV/bin/pip
$P install -q -U pip wheel "setuptools<81" ninja packaging einops || exit 1
$P install -q "torch>=2.11,<2.14" --index-url https://download.pytorch.org/whl/cu126 || { echo TORCH_FAIL; exit 2; }
$ENV/bin/python -c "import torch;print('TORCH',torch.__version__,torch.version.cuda)" || exit 2

mkdir -p "$ROOT/cerberus" && cd "$ROOT/cerberus"
[ -d baskerville ] || git clone -q https://github.com/calico/baskerville.git
git -C baskerville rev-parse HEAD

CUDA_HOME=$(dirname "$(dirname "$(which nvcc)")") MAMBA_FORCE_BUILD=FALSE \
  $P install -q --no-build-isolation "mamba-ssm==2.3.2.post1" triton || echo MAMBA_FAIL
$P install -q -e baskerville || echo BASK_FAIL
$ENV/bin/python -c "import torch,mamba_ssm,baskerville,triton;print('IMPORT_OK',torch.__version__,triton.__version__)" || exit 3

cd baskerville/releases/cerberus && sh download.sh
ls -la models/*/model_best.pth
echo BUILD_END
