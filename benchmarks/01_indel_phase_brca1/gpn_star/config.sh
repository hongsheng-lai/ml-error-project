# Shared settings, sourced by every stepNN_*.sh job. Not a step itself.
# Override any variable by exporting it before `sbatch` (sbatch passes the environment through).
ENV_NAME=${ENV_NAME:-gpnstar}                              # <repo>/environment/gpnstar.yml
SCRATCH_ROOT=${SCRATCH_ROOT:-/fastscratch/myscratch/$USER/gpn_star}
# The numeric directory is the total species count, including human.
MSA_PARENT=${MSA_PARENT:-$SCRATCH_ROOT/multiz100way}       # what the `gpn` CLI wants
MSA_PATH=${MSA_PATH:-$MSA_PARENT/100/all.zarr}             # what our scripts want (the store itself)
N_SPECIES=${N_SPECIES:-100}
MODEL_PATH=${MODEL_PATH:-songlab/gpn-star-hg38-v100-200m}
MSA_REPO=songlab/multiz100way-pigz
MSA_FILE=99.zarr.tar.gz
MSA_REVISION=6a9d42a35e7debbba845979dea6064f14d5cb3f9
MSA_SHA256=4dad7da04db9c804032c0c4c7bbefea58f694fc911e962d28c8df87f356ce4ad

activate_env() {
  module load conda
  set +u; eval "$(conda shell.bash hook)"; conda activate "$ENV_NAME"; set -u
}

job_banner() {
  echo "job=${SLURM_JOB_NAME:-NA}/${SLURM_JOB_ID:-NA} host=$(hostname) start=$(date -Is)"
  echo "MSA_PATH=$MSA_PATH"
}
