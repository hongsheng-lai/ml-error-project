# Shared settings for the GPN-Star arm of benchmark 02 (sourced by stepNN_*.sh). The alignment store is
# the one downloaded by benchmarks/01_indel_phase_brca1/gpn_star/step01_download_msa.sh.
ENV_NAME=${ENV_NAME:-gpnstar}
MSA_PATH=${MSA_PATH:-/fastscratch/myscratch/$USER/gpn_star/multiz100way/100/all.zarr}
N_SPECIES=${N_SPECIES:-100}
MODEL_PATH=${MODEL_PATH:-songlab/gpn-star-hg38-v100-200m}
activate_env() {
  module load conda
  set +u; eval "$(conda shell.bash hook)"; conda activate "$ENV_NAME"; set -u
}
job_banner() { echo "job=${SLURM_JOB_NAME:-NA}/${SLURM_JOB_ID:-NA} host=$(hostname) start=$(date -Is)"; echo "MSA_PATH=$MSA_PATH"; }
