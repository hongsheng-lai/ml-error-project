#!/usr/bin/env bash
# Single entry point on a Slurm GPU cluster (defaults are for JHU Rockfish; override with the env vars below):  bash run/submit.sh
#   1) smoke job : 1 GPU, ~84 calls (one per family x condition x variant type), compiles all
#                  JAX shapes, logs warm per-call timing (results/smoke/calls_log.tsv)
#   2) main array: NSHARDS x 1 GPU, starts only if the smoke job succeeded (afterok)
# Env overrides: PARTITION=ica100|a100  ACCOUNT=ssalzbe1_gpu  QOS=qos_gpu  NSHARDS=8  MAXPAR=4 (lab rule: at most 4 GPUs at a time)
#                TIME=12:00:00  SMOKE_ONLY=1  NO_SMOKE=1  SMOKE_N=90
#                MANIFEST=future_run/calls.tsv OUT=future_run/results   (the deferred 40 GPU-h part)
#                EXTRA_ARGS="--edits tier1_run/edits.json --bsets tier1_run/benign_sets.json"  AFTER=<jobid[:jobid]> (start, or start the smoke job, after these end)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
PARTITION=${PARTITION:-ica100}; ACCOUNT=${ACCOUNT:-ssalzbe1_gpu}; QOS=${QOS:-qos_gpu}
NSHARDS=${NSHARDS:-8}; MAXPAR=${MAXPAR:-4}; TIME=${TIME:-12:00:00}
MANIFEST=${MANIFEST:-data/processed/manifest/calls.tsv}; OUT=${OUT:-results}
ENV_DIR=${ENV_DIR:-$HOME/envs/alphagenome_brca1}
[ -x "$ENV_DIR/bin/python" ] || { echo "$ENV_DIR missing: run  bash run/env_setup.sh  first"; exit 1; }
[ -f weights/alphagenome-all-folds/.done ] || { echo "weights missing: run  bash run/env_setup.sh  first"; exit 1; }
[ -f "$MANIFEST" ] || { echo "manifest $MANIFEST not found"; exit 1; }
# GPU partitions only allow qos_gpu*; with your default (ssalzbe1/normal) jobs pend forever
# ("Job's QOS not permitted to use this partition"). Refuse to submit until the association exists.
if ! sacctmgr -nP show assoc user="$USER" account="$ACCOUNT" format=qos | tr ',' '\n' | grep -qx "$QOS"; then
  echo "ERROR: user $USER has no Slurm association account=$ACCOUNT with qos=$QOS."
  echo "       Current associations: $(sacctmgr -nP show assoc user=$USER format=account,qos | tr '\n' ' ')"
  echo "       Ask your cluster admin to add $USER to $ACCOUNT, or set ACCOUNT/QOS/PARTITION for your cluster."
  exit 2
fi
mkdir -p logs "$OUT"
common=(--partition="$PARTITION" --account="$ACCOUNT" --qos="$QOS" --export=ALL,AG_ROOT="$ROOT",ENV_DIR="$ENV_DIR")
dep=()
[ -n "${AFTER:-}" ] && dep=(--dependency=afterany:$AFTER)
read -r -a extra <<< "${EXTRA_ARGS:-}"
if [ "${NO_SMOKE:-0}" != 1 ]; then
  smoke=$(sbatch --parsable "${common[@]}" "${dep[@]}" --job-name=ag_brca1_smoke --time=02:00:00 \
          --output=logs/%x_%j.out run/alphagenome.sbatch --smoke "${SMOKE_N:-90}" --manifest "$MANIFEST" --out "$OUT" "${extra[@]}")
  echo "smoke job: $smoke  (log: logs/ag_brca1_smoke_${smoke}.out)"
  [ "${SMOKE_ONLY:-0}" = 1 ] && exit 0
  dep=(--dependency=afterok:$smoke)
fi
main=$(sbatch --parsable "${common[@]}" --time="$TIME" --array=0-$((NSHARDS-1))%$MAXPAR "${dep[@]}" \
       run/alphagenome.sbatch --nshards "$NSHARDS" --manifest "$MANIFEST" --out "$OUT" "${extra[@]}")
echo "main array: $main  ($NSHARDS shards on $PARTITION, manifest $MANIFEST -> $OUT)"
echo "monitor: squeue -u \$USER ; progress: tail -n 3 logs/ag_brca1_${main}_*.out"
echo "when done: $ENV_DIR/bin/python run/merge_results.py --results $OUT --manifest $MANIFEST"
