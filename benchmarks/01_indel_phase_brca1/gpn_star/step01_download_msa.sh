#!/usr/bin/env bash

#SBATCH --job-name=gpn_step01_download
#SBATCH --partition=shared
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Step 01. Download the ~42 GB multiz100way archive to fastscratch, verify its sha256, extract it to
#   $MSA_PARENT/100/all.zarr   (~64 GB, ~6M files)
# and delete the tarball (KEEP_TARBALL=1 keeps it). Idempotent and resumable:
#   - `hf download` resumes a partial file; a verified tarball is marked .sha_ok and not re-hashed
#   - a finished extraction is marked .extract_ok and the job then exits immediately
#
# Submit from gpn_star/:   sbatch step01_download_msa.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f config.sh ] || { echo "submit from the gpn_star/ directory (config.sh not found in $PWD)"; exit 1; }
source config.sh; job_banner
activate_env
DL=$SCRATCH_ROOT/download; TAR=$DL/$MSA_FILE; DONE=$MSA_PARENT/100/.extract_ok
store_complete() {  # metadata present and chr17 actually holds chunk files
  [ -f "$MSA_PATH/.zgroup" ] && [ -f "$MSA_PATH/17/.zarray" ] &&
    [ -n "$(find "$MSA_PATH/17" -mindepth 1 -maxdepth 1 -name '[0-9]*' -print -quit)" ]
}
if [ -f "$DONE" ] && store_complete; then echo "already extracted: $MSA_PATH"; exit 0; fi
if [ -e "$MSA_PATH" ]; then                          # incomplete or purged store: discard it
  echo "removing incomplete store $MSA_PATH"; rm -rf "$MSA_PATH"
fi
rm -f "$DONE"
[ -f "$TAR" ] || rm -f "$DL/.sha_ok"                 # a checksum marker without its tarball means nothing
mkdir -p "$DL" "$MSA_PARENT/100"
df -h "$SCRATCH_ROOT" | tail -1

if [ ! -f "$DL/.sha_ok" ]; then
  echo "[1/3] download $MSA_REPO/$MSA_FILE @ $MSA_REVISION  ($(date -Is))"
  hf download "$MSA_REPO" "$MSA_FILE" --repo-type dataset --revision "$MSA_REVISION" --local-dir "$DL"
  echo "[2/3] sha256 check  ($(date -Is))"
  echo "$MSA_SHA256  $TAR" | sha256sum --check
  touch "$DL/.sha_ok"
fi

echo "[3/3] extract  ($(date -Is))"
STAGE=$MSA_PARENT/.extract_tmp
rm -rf "$STAGE"; mkdir -p "$STAGE"                    # a half-finished earlier extraction is discarded
unpigz --stdout "$TAR" | tar -x -m -f - -C "$STAGE"   # -m: fresh mtimes, survive the purge
mapfile -t TOP < <(find "$STAGE" -mindepth 1 -maxdepth 1)
if [ -e "$STAGE/.zgroup" ] || [ -e "$STAGE/zarr.json" ]; then
  mv "$STAGE" "$MSA_PATH"                             # archive held the store's contents at top level
elif [ "${#TOP[@]}" -eq 1 ] && [ -d "${TOP[0]}" ]; then
  mv "${TOP[0]}" "$MSA_PATH"; rmdir "$STAGE"          # archive held one directory, e.g. 99.zarr/
else
  echo "unexpected archive layout under $STAGE:"; ls -la "$STAGE"; exit 3
fi
python - "$MSA_PATH" <<'PY'
import sys, zarr
s = zarr.open(sys.argv[1], mode="r"); keys = sorted(s.keys())
print(f"store opens: {len(keys)} arrays, e.g. {keys[:5]}")
k = "17" if "17" in keys else ("chr17" if "chr17" in keys else None)
if k is None: raise SystemExit("no chromosome 17 in the store")
print(f"{k}: shape {s[k].shape} dtype {s[k].dtype}")
row = s[k][43045710, :]                              # a BRCA1 position: forces a real chunk read
print(f"{k}[43045710] human base {row[0]!r}; {sum(b != b'-' for b in row)} of {len(row)} rows non-gap")
PY
old=$(find "$MSA_PATH" -type f -mtime +1 -print -quit)    # anything the purge would still see as old?
[ -z "$old" ] || { echo "file with an old mtime after extraction: $old"; exit 4; }
touch "$DONE"
[ "${KEEP_TARBALL:-0}" = 1 ] || rm -f "$TAR"
du -sh "$MSA_PATH"
echo "end=$(date -Is)"
