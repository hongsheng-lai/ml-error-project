"""Turn the benchmark's data/calls.tsv into the manifest format of run/run_alphagenome.py, so the AlphaGenome reference
predictions can be regenerated from the shared files alone.

  python scripts/run/benchmark_to_manifest.py            # writes scripts/data/processed/{manifest/benchmark_calls.tsv, ref/*.fa}
  # then, with the AlphaGenome env and the annotation files (bash scripts/prep/01_download.sh fetches them):
  python scripts/run/run_alphagenome.py --manifest scripts/data/processed/manifest/benchmark_calls.tsv --out scripts/results_benchmark
  python scripts/run/merge_results.py --results scripts/results_benchmark --manifest scripts/data/processed/manifest/benchmark_calls.tsv
Every call uses the GRCh38 context with only the focal variant applied ("grch38" context); --fp32 writes the float32
control rows instead (run them with AG_COMPUTE_DTYPE=float32).
"""
import argparse, gzip, os, shutil
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # scripts/ (run_alphagenome.py's ROOT)
BENCH = os.path.dirname(ROOT)
ap = argparse.ArgumentParser(); ap.add_argument("--fp32", action="store_true")
args = ap.parse_args()

C = pd.read_csv(f"{BENCH}/alphagenome1_local/fp32_control_calls.tsv" if args.fp32 else f"{BENCH}/data/calls.tsv", sep="\t")
V = pd.read_csv(f"{BENCH}/data/variants.tsv", sep="\t").set_index("var_idx")
M = C.assign(clinvar_id=V.clinvar_id.reindex(C.var_idx).to_numpy(), chrom="chr17", var_type=V.var_type.reindex(C.var_idx).to_numpy(),
             context="grch38", benign_key="", hap_scaffold_pos0=-1, edit_key="")
M["condition"] = M.condition.str.replace("offset", "tau", regex=False)   # run_alphagenome only logs it
os.makedirs(f"{ROOT}/data/processed/manifest", exist_ok=True); os.makedirs(f"{ROOT}/data/processed/ref", exist_ok=True)
out = f"{ROOT}/data/processed/manifest/benchmark_calls{'_fp32' if args.fp32 else ''}.tsv"
M[["call_id", "var_idx", "clinvar_id", "chrom", "pos", "ref", "alt", "var_type", "family", "condition", "seq_len", "shift", "win_start",
   "context", "benign_key", "hap_scaffold_pos0", "strand", "edit_key"]].to_csv(out, sep="\t", index=False)
fa = f"{ROOT}/data/processed/ref/grch38_chr17_41.5-44.7M.fa"
if not os.path.exists(fa):
    with gzip.open(f"{BENCH}/data/reference/grch38_chr17_41.5-44.7M.fa.gz", "rb") as fi, open(fa, "wb") as fo:
        shutil.copyfileobj(fi, fo)
# run_alphagenome.py opens the Benign-SNV pool and set file at start-up even when no call uses them
for p in ("variants/benign_snv_pool.tsv", "manifest/benign_sets.json"):
    q = f"{ROOT}/data/processed/{p}"
    if not os.path.exists(q):
        os.makedirs(os.path.dirname(q), exist_ok=True)
        open(q, "w").write("benign_idx\tclinvar_id\tpos\tref\talt\n" if p.endswith(".tsv") else "{}")
print(f"{len(M)} calls -> {out}")
