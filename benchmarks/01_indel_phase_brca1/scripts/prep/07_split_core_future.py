"""Split the full manifest into a ~30 GPU-h CORE run and a FUTURE run.

Core variants (all 21 contexts each):
  * every SNV (756; includes nonsense, missense, splice-site SNVs)
  * every non-SNV variant that is not frameshift/nonsense (splice, intronic, in-frame, start/stop...)
  * a random sample of truncating indels (frameshift/nonsense), stratified by DEL/INS/MNV,
    sized so that the modelled A100 cost is ~TARGET_GPU_H.
Everything else goes to future_run/calls.tsv (same call_ids, same runner).

Cost model (A100, per score_variant call, see the benchmark README): GPU 1.1 s per 1 Mb forward pass,
SNV = 2 passes, indel = 3 passes (indel stitching), cost linear in window length,
+1.0 s CPU-side scoring per call.
"""
import os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{ROOT}/data/processed"
TARGET_GPU_H = 30.0
PASS_1MB, CPU_PER_CALL = 1.1, 1.0

M = pd.read_csv(f"{D}/manifest/calls.full.tsv", sep="\t")
P = pd.read_csv(f"{D}/variants/brca1_pathogenic.tsv", sep="\t")

def call_sec(df):
    passes = np.where(df.var_type == "SNV", 2, 3)
    return passes * PASS_1MB * df.seq_len / (1 << 20) + CPU_PER_CALL

M["est_sec"] = call_sec(M)
per_var = M.groupby("var_idx").est_sec.sum()
trunc = P.consequence.isin(["frameshift_variant", "nonsense"])
must = P[(P.var_type == "SNV") | ~trunc].var_idx
pool = P[(P.var_type != "SNV") & trunc]
budget = TARGET_GPU_H * 3600 - per_var.loc[must].sum()
order = pool.sample(frac=1, random_state=20261008)
# interleave strata proportionally: rank within stratum / stratum size
order["k"] = order.groupby("var_type").cumcount() / order.groupby("var_type").var_idx.transform("size")
order = order.sort_values("k")
cum = per_var.loc[order.var_idx].cumsum().to_numpy()
picked = order.var_idx.to_numpy()[cum <= budget]
core_vars = set(must) | set(picked)

core, fut = M[M.var_idx.isin(core_vars)], M[~M.var_idx.isin(core_vars)]
core.drop(columns="est_sec").to_csv(f"{D}/manifest/calls.tsv", sep="\t", index=False)
os.makedirs(f"{ROOT}/future_run", exist_ok=True)
fut.drop(columns="est_sec").to_csv(f"{ROOT}/future_run/calls.tsv", sep="\t", index=False)
cv = P[P.var_idx.isin(core_vars)]
print(f"core: {len(core_vars)} variants, {len(core)} calls, est {core.est_sec.sum()/3600:.1f} GPU-h")
print(f"future: {fut.var_idx.nunique()} variants, {len(fut)} calls, est {fut.est_sec.sum()/3600:.1f} GPU-h")
print("core var_type:", cv.var_type.value_counts().to_dict())
print("core consequence:", cv.consequence.fillna("NA").value_counts().to_dict())
print(core.groupby("family").est_sec.sum().div(3600).round(1).to_dict())
