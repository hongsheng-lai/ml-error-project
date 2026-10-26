"""Extrapolate GPU time for the full manifest from the smoke job's warm timings.

  env/bin/python run/estimate_from_smoke.py [--nshards 8]
Uses results/smoke/calls_log.tsv (one warm timing per family x condition x variant type)
and the manifest composition; prints total GPU-hours and wall time per shard.
"""
import argparse, os
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--nshards", type=int, default=8)
ap.add_argument("--results", default=f"{ROOT}/results")
ap.add_argument("--manifest", default=f"{ROOT}/data/processed/manifest/calls.tsv"); a = ap.parse_args()
L = pd.read_csv(f"{a.results}/smoke/calls_log.tsv", sep="\t", header=None,
                names=["call_id", "family", "condition", "var_type", "seq_len", "n_inj", "sec"])
M = pd.read_csv(a.manifest, sep="\t", usecols=["family", "condition", "var_type"])
t = L.groupby(["family", "condition", "var_type"]).sec.median()
fallback = L.groupby("var_type").sec.median()
n = M.groupby(["family", "condition", "var_type"]).size().rename("n").reset_index()
n["sec"] = [t.get((f, c, v), fallback.get(v, L.sec.median())) for f, c, v in zip(n.family, n.condition, n.var_type)]
n["gpu_h"] = n.n * n.sec / 3600
print(n.groupby("family")[["n", "gpu_h"]].sum().round(1).to_string())
tot = n.gpu_h.sum()
print(f"\nmedian warm s/call: SNV {fallback.get('SNV', float('nan')):.2f}  DEL {fallback.get('DEL', float('nan')):.2f}  INS {fallback.get('INS', float('nan')):.2f}")
print(f"TOTAL {tot:.1f} GPU-h  ->  ~{tot / a.nshards:.1f} h wall per shard with {a.nshards} shards (+~15 min JIT/setup each)")
