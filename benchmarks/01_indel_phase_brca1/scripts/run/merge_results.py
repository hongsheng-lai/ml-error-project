"""Merge shard outputs and compute a first-pass robustness summary.

Outputs (results/merged/):
  features.tsv        column layout: scorer, gene ('' for centre-mask scorers), track (name|strand)
  calls.tsv           manifest rows that were scored, in matrix row order
  raw.npy             float32 [n_calls, n_features] raw AlphaGenome variant scores
  quantile.npy        float16 [n_calls, n_features] calibrated quantile scores (NaN where not calibrated)
  summary_vs_baseline.tsv  per (call, scorer): Pearson r with the same variant's baseline call,
                      sign-flip rate (|baseline quantile| >= 0.9 tracks), max |delta quantile|, median |delta raw|
"""
import argparse, glob, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--results", default=f"{ROOT}/results")
ap.add_argument("--manifest", default=f"{ROOT}/data/processed/manifest/calls.tsv")
args = ap.parse_args()
RES = args.results
OUT = f"{RES}/merged"; os.makedirs(OUT, exist_ok=True)

shards = sorted(glob.glob(f"{RES}/shard_*"))
keys, col_of = [], {}
parts = []
for sh in shards:
    f = pd.read_csv(f"{sh}/features.tsv", sep="\t", keep_default_na=False)
    remap = []
    for s, g, t in zip(f.scorer, f.gene, f.track):
        k = (s, g, t)
        if k not in col_of: col_of[k] = len(keys); keys.append(k)
        remap.append(col_of[k])
    for p in sorted(glob.glob(f"{sh}/part_*.npz")):
        parts.append((np.asarray(remap), np.load(p)))
F = len(keys)
ids = np.concatenate([z["call_id"] for _, z in parts])
raw = np.full((len(ids), F), np.nan, np.float32); qq = np.full((len(ids), F), np.nan, np.float16)
i = 0
for remap, z in parts:
    n, w = z["raw"].shape
    raw[i:i+n, remap[:w]] = z["raw"]; qq[i:i+n, remap[:w]] = z["quantile"]; i += n
order = np.argsort(ids, kind="stable"); ids, raw, qq = ids[order], raw[order], qq[order]
assert len(np.unique(ids)) == len(ids), "duplicate call ids across shards"
M = pd.read_csv(args.manifest, sep="\t").set_index("call_id").loc[ids].reset_index()
feat = pd.DataFrame(keys, columns=["scorer", "gene", "track"])
feat.to_csv(f"{OUT}/features.tsv", sep="\t", index_label="col")
M.to_csv(f"{OUT}/calls.tsv", sep="\t", index=False)
np.save(f"{OUT}/raw.npy", raw); np.save(f"{OUT}/quantile.npy", qq)
print(f"merged {len(ids)} calls x {F} features; manifest has "
      f"{len(pd.read_csv(args.manifest, sep=chr(9), usecols=[0]))} calls")

base_row = dict(zip(M.loc[M.family == "baseline", "var_idx"], M.index[M.family == "baseline"]))
groups = {s: np.where(feat.scorer.to_numpy() == s)[0] for s in feat.scorer.unique()}
rows = []
for r in M.itertuples():
    b = base_row.get(r.var_idx)
    if b is None or r.family == "baseline": continue
    for s, c in groups.items():
        x0, x1 = raw[b, c], raw[r.Index, c]
        q0, q1 = qq[b, c].astype(np.float32), qq[r.Index, c].astype(np.float32)
        ok = np.isfinite(x0) & np.isfinite(x1)
        if ok.sum() < 3: continue
        strong = ok & (np.abs(q0) >= 0.9) & np.isfinite(q1)
        rows.append(dict(call_id=r.call_id, var_idx=r.var_idx, family=r.family, condition=r.condition,
                         var_type=r.var_type, scorer=s, n_feat=int(ok.sum()),
                         pearson_r=float(np.corrcoef(x0[ok], x1[ok])[0, 1]) if np.std(x0[ok]) > 0 and np.std(x1[ok]) > 0 else np.nan,
                         sign_flip_rate_strong=float(np.mean(np.sign(q0[strong]) != np.sign(q1[strong]))) if strong.any() else np.nan,
                         n_strong=int(strong.sum()),
                         max_abs_dq=float(np.nanmax(np.abs(q1[ok] - q0[ok]))) if np.isfinite(q0[ok]).any() else np.nan,
                         median_abs_draw=float(np.median(np.abs(x1[ok] - x0[ok])))))
S = pd.DataFrame(rows); S.to_csv(f"{OUT}/summary_vs_baseline.tsv", sep="\t", index=False)
print(S.groupby(["family", "condition"])[["pearson_r", "sign_flip_rate_strong", "max_abs_dq"]].median().round(3).to_string())
