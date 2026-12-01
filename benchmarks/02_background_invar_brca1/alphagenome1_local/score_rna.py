#!/usr/bin/env python3
"""Collapse AlphaGenome npz output to benchmark 01's scalar: RNA-seq BRCA1 effect = mean over BRCA1 RNA_SEQ
tracks of raw / per-track MAD, the MAD taken over the Pathogenic-core focal_alone calls of THIS run.
Output: output/scores_alphagenome.tsv (call_id, score), the input of ../scripts/03_analyze.py --model alphagenome.
Also prints the within-job replicate floor (replicate vs focal_alone, median |diff| in MAD units).
"""
import glob, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
ids, raws, feats = [], [], None
for d in sorted(glob.glob(f"{HERE}/output/shard_*")):
    f = pd.read_csv(f"{d}/features.tsv", sep="\t")
    feats = f if feats is None else feats
    assert f[["scorer", "gene", "track"]].equals(feats[["scorer", "gene", "track"]]), "feature layout differs across shards"
    for p in sorted(glob.glob(f"{d}/part_*.npz")):
        z = np.load(p); ids.append(z["call_id"]); r = z["raw"]
        raws.append(np.pad(r, ((0, 0), (0, len(f) - r.shape[1])), constant_values=np.nan))
ids, R = np.concatenate(ids), np.concatenate(raws)
M = pd.read_csv(f"{HERE}/output/manifest.tsv", sep="\t", keep_default_na=False).set_index("call_id").loc[ids]
F = pd.read_csv(f"{ROOT}/data/focal.tsv", sep="\t", keep_default_na=False)
core = set(F[F.set == "pathogenic_core_1589"].focal_id)
rna = np.where((feats.scorer == "RNA_SEQ") & (feats.gene == "BRCA1"))[0]
base = ((M.kind == "focal_alone") & M.focal_id.isin(core)).to_numpy()
R0 = R[base][:, rna]
mad = np.nanmedian(np.abs(R0 - np.nanmedian(R0, 0)), 0) * 1.4826
keep = mad > 0
s = np.nanmean(R[:, rna][:, keep] / mad[keep], 1)
out = pd.DataFrame(dict(call_id=ids, score=s))
rep = out[out.call_id >= 1_000_000].assign(orig=lambda d: d.call_id - 1_000_000).merge(out, left_on="orig", right_on="call_id")
if len(rep):
    x = out.set_index("call_id").score.loc[[c for c in ids if c in set(M.index[base])]]
    scal = float(np.median(np.abs(x - np.median(x))) * 1.4826)
    print(f"replicate floor: median |diff| = {np.median(np.abs(rep.score_x - rep.score_y)) / scal:.4f} MAD (n={len(rep)})")
out[out.call_id < 1_000_000].to_csv(f"{HERE}/output/scores_alphagenome.tsv", sep="\t", index=False)
print(f"{len(out)} calls, {keep.sum()} BRCA1 RNA-seq tracks -> output/scores_alphagenome.tsv")
