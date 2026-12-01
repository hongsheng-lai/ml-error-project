#!/usr/bin/env python3
"""Raw AlphaGenome 2 BRCA1 track scores -> one scalar per call, as alphagenome1_local/score_rna.py does for AlphaGenome 1.

score = mean over the 5 RNA-seq tracks of raw / per-track MAD, the MAD taken over the Pathogenic-core
focal_alone calls (1.4826 x median absolute deviation). For focal_with_bg rows the raw value is already
score(B+F) - score(B) = s(F|B). Writes output/scores_alphagenome2.tsv (call_id, score) for
../scripts/03_analyze.py --model alphagenome2, and prints the replicate (determinism) check.
"""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "output")

R = pd.read_csv(os.path.join(OUT, "raw_tracks_alphagenome2.tsv"), sep="\t", index_col="call_id")
C = pd.read_csv(os.path.join(ROOT, "data", "calls.tsv"), sep="\t", keep_default_na=False).set_index("call_id")
F = pd.read_csv(os.path.join(ROOT, "data", "focal.tsv"), sep="\t", keep_default_na=False)
core = set(F[F["set"] == "pathogenic_core_1589"].focal_id)

base = C.index[(C.kind == "focal_alone") & C.focal_id.isin(core)]
R0 = R.reindex(base)
assert R0.notna().all(axis=1).mean() > 0.99, "focal_alone calls of the core variants are missing"
mad = (R0 - R0.median()).abs().median() * 1.4826
keep = mad > 0
s = (R.loc[:, keep] / mad[keep]).mean(axis=1)

rep = s[s.index >= 1_000_000]
orig = s.reindex(rep.index - 1_000_000).to_numpy()
x = s.reindex(base)
scal = float(np.median(np.abs(x - np.median(x))) * 1.4826)
rep_info = dict(n=int(len(rep)), max_abs_diff_mad=float(np.nanmax(np.abs(rep.to_numpy() - orig)) / scal)
                if len(rep) else None, identical=bool(np.array_equal(rep.to_numpy(), orig)) if len(rep) else None)
print(f"replicate check: {rep_info}")

main = s[s.index < 1_000_000]
pd.DataFrame({"call_id": main.index, "score": main.to_numpy()}).to_csv(
    os.path.join(OUT, "scores_alphagenome2.tsv"), sep="\t", index=False)
json.dump(dict(per_track_mad=mad.round(6).to_dict(), tracks_kept=int(keep.sum()), n_core_baseline=len(base),
               n_calls_scored=int(main.notna().sum()), replicate=rep_info),
          open(os.path.join(OUT, "normalisation.json"), "w"), indent=1)
print(f"{int(main.notna().sum())} calls scored, {int(keep.sum())}/{len(mad)} tracks -> output/scores_alphagenome2.tsv")
