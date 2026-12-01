#!/usr/bin/env python3
"""Raw AlphaGenome 2 BRCA1 track scores -> one scalar per call (pre-registered, same as AlphaGenome 1).

  python make_scores.py
  python ../evaluate.py --pred output/predictions_rna_alphagenome2.tsv --normalize none \
                        --json output/metrics_alphagenome2.json

score = mean over the 5 RNA-seq tracks of (raw BRCA1 LFC / per-track MAD), where the per-track MAD is
1.4826 x median absolute deviation over the baseline (offset0) calls of the 1,589 core Pathogenic variants,
exactly as scripts/run/ag_data.py defines it for AlphaGenome 1. Tracks with zero MAD are dropped.
"""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
OUT = os.path.join(HERE, "output")

R = pd.read_csv(os.path.join(OUT, "raw_tracks_alphagenome2.tsv"), sep="\t", index_col="call_id")
C = pd.read_csv(os.path.join(BENCH, "data", "calls.tsv"), sep="\t").set_index("call_id")
V = pd.read_csv(os.path.join(BENCH, "data", "variants.tsv"), sep="\t").set_index("var_idx")

core = V.index[V["set"] == "pathogenic_core_1589"]
base = C[(C["condition"] == "offset0") & C["var_idx"].isin(core)].index
R0 = R.reindex(base)
assert R0.notna().all(axis=1).sum() >= 0.99 * len(core), "baseline calls of the core variants are missing"
mad = (R0 - R0.median()).abs().median() * 1.4826
keep = mad > 0
score = (R.loc[:, keep] / mad[keep]).mean(axis=1)

pd.DataFrame({"call_id": score.index, "score": score.to_numpy()}).to_csv(
    os.path.join(OUT, "predictions_rna_alphagenome2.tsv"), sep="\t", index=False)
json.dump(dict(per_track_mad=mad.round(6).to_dict(), tracks_kept=int(keep.sum()), n_core_baseline=len(base),
               n_calls_scored=int(score.notna().sum())),
          open(os.path.join(OUT, "normalisation.json"), "w"), indent=1)
print(f"{int(score.notna().sum())} calls scored; {int(keep.sum())}/{len(mad)} tracks kept; per-track MAD:")
print(mad.round(5).to_string())
