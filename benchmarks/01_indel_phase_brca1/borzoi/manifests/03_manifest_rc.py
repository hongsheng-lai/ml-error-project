"""Preprint protocol on E10 (Korsakova et al. Methods 5.2: 4 replicates, forward + reverse complement averaged, stitched):
reverse-strand calls for the 56 E10 variants x offsets 0..127 x replicates 0..3 -> data/manifest_rc.tsv.
The forward-strand halves already exist (core/E10 for replicate 0, manifest_reps for 1-3)."""
import os
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = pd.read_csv(f"{ROOT}/data/manifest_reps.tsv", sep="\t")
base = R[R.replicate == 1].copy()
out = []
for r in range(4):
    x = base.copy(); x["replicate"] = r; x["exp"] = f"rc_rep{r}"; x["strand"] = "-"; out.append(x)
M = pd.concat(out, ignore_index=True)
M["call_id"] = np.arange(2_000_000, 2_000_000 + len(M))
M.to_csv(f"{ROOT}/data/manifest_rc.tsv", sep="\t", index=False)
print(len(M), "calls", M.groupby("exp").size().to_dict())
