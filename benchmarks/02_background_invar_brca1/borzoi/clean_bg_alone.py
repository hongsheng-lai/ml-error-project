"""Drop the background-alone calls from results/bg so they are re-scored.

They were first run with a window centred on the background variant itself.  Backgrounds reach
130 kb outside BRCA1, and Borzoi predicts only the middle 196,608 bp of its input, so that rule
puts part of the gene outside the predicted region; both models now centre these calls on the
gene instead.  Everything else in results/bg is unaffected and is kept.
"""
import glob, os, sys
import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else "results/bg"
LO = 14671          # first bg_alone call_id in benchmark 02's call table
removed = kept = 0
for f in sorted(glob.glob(f"{OUT}/shard_*/part_*.npz")):
    z = np.load(f)
    keep = z["call_id"] < LO
    if keep.all():
        kept += int(keep.sum()); continue
    if not keep.any():
        removed += len(z["call_id"]); os.remove(f); continue
    np.savez_compressed(f, **{k: z[k][keep] for k in z.files})
    removed += int((~keep).sum()); kept += int(keep.sum())
print(f"{OUT}: dropped {removed} background-alone calls, kept {kept}")
