"""manifest_bg.tsv built directly from benchmark 02's own call table, keeping its call_id, so the
benchmark's frozen analysis script (scripts/03_analyze.py) can be run on the result unchanged."""
import os, sys
import pandas as pd

PROJ, W = sys.argv[1], int(sys.argv[2])
BEN = os.path.expanduser("~/ml-error-project/benchmarks/02_background_invar_brca1")
C = pd.read_csv(f"{BEN}/data/calls.tsv", sep="\t", keep_default_na=False)
assert (C.ref.str.len() == 1).all() and (C.alt.str.len() == 1).all(), "every call must be an SNV"

# A focal call is centred on its focal variant, so a pair and its baseline share one window and
# eps is a difference at a fixed window.  A background-alone call cannot use that rule: backgrounds
# reach 130 kb outside BRCA1, and Borzoi predicts only the middle 196,608 bp of its input, so a
# window centred on a distant background leaves part of the gene outside the predicted region.
# Those calls are therefore centred on the gene, which is what s(B alone) is read over anyway.
EX = pd.read_csv(f"{PROJ}/data/brca1_exons.tsv", sep="\t")
GENE_MID = (int(EX.start0.min()) + int(EX.end0.max())) // 2

rows = []
for c in C.itertuples():
    s0 = int(c.pos) - 1
    rows.append(dict(call_id=int(c.call_id), var_idx=int(c.call_id), exp="bg", condition=c.kind,
                     pos=int(c.pos), ref=c.ref, alt=c.alt, var_type="SNV", len_change=0, shift=0,
                     win_start=(GENE_MID if c.kind == "bg_alone" else s0 + 1) - W // 2, strand="+", stitch=0,
                     dtype="bfloat16", replicate=0, bg=c.bg_keys,
                     tier=c.tier, pair_id=c.pair_id, focal_id=c.focal_id))
M = pd.DataFrame(rows)

# A model predicts only part of its input.  A background-alone call whose own variant falls outside
# that predicted region cannot be scored at the gene-centred window, and re-centring it on the
# background would crop the gene instead.  Those calls are dropped; s(B alone) feeds only the
# secondary "is this background inert for the model" filter, never a reported comparison.
NB, BIN = (24576, 32) if W == 786_432 else (6144, 32)
CROP = (W - NB * BIN) // 2
lo = GENE_MID - W // 2 + CROP
drop = (M.condition == "bg_alone") & ((M.pos - 1 < lo) | (M.pos - 1 >= lo + NB * BIN))
if drop.any():
    print(f"  dropped {int(drop.sum())} background-alone calls outside the predicted region")
M = M[~drop]
M.to_csv(f"{PROJ}/data/manifest_bg.tsv", sep="\t", index=False)
print(f"{PROJ}: manifest_bg.tsv {len(M)} calls")
print(M.condition.value_counts().to_string())

# usage:  python 02_manifest_bg.py <project dir> <input window W>
#   cerberus: W = 786432      borzoi: W = 524288
