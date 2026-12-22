"""Borzoi replication of the AlphaGenome BRCA1 indel-phase study (runs 1-3 + run 4) -> data/manifest_core.tsv,
data/manifest_reps.tsv.

Same variants, offsets and conditions as the AlphaGenome runs, with the gaps filled (AlphaGenome's run 4 reused
offsets 0, 1, 4 from earlier runs; here everything is computed fresh in one run):
  core   every focal variant (1,992): offsets 0,1,4,16,37,64,128,129 and reverse strand (rc, offset 0);
         the benchmark's random-phase subset at 28,51,75,97; every indel/MNV at 2,3,5,6,7 (E11a);
         Benign SNVs at 2,3 (E14); right-aligned form of 691 indels, variant-centred (right_plus)
  E10    the 56 run-4 ground-truth variants at every offset 0..127 (the ones not already in core)
  E12    stitching OFF: every indel/MNV at 0,1; E10 variants at 0..7
  E13    grid-anchored windows (start snapped down to a multiple of 128), left and right forms
  fp32   the 90-variant x {0,1,128} float32 control used for AlphaGenome
  reps   (separate manifest) E10 x offsets 0..127 with Borzoi replicates 1,2,3
Window: W = 524,288 bp, start = (s0+e0+1)//2 - W//2 + shift (AlphaGenome's rule). That start differs from
AlphaGenome's 1 Mb start by exactly 262,144 = 2048*128 bp, so offset o puts the DNA at the same 128-bp grid phase
in both models.
"""
import os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{ROOT}/data"
W = 786_432

V = pd.read_csv(f"{D}/bench_variants.tsv", sep="\t")
BC = pd.read_csv(f"{D}/bench_calls.tsv", sep="\t")
AG4 = pd.read_csv(f"{D}/ag_run4_calls.tsv", sep="\t")
FP = pd.read_csv(f"{D}/ag_fp32_control_calls.tsv", sep="\t")
E10 = sorted(AG4[AG4.exp == "E10"].var_idx.unique())
assert len(E10) == 56


def win_start(pos, ref, shift):
    s0 = int(pos) - 1; e0 = s0 + len(ref)
    return (s0 + e0 + 1) // 2 - W // 2 + int(shift)


rows = []


def add(v, exp, condition, shift, strand="+", stitch=1, dtype="bfloat16", replicate=0, pos=None, ref=None, alt=None):
    pos = int(v.pos if pos is None else pos); ref = v.ref if ref is None else ref; alt = v.alt if alt is None else alt
    rows.append(dict(var_idx=int(v.var_idx), exp=exp, condition=condition, pos=pos, ref=ref, alt=alt,
                     var_type=v.var_type, len_change=len(alt) - len(ref), shift=int(shift),
                     win_start=win_start(pos, ref, shift), strand=strand, stitch=int(stitch), dtype=dtype,
                     replicate=int(replicate)))


ind = V.is_indel.to_numpy()  # indels and length-0 MNVs
rand = set(BC[BC.condition == "offset28"].var_idx)
core_offs = (0, 1, 4, 16, 37, 64, 128, 129)
for v in V.itertuples():
    for o in core_offs:
        add(v, "core", f"offset{o}", o)
    add(v, "core", "rc", 0, strand="-")
    if v.var_idx in rand:
        for o in (28, 51, 75, 97):
            add(v, "core", f"offset{o}", o)
    if v.is_indel:
        for o in (2, 3, 5, 6, 7):
            add(v, "core", f"offset{o}", o)
        for o in (0, 1):
            add(v, "E12", f"nostitch_offset{o}", o, stitch=0)
    elif v.category == "Benign SNV":
        for o in (2, 3):
            add(v, "core", f"offset{o}", o)
    if v.var_idx in E10:
        have = set(core_offs) | {2, 3, 5, 6, 7} | ({28, 51, 75, 97} if v.var_idx in rand else set())
        for o in range(128):
            if o not in have:
                add(v, "E10", f"offset{o}", o)
        for o in range(2, 8):
            add(v, "E12", f"nostitch_offset{o}", o, stitch=0)

Vi = V.set_index("var_idx")
R = BC[BC.condition == "right_plus"]
for r in R.itertuples():
    v = Vi.loc[r.var_idx]
    vv = pd.Series(dict(var_idx=r.var_idx, pos=v.pos, ref=v.ref, alt=v.alt, var_type=v.var_type))
    add(vv, "core", "right_plus", 0, pos=r.pos, ref=r.ref, alt=r.alt)
    for form, (p, rf, al) in (("left", (v.pos, v.ref, v.alt)), ("right", (r.pos, r.ref, r.alt))):
        b = win_start(p, rf, 0)
        add(vv, "E13", f"grid_{form}", -(b % 128), pos=p, ref=rf, alt=al)

for r in FP.itertuples():
    v = Vi.loc[r.var_idx]
    vv = pd.Series(dict(var_idx=r.var_idx, pos=v.pos, ref=v.ref, alt=v.alt, var_type=v.var_type))
    add(vv, "fp32", f"fp32_{r.condition}", r.shift, dtype="float32")

M = pd.DataFrame(rows)
assert not M.duplicated(["var_idx", "condition", "pos", "ref", "alt", "replicate"]).any()
assert (M[M.exp == "E13"].win_start % 128 == 0).all()
# map to the benchmark call_ids (evaluate.py works on those)
key = BC.assign(k=BC.var_idx.astype(str) + "|" + BC.condition)
bmap = dict(zip(key.k, key.call_id))
M["bench_call_id"] = (M.var_idx.astype(str) + "|" + M.condition).map(bmap).fillna(-1).astype(int)
M.loc[M.exp != "core", "bench_call_id"] = -1
M = M.sort_values(["var_idx", "exp", "shift"], kind="stable").reset_index(drop=True)
M.insert(0, "call_id", np.arange(len(M)))
M.to_csv(f"{D}/manifest_core.tsv", sep="\t", index=False)

reps = []
for r in (1, 2, 3):
    for v in V[V.var_idx.isin(E10)].itertuples():
        for o in range(128):
            reps.append(dict(var_idx=int(v.var_idx), exp=f"rep{r}", condition=f"offset{o}", pos=int(v.pos), ref=v.ref,
                             alt=v.alt, var_type=v.var_type, len_change=len(v.alt) - len(v.ref), shift=o,
                             win_start=win_start(v.pos, v.ref, o), strand="+", stitch=1, dtype="bfloat16", replicate=r,
                             bench_call_id=-1))
RP = pd.DataFrame(reps)
RP.insert(0, "call_id", np.arange(1_000_000, 1_000_000 + len(RP)))
RP.to_csv(f"{D}/manifest_reps.tsv", sep="\t", index=False)

nf = lambda m: int((m.len_change != 0).sum() * 3 + (m.len_change == 0).sum() * 2 - (m.stitch == 0).sum() * 1)
print(M.groupby("exp").size().to_string())
print(f"core manifest {len(M)} calls, {nf(M)} forwards; benchmark-mapped {int((M.bench_call_id >= 0).sum())}")
print(f"reps manifest {len(RP)} calls, {nf(RP)} forwards")
