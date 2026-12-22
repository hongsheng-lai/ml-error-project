"""Benchmark-01 conditions this model's manifest does not already cover, taken verbatim (same
var_idx, pos, ref, alt, strand) from the benchmark's own call table so that every model is scored
on exactly the same alleles.  Only the window start is recomputed, with the model's own W."""
import os, sys
import pandas as pd

PROJ, W = sys.argv[1], int(sys.argv[2])
D = f"{PROJ}/data"
B01 = os.path.expanduser("~/ml-error-project/benchmarks/01_indel_phase_brca1/data/calls.tsv")
WANT = ["offset1", "offset4", "offset16", "offset37", "offset64", "offset128", "offset100000",
        "rc", "right_plus"]
COLS = ["call_id", "var_idx", "exp", "condition", "pos", "ref", "alt", "var_type", "len_change",
        "shift", "win_start", "strand", "stitch", "dtype", "replicate", "bg"]


def win_start(pos, ref, shift):
    s0 = int(pos) - 1; e0 = s0 + len(ref)
    return (s0 + e0 + 1) // 2 - W // 2 + int(shift)


C = pd.read_csv(B01, sep="\t")
M = pd.read_csv(f"{D}/manifest_core.tsv", sep="\t")
vt = M.drop_duplicates("var_idx").set_index("var_idx").var_type
have = set(zip(M.var_idx, M.condition))
C = C[C.condition.isin(WANT)].copy()
print("benchmark-01 calls in the wanted conditions:", len(C))
C["key"] = list(zip(C.var_idx, C.condition))
C = C[~C.key.isin(have)]
rows = []
for c in C.itertuples():
    shift = 0 if c.condition in ("rc", "right_plus") else int(c.condition.replace("offset", ""))
    rows.append(dict(call_id=0, var_idx=int(c.var_idx), exp="gap", condition=c.condition, pos=int(c.pos),
                     ref=c.ref, alt=c.alt, var_type=vt.get(int(c.var_idx), "SNV"),
                     len_change=len(c.alt) - len(c.ref), shift=shift,
                     win_start=win_start(c.pos, c.ref, shift), strand=c.strand, stitch=1,
                     dtype="bfloat16", replicate=0, bg=""))
G = pd.DataFrame(rows)
if G.empty:
    print(f"{PROJ}: nothing missing"); sys.exit()
G["call_id"] = 2_000_000 + pd.RangeIndex(len(G))
G[COLS].to_csv(f"{D}/manifest_gap.tsv", sep="\t", index=False)
print(f"{PROJ}: manifest_gap.tsv {len(G)} calls")
print(G.condition.value_counts().to_string())
