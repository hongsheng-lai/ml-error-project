"""Build the AlphaGenome call manifest: one row = one score_variant() call
(= one REF+ALT forward pair) for a focal variant in one context.

Families (per focal BRCA1 Pathogenic variant)
  baseline : GRCh38, 1,048,576 bp window centred on the variant (AlphaGenome default)
  flank    : GRCh38, centred, L in FLANKS
  shift    : GRCh38, 1 Mb window shifted by tau bp (variant sits tau bp left of centre)
  benign   : GRCh38 1 Mb baseline window + ClinVar Benign SNVs injected into BOTH
             REF and ALT sequences (see BENIGN_CONDITIONS)
  hprc     : 1 Mb window centred on the variant's projected position in an HPRC
             haplotype (GRCh38-oriented scaffold from 04_hprc_project.py)
"""
import os, json, hashlib
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{ROOT}/data/processed"
BASE_L = 1 << 20
FLANKS = [1 << 19, 1 << 18, 1 << 17, 1 << 15, 1 << 14]   # 524,288 262,144 131,072 32,768 16,384
SHIFTS = [1, 37, 64, 128, 100_000]
HAPS = ["HG002.maternal", "HG002.paternal", "NA19240.maternal", "NA19240.paternal",
        "HG005.maternal", "HG005.paternal"]
EXCLUDE_BP = 10            # benign SNVs within this distance of the focal REF span are never injected
FAR_BP = 100_000
CTX_START, CTX_END = 41_500_000, 44_700_000

P = pd.read_csv(f"{D}/variants/brca1_pathogenic.tsv", sep="\t")
B = pd.read_csv(f"{D}/variants/benign_snv_pool.tsv", sep="\t")
proj = pd.read_csv(f"{D}/hprc/projection_all.tsv", sep="\t").set_index(["var_idx", "hap"])
bpos = B.pos.to_numpy()

def window(v, L, shift=0):
    """Replicates alphagenome genome.Variant.reference_interval.resize(L).shift(shift) (unstranded)."""
    start, end = v.pos - 1, v.pos - 1 + len(v.ref)
    c = (start + end + 1) // 2   # Interval.center() rounds up for unstranded intervals
    s = c - L // 2
    return s + shift, s + shift + L

rows, bsets = [], {}
def add(v, family, condition, L, shift=0, context="grch38", benign_key="", hap_pos0=-1):
    rows.append(dict(var_idx=v.var_idx, clinvar_id=v.clinvar_id, chrom="chr17", pos=v.pos, ref=v.ref, alt=v.alt,
                     var_type=v.var_type, family=family, condition=condition, seq_len=L, shift=shift,
                     win_start=window(v, L, shift)[0], context=context, benign_key=benign_key,
                     hap_scaffold_pos0=hap_pos0))

for v in P.itertuples():
    add(v, "baseline", "L1048576", BASE_L)
    for L in FLANKS:
        add(v, "flank", f"L{L}", L)
    for t in SHIFTS:
        add(v, "shift", f"tau{t}", BASE_L, shift=t)
    # benign injection, relative to the baseline window
    ws, we = window(v, BASE_L)
    fs, fe = v.pos - 1, v.pos - 1 + len(v.ref)
    in_win = (bpos - 1 >= ws) & (bpos - 1 < we)
    dist = np.maximum(0, np.maximum(fs - (bpos - 1), (bpos - 1) - (fe - 1)))
    elig = np.where(in_win & (dist > EXCLUDE_BP))[0]
    rng = np.random.default_rng(int(hashlib.md5(str(v.clinvar_id).encode()).hexdigest()[:8], 16))
    conds = {
        "near1": elig[np.argsort(dist[elig], kind="stable")[:1]],
        "rand10": np.sort(rng.choice(elig, size=min(10, len(elig)), replace=False)),
        "far100k_all": elig[dist[elig] > FAR_BP],
        "all": elig,
    }
    for name, idx in conds.items():
        key = f"{v.var_idx}:{name}"
        bsets[key] = [int(i) for i in idx]
        add(v, "benign", name, BASE_L, context="benign", benign_key=key)
    for hap in HAPS:
        pr = proj.loc[(v.var_idx, hap)]
        if pr.status == "ok":
            add(v, "hprc", hap, BASE_L, context=f"hprc:{hap}", hap_pos0=int(pr.scaffold_pos0))

M = pd.DataFrame(rows)
M.insert(0, "call_id", range(len(M)))
M.to_csv(f"{D}/manifest/calls.full.tsv", sep="\t", index=False)
json.dump(bsets, open(f"{D}/manifest/benign_sets.json", "w"))
print(M.groupby(["family", "condition"]).size().to_string())
print("total calls:", len(M))
bs = pd.Series({k: len(x) for k, x in bsets.items()})
for c in ["near1", "rand10", "far100k_all", "all"]:
    s = bs[bs.index.str.endswith(":" + c)]
    print(f"benign {c}: n_snvs min/median/max = {s.min()}/{int(s.median())}/{s.max()}")
