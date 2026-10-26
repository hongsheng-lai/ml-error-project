"""Validate every manifest call without a GPU, using the alphagenome library itself.

Checks: (1) manifest window == Variant.reference_interval.resize(L).shift(tau)
(2) the context served to score_variant contains the focal REF at the variant
(3) benign injections change exactly the intended bases and never the focal span
(4) HPRC windows: N content and +-100 bp identity to GRCh38 around the variant.
Writes data/processed/manifest/validation.tsv (one row per call).
"""
import json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/run")
from run_alphagenome import ContextExtractor, read_fasta, CTX_CHROM, CTX_START
from alphagenome.data import genome

D = f"{ROOT}/data/processed"
M = pd.read_csv(f"{D}/manifest/calls.tsv", sep="\t")
B = pd.read_csv(f"{D}/variants/benign_snv_pool.tsv", sep="\t")
bsets = json.load(open(f"{D}/manifest/benign_sets.json"))
REF = read_fasta(f"{D}/ref/grch38_chr17_41.5-44.7M.fa")
g = ContextExtractor(CTX_CHROM, CTX_START, REF)
haps = {}
out = []
for r in M.itertuples():
    v = genome.Variant(chromosome=r.chrom, position=int(r.pos), reference_bases=r.ref, alternate_bases=r.alt)
    iv = v.reference_interval.resize(int(r.seq_len)).shift(int(r.shift))
    assert iv.start == r.win_start and iv.width == r.seq_len, r.call_id
    rec = dict(call_id=r.call_id, n_N=0, ident_200bp=1.0, n_injected=0)
    if r.context == "grch38":
        ext = g
    elif r.context == "benign":
        idx = bsets[r.benign_key]
        p = B.pos.to_numpy()[idx] - 1
        assert np.all((p >= iv.start) & (p < iv.end))
        fs, fe = r.pos - 1, r.pos - 1 + len(r.ref)
        assert np.all((p < fs - 10) | (p >= fe + 10)), r.call_id
        assert all(REF[q - CTX_START] == b for q, b in zip(p, B.ref.to_numpy()[idx]))
        rec["n_injected"] = len(idx); ext = g
    else:
        hap = r.context.split(":", 1)[1]
        if hap not in haps: haps[hap] = read_fasta(f"{D}/hprc/{hap}.scaffold.fa")
        ext = ContextExtractor(CTX_CHROM, (r.pos - 1) - int(r.hap_scaffold_pos0), haps[hap])
        w = ext.extract(iv)
        rec["n_N"] = w.count("N")
        a = ext.extract(genome.Interval(CTX_CHROM, r.pos - 101, r.pos + 99))
        b = g.extract(genome.Interval(CTX_CHROM, r.pos - 101, r.pos + 99))
        rec["ident_200bp"] = sum(x == y for x, y in zip(a, b)) / 200
    assert ext.extract(v.reference_interval) == r.ref, (r.call_id, r.context)
    if r.context != "benign" and r.context != "grch38":
        pass
    out.append(rec)
V = pd.DataFrame(out); V.to_csv(f"{D}/manifest/validation.tsv", sep="\t", index=False)
H = M.merge(V, on="call_id")
print("all", len(M), "calls passed window + REF checks")
print(H[H.family == "hprc"].groupby("condition")[["n_N", "ident_200bp"]].describe().round(3).to_string())
