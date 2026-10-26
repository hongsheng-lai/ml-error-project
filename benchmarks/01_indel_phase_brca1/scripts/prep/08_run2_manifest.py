"""Run-2 manifest (next_run/PLAN.md): Part A (robustness experiments) + Part B (calibration mini-test).

Outputs  next_run/calls.tsv   one row = one score_variant() call; columns of run 1 + strand, edit_key, part, exp
         next_run/edits.json  edit_key -> [[start0, end0, alt, ref], ...] (see run/contexts.py)
         next_run/panels.tsv  which variants are in P600 / PNT-SNV / B200 / B3
Call ids start at 100000 (run 1 / future_run use 0..73048). Benign focal variants get var_idx 100000 + benign_idx.
Run with ~/assembly/hprc_liftoff/tools/env/bin/python prep/08_run2_manifest.py
"""
import gzip, json, os, re, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/run")
from contexts import EditedContext  # noqa: E402

D = f"{ROOT}/data/processed"; OUT = f"{ROOT}/next_run"
CTX_START, CTX_END = 41_500_000, 44_700_000
L = 1 << 20
SEED = 20261015
E1_SHIFTS = [4, 16, 129]
B_PHASES = [28, 51, 75, 97]                 # Part B random phases (spread over (0,128), fixed in PLAN.md)
B3_SHIFTS = [1, 16, 37]
BANDS = {"A": (10, 1_000), "B": (1_000, 10_000), "C": (10_000, 100_000), "D": (100_000, 10**9)}
HG002 = ["HG002.maternal", "HG002.paternal"]
BRCA1 = (43_044_295, 43_125_483)

def read_fasta(p):
    return "".join(l.strip() for l in open(p) if not l.startswith(">")).upper()
REF = read_fasta(f"{D}/ref/grch38_chr17_41.5-44.7M.fa")
P = pd.read_csv(f"{D}/variants/brca1_pathogenic.tsv", sep="\t")
B = pd.read_csv(f"{D}/variants/benign_snv_pool.tsv", sep="\t")
core = pd.read_csv(f"{D}/manifest/calls.tsv", sep="\t")
proj = pd.read_csv(f"{D}/hprc/projection_all.tsv", sep="\t").set_index(["var_idx", "hap"])
CV = core.drop_duplicates("var_idx")[["var_idx"]].merge(P)

# ---------------- panels
trunc = CV.consequence.isin(["frameshift_variant", "nonsense"])
nt = CV[~trunc]
ns = CV[CV.consequence == "nonsense"].sample(162, random_state=SEED)
fs = CV[CV.consequence == "frameshift_variant"]
fs = pd.concat([fs[fs.var_type == "DEL"].sample(81, random_state=SEED), fs[fs.var_type == "INS"].sample(80, random_state=SEED)])
P600 = pd.concat([nt, ns, fs]).sort_values("var_idx")
PNT = P600[(~P600.consequence.isin(["frameshift_variant", "nonsense"])) & (P600.var_type == "SNV")]
B3 = pd.concat([P600[P600.var_type == "SNV"].sample(50, random_state=SEED),
                P600[P600.var_type != "SNV"].sample(50, random_state=SEED)]).sort_values("var_idx")
inb = B[(B.pos >= BRCA1[0]) & (B.pos <= BRCA1[1])]
B150 = inb.sample(150, random_state=SEED).sort_values("benign_idx")
BF = pd.DataFrame(dict(var_idx=100000 + B150.benign_idx, clinvar_id=B150.clinvar_id, pos=B150.pos, ref=B150.ref,
                       alt=B150.alt, var_type="SNV", consequence="benign_focal"))

# ---------------- injection pools
def other_gene_pathogenic():
    out = []
    with gzip.open(f"{ROOT}/data/raw/clinvar/clinvar.vcf.gz", "rt") as fh:
        for l in fh:
            if l[0] == "#" or not l.startswith("17\t"): continue
            f = l.split("\t"); pos = int(f[1])
            if not CTX_START < pos <= CTX_END or len(f[3]) != 1 or len(f[4]) != 1 or f[4] not in "ACGT": continue
            if "CLNSIG=Pathogenic;" in f[7] and "BRCA1:672" not in f[7] and REF[pos - 1 - CTX_START] == f[3]:
                out.append((pos, f[3], f[4]))
    return pd.DataFrame(sorted(set(out)), columns=["pos", "ref", "alt"])
OTH = other_gene_pathogenic()
PSNV = P[P.var_type == "SNV"][["pos", "ref", "alt"]].drop_duplicates("pos")

def dist(v, pos):
    s, e = v.pos - 1, v.pos - 1 + len(v.ref)
    p = pos - 1
    return np.maximum(0, np.maximum(s - p, p - (e - 1)))

def nearest(v, pool, band):
    lo, hi = BANDS[band]
    d = dist(v, pool.pos.to_numpy())
    ok = np.where((d > lo) & (d <= hi) & (pool.pos.to_numpy() != v.pos))[0]
    if not len(ok): return None
    return pool.iloc[ok[np.argmin(d[ok])]]

# ---------------- HG002 SNV / indel edit lists from the minimap2 cs alignments (same blocks as the scaffolds)
CS_RE = re.compile(r"(:\d+|\*[a-z][a-z]|\+[a-z]+|-[a-z]+)")
COMP = str.maketrans("ACGTN", "TGCAN")
rc = lambda s: s.translate(COMP)[::-1]
def hap_edits(hap):
    chains = pd.read_csv(f"{D}/hprc/{hap}.chains.tsv", sep="\t")
    snv, ind = [], []
    for line in open(f"{D}/hprc_paf/{hap}.paf"):
        c = line.rstrip("\n").split("\t")
        tags = dict(t.split(":", 2)[0::2] for t in c[12:])
        if tags.get("tp", "P") != "P": continue
        qs, qe, strand, tname, ts, mapq = int(c[2]), int(c[3]), c[4], c[5], int(c[7]), int(c[11])
        if qe - qs < 100_000 or mapq < 30: continue
        if not ((chains.contig == tname) & (chains.strand == strand)).any(): continue
        qq = 0
        for op in CS_RE.findall(tags["cs"]):
            if op[0] == ":":
                qq += int(op[1:])
            elif op[0] == "*":
                t, q = op[1].upper(), op[2].upper()
                Q = qs + qq if strand == "+" else qe - 1 - qq
                alt = t if strand == "+" else t.translate(COMP)
                snv.append([CTX_START + Q, CTX_START + Q + 1, alt, REF[Q]]); qq += 1
            elif op[0] == "+":   # GRCh38 bases absent from the haplotype -> deletion
                n = len(op) - 1
                Qs = qs + qq if strand == "+" else qe - qq - n
                ind.append([CTX_START + Qs, CTX_START + Qs + n, "", REF[Qs:Qs + n]]); qq += n
            else:                # haplotype bases absent from GRCh38 -> insertion
                s = op[1:].upper()
                Q = qs + qq if strand == "+" else qe - qq
                ind.append([CTX_START + Q, CTX_START + Q, s if strand == "+" else rc(s), ""])
    return snv, ind

# ---------------- rows
def window(v, shift=0):
    s0, e0 = v.pos - 1, v.pos - 1 + len(v.ref)
    c = (s0 + e0 + 1) // 2
    return c - L // 2 + shift

rows, edits = [], {}
def add(v, part, exp, family, condition, shift=0, strand="+", context="grch38", edit_key="", hap_pos0=-1):
    rows.append(dict(var_idx=int(v.var_idx), clinvar_id=v.clinvar_id, chrom="chr17", pos=int(v.pos), ref=v.ref, alt=v.alt,
                     var_type=v.var_type, family=family, condition=condition, seq_len=L, shift=shift,
                     win_start=window(v, shift), context=context, benign_key="", hap_scaffold_pos0=hap_pos0,
                     strand=strand, edit_key=edit_key, part=part, exp=exp))

# Part A
for v in P600.itertuples():
    for t in E1_SHIFTS:
        add(v, "A", "E1", "shift", f"tau{t}", shift=t)
for v in CV.itertuples():
    add(v, "A", "E2", "rc", "rc", strand="-")
n_skip = 0
for v in P600.itertuples():
    for band in "ABCD":
        b = nearest(v, B, band)
        if band != "D":
            key = f"{v.var_idx}:benign{band}"; edits[key] = [[int(b.pos) - 1, int(b.pos), b.alt, b.ref]]
            add(v, "A", "E3", "edit1", f"benign_{band}", context="edit", edit_key=key)
            p = nearest(v, PSNV, band)
        else:
            p = nearest(v, OTH, band)
        if p is not None:   # 4 variants have no Pathogenic SNV within 1 kb: that call is skipped
            key = f"{v.var_idx}:path{band}"; edits[key] = [[int(p.pos) - 1, int(p.pos), p.alt, p.ref]]
            add(v, "A", "E3", "edit1", f"path_{band}", context="edit", edit_key=key)
        key = f"{v.var_idx}:del1{band}"; edits[key] = [[int(b.pos) - 1, int(b.pos), "", REF[int(b.pos) - 1 - CTX_START]]]
        add(v, "A", "E3", "edit1", f"del1_{band}", context="edit", edit_key=key)
for hap in HG002:
    snv, ind = hap_edits(hap)
    edits[f"{hap}:snv"], edits[f"{hap}:indel"] = snv, ind
    print(f"{hap}: {len(snv)} SNVs, {len(ind)} indels in the 3.2 Mb context")
    for v in CV.itertuples():
        if proj.loc[(v.var_idx, hap)].status != "ok": n_skip += 1; continue
        for kind in ("snv", "indel"):
            add(v, "A", "E4", "hap_decomp", f"{hap}.{kind}only", context="edit", edit_key=f"{hap}:{kind}")
# Part B
for v in BF.itertuples():
    add(v, "B", "B1", "baseline", "L1048576")
    for t in [1, 37, 64, 4, 16] + B_PHASES:
        add(v, "B", "B1", "shift", f"tau{t}", shift=t)
    add(v, "B", "B1", "rc", "rc", strand="-")
for v in PNT.itertuples():
    for t in B_PHASES:
        add(v, "B", "B2", "shift", f"tau{t}", shift=t)
for v in B3.itertuples():
    for hap in HG002:
        pr = proj.loc[(v.var_idx, hap)]
        if pr.status != "ok": continue
        for t in B3_SHIFTS:
            add(v, "B", "B3", "hprc_shift", f"{hap}.tau{t}", shift=t, context=f"hprc:{hap}", hap_pos0=int(pr.scaffold_pos0))

M = pd.DataFrame(rows)
M.insert(0, "call_id", range(100000, 100000 + len(M)))

# ---------------- checks
ctx = {k: EditedContext(REF, CTX_START, e) for k, e in edits.items()}   # asserts REF + no overlaps
for r in M[M.context == "edit"].itertuples():
    ec = ctx[r.edit_key]
    st = ec.served_start(r.pos - 1, r.pos - 1 + len(r.ref))             # asserts no overlap with focal
    i = r.pos - 1 - st
    assert ec.seq[i:i + len(r.ref)] == r.ref, (r.call_id, r.edit_key)
for k, e in edits.items():
    if ":" in k and k.split(":")[1][:4] in ("beni", "path", "del1"):
        assert len(e) == 1
# HG002: SNV + indel edits together must reproduce the scaffold around every focal variant (+-20 kb)
scaf = {h: read_fasta(f"{D}/hprc/{h}.scaffold.fa") for h in HG002}
for hap in HG002:
    both = EditedContext(REF, CTX_START, edits[f"{hap}:snv"] + edits[f"{hap}:indel"])
    bad = 0; tested = 0
    for v in CV.itertuples():
        pr = proj.loc[(v.var_idx, hap)]
        if pr.status != "ok": continue
        st = both.served_start(v.pos - 1, v.pos)
        i = v.pos - 1 - st; j = int(pr.scaffold_pos0)
        tested += 1; bad += both.seq[i - 20000:i + 20000] != scaf[hap][j - 20000:j + 20000]
    print(f"{hap}: SNV+indel edits reproduce the scaffold (+-20 kb) for {tested - bad}/{tested} variants")
    assert bad == 0
os.makedirs(OUT, exist_ok=True)
M.to_csv(f"{OUT}/calls.tsv", sep="\t", index=False)
json.dump(edits, open(f"{OUT}/edits.json", "w"))
pd.concat([P600.assign(panel="P600")[["var_idx", "panel"]], PNT.assign(panel="PNT_SNV")[["var_idx", "panel"]],
           B3.assign(panel="B3")[["var_idx", "panel"]], BF.assign(panel="B150")[["var_idx", "panel"]]]
          ).to_csv(f"{OUT}/panels.tsv", sep="\t", index=False)
print(M.groupby(["part", "exp", "condition"]).size().to_string())
print("HG002 (variant, hap) pairs skipped (REF mismatch / not ok):", n_skip // 1)
n_snv = (M.var_type == "SNV").groupby(M.part).sum(); n_all = M.groupby("part").size()
for p in "AB":
    gh = (n_snv[p] * 4.18 + (n_all[p] - n_snv[p]) * 4.78) / 3600
    print(f"part {p}: {n_all[p]} calls, {gh:.1f} GPU-h of calls")
print("total calls", len(M))
