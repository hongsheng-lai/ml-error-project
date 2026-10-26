"""Tier-1 manifest (results.pdf v3, Section "Must-add experiments"): controls that decide the v2 claims.

  T1 repeat   : identical baseline call twice in the same job, 50 Benign SNV + 50 PNT-SNV + 50 P600 indels
                (within-job determinism; vs. the run-1/2 baseline = across-job/GPU repeat)
  T2 benign   : the 150 Benign focal SNVs (B150) in every family they lack: flank x5, +128/+129/+100 kb,
                benign-SNV sets x4, single edits x11, HPRC x6, HG002 split x4
  T3 bindel   : ClinVar Benign / Likely-benign / B/LB BRCA1 indels (new focal class): baseline, +1,+4,+16,+37,+64,
                +128,+129, reverse complement, HG002 mat/pat, 1-bp deletion 1-10 kb
  T4 repr     : indels whose right-aligned form differs from the VCF (left-aligned) form: the right-aligned form on
                the + strand and on the reverse strand. Same alleles, same sequences; only the indel anchor moves.
  F1 fp32     : 30 + 30 + 30 variants x (baseline, +1, +128) with float32 compute (separate manifest; AG_COMPUTE_DTYPE)

Outputs  tier1_run/calls.tsv, tier1_run/calls_fp32.tsv, tier1_run/edits.json, tier1_run/benign_sets.json,
         tier1_run/panels.tsv, data/processed/variants/benign_indels.tsv
Call ids start at 200000; Benign indel focal variants get var_idx 200000 + k.
Run with ~/assembly/hprc_liftoff/tools/env/bin/python prep/09_tier1_manifest.py
"""
import gzip, hashlib, json, os, re, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/run")
from contexts import EditedContext  # noqa: E402

D = f"{ROOT}/data/processed"; OUT = f"{ROOT}/tier1_run"
CTX_START, CTX_END = 41_500_000, 44_700_000
L = 1 << 20
SEED = 20261018
FLANKS = [1 << 19, 1 << 18, 1 << 17, 1 << 15, 1 << 14]
HAPS = ["HG002.maternal", "HG002.paternal", "NA19240.maternal", "NA19240.paternal", "HG005.maternal", "HG005.paternal"]
HG002 = HAPS[:2]
BANDS = {"A": (10, 1_000), "B": (1_000, 10_000), "C": (10_000, 100_000), "D": (100_000, 10**9)}
BRCA1 = (43_044_295, 43_125_483)
EXCLUDE_BP, FAR_BP = 10, 100_000


def read_fasta(p):
    return "".join(l.strip() for l in open(p) if not l.startswith(">")).upper()


REF = read_fasta(f"{D}/ref/grch38_chr17_41.5-44.7M.fa")
P = pd.read_csv(f"{D}/variants/brca1_pathogenic.tsv", sep="\t")
B = pd.read_csv(f"{D}/variants/benign_snv_pool.tsv", sep="\t")
panels = pd.read_csv(f"{ROOT}/next_run/panels.tsv", sep="\t")
core = pd.read_csv(f"{D}/manifest/calls.tsv", sep="\t")
run2 = pd.read_csv(f"{ROOT}/next_run/calls.tsv", sep="\t")
edits2 = json.load(open(f"{ROOT}/next_run/edits.json"))
CV = core.drop_duplicates("var_idx")[["var_idx"]].merge(P)
B150 = run2[run2.exp == "B1"].drop_duplicates("var_idx")[["var_idx", "clinvar_id", "pos", "ref", "alt", "var_type"]]
ref_at = lambda p0, n=1: REF[p0 - CTX_START:p0 - CTX_START + n]

# ---------------- Benign indel focal set (same ClinVar release as the Pathogenic set)
bi = []
for l in open(f"{ROOT}/data/raw/clinvar/chr17_40-46M.vcf"):
    if l[0] == "#": continue
    f = l.rstrip("\n").split("\t"); info = dict(x.split("=", 1) for x in f[7].split(";") if "=" in x)
    if "BRCA1:672" not in info.get("GENEINFO", "") or info.get("CLNSIG") not in ("Benign", "Likely_benign", "Benign/Likely_benign"):
        continue
    pos, ref, alt = int(f[1]), f[3], f[4]
    if len(ref) == 1 and len(alt) == 1: continue
    if "," in alt or not re.fullmatch("[ACGT]+", ref + alt) or max(len(ref), len(alt)) > 50: continue
    if ref_at(pos - 1, len(ref)) != ref: continue
    vt = "DEL" if len(alt) < len(ref) and ref[0] == alt[0] and len(alt) == 1 else "INS" if len(ref) == 1 and alt[0] == ref[0] else "MNV"
    bi.append(dict(clinvar_id=int(f[2]), pos=pos, ref=ref, alt=alt, clnsig=info["CLNSIG"], var_type=vt,
                   mc=info.get("MC", "").split(",")[0].split("|")[-1]))
BI = pd.DataFrame(bi).drop_duplicates(["pos", "ref", "alt"]).sort_values("pos").reset_index(drop=True)
BI.insert(0, "var_idx", 200000 + np.arange(len(BI)))
BI.to_csv(f"{D}/variants/benign_indels.tsv", sep="\t", index=False)


# ---------------- right-alignment of pure insertions / deletions (VCF anchor base kept)
def right_align(pos, ref, alt):
    """Left-aligned VCF indel -> equivalent right-aligned VCF indel, or None if it is already right-aligned / not pure."""
    if len(ref) > 1 and len(alt) == 1 and ref[0] == alt[0]:
        s0, seq, dele = pos, ref[1:], True          # deleted bases occupy 0-based [s0, s0+len)
    elif len(ref) == 1 and len(alt) > 1 and ref[0] == alt[0]:
        s0, seq, dele = pos, alt[1:], False         # inserted after 0-based position s0-1
    else:
        return None
    n, k = len(seq), 0
    while True:                                     # shift right while the next reference base equals the event's first base
        nxt = ref_at(s0 + k + (n if dele else 0))
        if nxt != seq[k % n]: break
        k += 1
    if k == 0: return None
    rot = seq[k % n:] + seq[:k % n]
    a0 = s0 + k - 1                                 # 0-based anchor position
    anchor = ref_at(a0)
    return (a0 + 1, anchor + rot, anchor) if dele else (a0 + 1, anchor, anchor + rot)


def check_equiv(pos, ref, alt, pos2, ref2, alt2):
    lo = min(pos, pos2) - 1 - 200; hi = max(pos + len(ref), pos2 + len(ref2)) + 200
    seg = REF[lo - CTX_START:hi - CTX_START]
    a = seg[:pos - 1 - lo] + alt + seg[pos - 1 - lo + len(ref):]
    b = seg[:pos2 - 1 - lo] + alt2 + seg[pos2 - 1 - lo + len(ref2):]
    assert ref_at(pos2 - 1, len(ref2)) == ref2 and a == b, (pos, ref, alt, pos2, ref2, alt2)


# ---------------- HPRC projection of new focal variants (same rules as prep/04_hprc_project.py)
CS_RE = re.compile(r"(:\d+|\*[a-z][a-z]|\+[a-z]+|-[a-z]+)")


def hap_projector(hap):
    chains = pd.read_csv(f"{D}/hprc/{hap}.chains.tsv", sep="\t")
    scaf = read_fasta(f"{D}/hprc/{hap}.scaffold.fa")
    blks = []
    for line in open(f"{D}/hprc_paf/{hap}.paf"):
        c = line.rstrip("\n").split("\t"); tags = dict(t.split(":", 2)[0::2] for t in c[12:])
        if tags.get("tp", "P") != "P": continue
        qs, qe, strand, tname, ts, mapq = int(c[2]), int(c[3]), c[4], c[5], int(c[7]), int(c[11])
        if qe - qs < 100_000 or mapq < 30: continue
        ch = chains[(chains.contig == tname) & (chains.strand == strand) & (chains.grch38_ctx_start <= qs) & (chains.grch38_ctx_end >= qe)]
        if not len(ch): continue
        ch = ch.iloc[0]
        segs, t, qq = [], ts, 0
        for op in CS_RE.findall(tags["cs"]):
            if op[0] == ":": n = int(op[1:]); segs.append((qq, t, n)); t += n; qq += n
            elif op[0] == "*": segs.append((qq, t, 1)); t += 1; qq += 1
            elif op[0] == "+": qq += len(op) - 1
            else: t += len(op) - 1
        blks.append((dict(qs=qs, qe=qe, strand=strand), ch, np.array(segs, np.int64)))

    def proj1(blk, segs, Q):
        if not (blk["qs"] <= Q < blk["qe"]): return None
        qq = Q - blk["qs"] if blk["strand"] == "+" else blk["qe"] - 1 - Q
        i = np.searchsorted(segs[:, 0], qq, side="right") - 1
        if i < 0: return None
        q0, t0, n = segs[i]
        return int(t0 + qq - q0) if qq < q0 + n else None

    def project(pos, ref):
        Q = pos - 1 - CTX_START; r = len(ref)
        for blk, ch, segs in blks:
            t1, t2 = proj1(blk, segs, Q), proj1(blk, segs, Q + r - 1)
            if t1 is None or t2 is None: continue
            if ch.strand == "+": s1, s2 = ch.scaffold_offset + t1 - ch.contig_start, ch.scaffold_offset + t2 - ch.contig_start
            else: s1, s2 = ch.scaffold_offset + ch.contig_end - 1 - t1, ch.scaffold_offset + ch.contig_end - 1 - t2
            if s2 - s1 != r - 1: return "indel_in_ref_span", -1
            return ("ok" if scaf[s1:s1 + r] == ref else "ref_mismatch"), int(s1)
        return "unmapped", -1
    return project


PROJ = {h: hap_projector(h) for h in HAPS}
# validate the re-implementation against prep/04 on 300 Pathogenic variants
old = pd.read_csv(f"{D}/hprc/projection_all.tsv", sep="\t").set_index(["var_idx", "hap"])
for v in CV.sample(300, random_state=1).itertuples():
    for h in HAPS:
        st, p0 = PROJ[h](v.pos, v.ref); o = old.loc[(v.var_idx, h)]
        assert st == o.status and (st != "ok" or p0 == o.scaffold_pos0), (v.var_idx, h, st, p0, o.status, o.scaffold_pos0)
print("HPRC projection re-implementation matches prep/04 on 300 variants x 6 haplotypes")

# ---------------- injection pools (as run 2)
PSNV = P[P.var_type == "SNV"][["pos", "ref", "alt"]].drop_duplicates("pos")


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


def dist(v, pos):
    s, e = v.pos - 1, v.pos - 1 + len(v.ref); p = pos - 1
    return np.maximum(0, np.maximum(s - p, p - (e - 1)))


def nearest(v, pool, band):
    lo, hi = BANDS[band]; d = dist(v, pool.pos.to_numpy())
    ok = np.where((d > lo) & (d <= hi) & (pool.pos.to_numpy() != v.pos))[0]
    return None if not len(ok) else pool.iloc[ok[np.argmin(d[ok])]]


def window(v, shift=0, Lw=L):
    s0, e0 = v.pos - 1, v.pos - 1 + len(v.ref); c = (s0 + e0 + 1) // 2
    return c - Lw // 2 + shift


rows, edits, bsets = [], {}, {}
for h in HG002:                                      # reuse run 2's HG002 SNV / indel lists unchanged
    for k in ("snv", "indel"):
        edits[f"{h}:{k}"] = edits2[f"{h}:{k}"]


def add(v, exp, family, condition, shift=0, strand="+", context="grch38", edit_key="", hap_pos0=-1, benign_key="", Lw=L, var_type=None):
    rows.append(dict(var_idx=int(v.var_idx), clinvar_id=int(v.clinvar_id), chrom="chr17", pos=int(v.pos), ref=v.ref, alt=v.alt,
                     var_type=var_type or v.var_type, family=family, condition=condition, seq_len=Lw, shift=shift,
                     win_start=window(v, shift, Lw), context=context, benign_key=benign_key, hap_scaffold_pos0=hap_pos0,
                     strand=strand, edit_key=edit_key, part="T1", exp=exp))


skips = {}
def skip(why): skips[why] = skips.get(why, 0) + 1


def add_hprc(v, exp, haps):
    for h in haps:
        st, p0 = PROJ[h](v.pos, v.ref)
        if st == "ok": add(v, exp, "hprc", h, context=f"hprc:{h}", hap_pos0=p0)
        else: skip(f"{exp} hprc {st}")


def add_edit(v, exp, cond, key, e):
    try:
        ec = EditedContext(REF, CTX_START, e); st = ec.served_start(v.pos - 1, v.pos - 1 + len(v.ref))
    except AssertionError:
        skip(f"{exp} {cond} overlaps focal"); return
    edits[key] = e; add(v, exp, "edit1", cond, context="edit", edit_key=key)


rng = np.random.default_rng(SEED)
# T1 repeat
P600 = P[P.var_idx.isin(panels.var_idx[panels.panel == "P600"])]
PNT = P[P.var_idx.isin(panels.var_idx[panels.panel == "PNT_SNV"])]
rep = pd.concat([B150.sample(50, random_state=SEED), PNT.sample(50, random_state=SEED), P600[P600.var_type != "SNV"].sample(50, random_state=SEED)])
for v in rep.itertuples():
    for c in ("rep_a", "rep_b"):
        add(v, "T1", "repeat", c)

# T2 Benign SNVs in every family
bpos = B.pos.to_numpy()
for v in B150.itertuples():
    for Lw in FLANKS:
        add(v, "T2", "flank", f"L{Lw}", Lw=Lw)
    for t in (128, 129, 100_000):
        add(v, "T2", "shift", f"tau{t}", shift=t)
    ws = window(v); fs_, fe_ = v.pos - 1, v.pos
    in_win = (bpos - 1 >= ws) & (bpos - 1 < ws + L)
    dd = np.maximum(0, np.maximum(fs_ - (bpos - 1), (bpos - 1) - (fe_ - 1)))
    elig = np.where(in_win & (dd > EXCLUDE_BP))[0]
    r_ = np.random.default_rng(int(hashlib.md5(str(v.clinvar_id).encode()).hexdigest()[:8], 16))
    for name, idx in {"near1": elig[np.argsort(dd[elig], kind="stable")[:1]], "rand10": np.sort(r_.choice(elig, 10, replace=False)),
                      "far100k_all": elig[dd[elig] > FAR_BP], "all": elig}.items():
        key = f"{v.var_idx}:{name}"; bsets[key] = [int(i) for i in idx]
        add(v, "T2", "benign", name, context="benign", benign_key=key)
    for band in "ABCD":
        b = nearest(v, B, band)
        if band != "D":
            add_edit(v, "T2", f"benign_{band}", f"{v.var_idx}:benign{band}", [[int(b.pos) - 1, int(b.pos), b.alt, b.ref]])
            p = nearest(v, PSNV, band)
        else:
            p = nearest(v, OTH, band)
        if p is not None:
            add_edit(v, "T2", f"path_{band}", f"{v.var_idx}:path{band}", [[int(p.pos) - 1, int(p.pos), p.alt, p.ref]])
        add_edit(v, "T2", f"del1_{band}", f"{v.var_idx}:del1{band}", [[int(b.pos) - 1, int(b.pos), "", ref_at(int(b.pos) - 1)]])
    add_hprc(v, "T2", HAPS)
    for h in HG002:
        for k in ("snv", "indel"):
            try:
                EditedContext(REF, CTX_START, edits[f"{h}:{k}"]).served_start(v.pos - 1, v.pos)
            except AssertionError:
                skip(f"T2 hap_decomp {h}.{k} overlaps focal (HG002 carries a variant at the focal site)"); continue
            add(v, "T2", "hap_decomp", f"{h}.{k}only", context="edit", edit_key=f"{h}:{k}")

# T3 Benign indel focal set
for v in BI.itertuples():
    add(v, "T3", "baseline", "L1048576")
    for t in (1, 4, 16, 37, 64, 128, 129):
        add(v, "T3", "shift", f"tau{t}", shift=t)
    add(v, "T3", "rc", "rc", strand="-")
    add_hprc(v, "T3", HG002)
    b = nearest(v, B, "B")
    add_edit(v, "T3", "del1_B", f"{v.var_idx}:del1B", [[int(b.pos) - 1, int(b.pos), "", ref_at(int(b.pos) - 1)]])

# T4 representation: right-aligned form, + and - strand (all Pathogenic indels in the 1,589 + all Benign indels)
n_ra = {"Pathogenic": [0, 0], "Benign": [0, 0]}
for lab, df in [("Pathogenic", CV[CV.var_type != "SNV"]), ("Benign", BI)]:
    for v in df.itertuples():
        n_ra[lab][1] += 1
        ra = right_align(v.pos, v.ref, v.alt)
        if ra is None: continue
        check_equiv(v.pos, v.ref, v.alt, *ra)
        n_ra[lab][0] += 1
        w = v._replace(pos=ra[0], ref=ra[1], alt=ra[2])
        add(w, "T4", "repr", "right_plus")
        add(w, "T4", "repr", "right_rc", strand="-")
print("indels whose right-aligned form differs (n, of):", n_ra)

M = pd.DataFrame(rows)
M.insert(0, "call_id", 200000 + np.arange(len(M)))

# F1 fp32 (separate manifest, separate output, AG_COMPUTE_DTYPE=float32)
f1 = []
fsel = pd.concat([B150.sample(30, random_state=SEED + 1), PNT.sample(30, random_state=SEED + 1), P600[P600.var_type != "SNV"].sample(30, random_state=SEED + 1)])
rows = []
for v in fsel.itertuples():
    add(v, "F1", "baseline", "L1048576")
    add(v, "F1", "shift", "tau1", shift=1)
    add(v, "F1", "shift", "tau128", shift=128)
F = pd.DataFrame(rows); F["part"] = "F1"
F.insert(0, "call_id", 300000 + np.arange(len(F)))

# ---------------- checks: every call's focal REF must be present in its context, exactly as run_alphagenome asserts
scaf = {h: read_fasta(f"{D}/hprc/{h}.scaffold.fa") for h in HAPS}
ctx = {k: EditedContext(REF, CTX_START, e) for k, e in edits.items()}
for r in pd.concat([M, F]).itertuples():
    if r.context == "grch38" or r.context == "benign":
        assert ref_at(r.pos - 1, len(r.ref)) == r.ref, r.call_id
        if r.context == "benign":
            for i in bsets[r.benign_key]:
                assert abs(int(B.pos.iat[i]) - r.pos) > EXCLUDE_BP
    elif r.context == "edit":
        ec = ctx[r.edit_key]; st = ec.served_start(r.pos - 1, r.pos - 1 + len(r.ref))
        assert ec.seq[r.pos - 1 - st:r.pos - 1 - st + len(r.ref)] == r.ref, r.call_id
    else:
        h = r.context.split(":", 1)[1]; assert scaf[h][r.hap_scaffold_pos0:r.hap_scaffold_pos0 + len(r.ref)] == r.ref, r.call_id
    assert r.win_start >= CTX_START and r.win_start + r.seq_len <= CTX_END, r.call_id
assert M.call_id.is_unique and not M.duplicated(["var_idx", "family", "condition"]).any()

os.makedirs(OUT, exist_ok=True)
M.to_csv(f"{OUT}/calls.tsv", sep="\t", index=False)
F.to_csv(f"{OUT}/calls_fp32.tsv", sep="\t", index=False)
json.dump(edits, open(f"{OUT}/edits.json", "w")); json.dump(bsets, open(f"{OUT}/benign_sets.json", "w"))
pd.concat([rep.assign(panel="T1_rep")[["var_idx", "panel"]], fsel.assign(panel="F1_fp32")[["var_idx", "panel"]],
           BI.assign(panel="BINDEL")[["var_idx", "panel"]]]).to_csv(f"{OUT}/panels.tsv", sep="\t", index=False)
print(BI.groupby(["clnsig", "var_type"]).size().to_string())
print("Benign indel |length change|:", (BI.ref.str.len() - BI.alt.str.len()).abs().value_counts().sort_index().head(10).to_dict())
print("skipped:", json.dumps(skips, indent=1))
print(M.groupby(["exp", "family"]).size().to_string())
n_snv = (M.var_type == "SNV").sum(); gh = (n_snv * 4.18 + (len(M) - n_snv) * 4.78) / 3600
print(f"main: {len(M)} calls, {gh:.1f} GPU-h of calls;  fp32: {len(F)} calls (~{len(F) * 4.5 * 3 / 3600:.1f} GPU-h if 3x slower)")
