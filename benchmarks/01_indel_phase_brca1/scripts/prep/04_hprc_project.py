"""Build GRCh38-oriented haplotype contexts from HPRC assemblies and project the
focal ClinVar variants onto them.

Input : PAF (minimap2 -cx asm5 --cs) of the GRCh38 context region (query) vs each
        haplotype assembly (target), from 03_hprc_align.sh.
Output: data/processed/hprc/<hap>.scaffold.fa   haplotype sequence in GRCh38 orientation
        data/processed/hprc/<hap>.chains.tsv    which contig pieces make the scaffold
        data/processed/hprc/projection_all.tsv  per (variant, hap) scaffold position + QC

Scaffold = ordered "chains" of large (>=MIN_BLOCK bp, mapq>=MIN_MAPQ) alignment
blocks on the same contig+strand. Inside a chain the sequence is the contig's own
sequence (so it carries all SNVs, indels and SVs of that haplotype). Between
chains on different contigs (an assembly break, here always the ~85 kb
segmental duplication at GRCh38 chr17:43.24-43.32 Mb) the gap is filled with the
GRCh38 sequence of the unaligned interval ("reference patch"; flagged per window
as n_patched_in_1Mb) so the model never sees a long N block.
"""
import os, re, sys, glob
import numpy as np, pandas as pd, pysam

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAF_DIR = f"{ROOT}/data/processed/hprc_paf"
ASM = os.environ["HPRC_ASM_DIR"] + "/{hap}.f1_assembly_v2_genbank.fa"   # HPRC Year-1 assemblies (see prep/03)
OUT = f"{ROOT}/data/processed/hprc"
CTX_START = 41_500_000
WIN = 1 << 20
MIN_BLOCK, MIN_MAPQ = 100_000, 30
os.makedirs(OUT, exist_ok=True)
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
rc = lambda s: s.translate(COMP)[::-1]

P = pd.read_csv(f"{ROOT}/data/processed/variants/brca1_pathogenic.tsv", sep="\t")
ref_fa = pysam.FastaFile(f"{ROOT}/data/processed/ref/grch38_chr17_41.5-44.7M.fa")
REF = ref_fa.fetch(ref_fa.references[0]).upper()

def read_paf(path):
    recs = []
    for line in open(path):
        c = line.rstrip("\n").split("\t")
        tags = dict(t.split(":", 2)[0::2] for t in c[12:])
        recs.append(dict(qs=int(c[2]), qe=int(c[3]), strand=c[4], tname=c[5], tlen=int(c[6]),
                         ts=int(c[7]), te=int(c[8]), mapq=int(c[11]), cs=tags.get("cs", ""),
                         tp=tags.get("tp", "P")))
    return recs

CS_RE = re.compile(r"(:\d+|\*[a-z][a-z]|\+[a-z]+|-[a-z]+)")
def cs_segments(r):
    """Aligned (query-orientation) segments: arrays (qq0, t0, length) plus diff events (query fwd pos)."""
    segs, events = [], []
    t, qq = r["ts"], 0
    qpos = (lambda k: r["qs"] + k) if r["strand"] == "+" else (lambda k: r["qe"] - 1 - k)
    for op in CS_RE.findall(r["cs"]):
        if op[0] == ":":
            n = int(op[1:]); segs.append((qq, t, n)); t += n; qq += n
        elif op[0] == "*":
            segs.append((qq, t, 1)); events.append(qpos(qq)); t += 1; qq += 1
        elif op[0] == "+":   # bases in query (GRCh38) absent from target (hap)
            n = len(op) - 1; events.append(qpos(qq)); qq += n
        else:                # bases in hap absent from GRCh38
            n = len(op) - 1; events.append(qpos(qq)); t += n
    a = np.array(segs, dtype=np.int64)
    return a, np.array(sorted(events), dtype=np.int64)

def project(blk, segs, Q):
    """GRCh38-context position Q (0-based) -> contig coordinate, or None."""
    if not (blk["qs"] <= Q < blk["qe"]): return None
    qq = Q - blk["qs"] if blk["strand"] == "+" else blk["qe"] - 1 - Q
    i = np.searchsorted(segs[:, 0], qq, side="right") - 1
    if i < 0: return None
    q0, t0, n = segs[i]
    return int(t0 + qq - q0) if qq < q0 + n else None

rows, summary = [], []
for paf in sorted(glob.glob(f"{PAF_DIR}/*.paf")):
    hap = os.path.basename(paf)[:-4]
    recs = [r for r in read_paf(paf) if r["tp"] == "P"]
    big = sorted([r for r in recs if r["qe"] - r["qs"] >= MIN_BLOCK and r["mapq"] >= MIN_MAPQ], key=lambda r: r["qs"])
    # chains: consecutive big blocks on same contig+strand
    chains = []
    for r in big:
        if chains and chains[-1]["tname"] == r["tname"] and chains[-1]["strand"] == r["strand"]:
            chains[-1]["blocks"].append(r)
        else:
            chains.append(dict(tname=r["tname"], strand=r["strand"], blocks=[r]))
    asm = pysam.FastaFile(ASM.format(hap=hap))
    pieces, off, prev_qe, patched = [], 0, None, []
    for ch in chains:
        b = ch["blocks"]
        ch["qs"], ch["qe"] = min(x["qs"] for x in b), max(x["qe"] for x in b)
        ch["cmin"], ch["cmax"] = min(x["ts"] for x in b), max(x["te"] for x in b)
        if prev_qe is not None:
            fill = REF[prev_qe:ch["qs"]] if ch["qs"] > prev_qe else ""
            pieces.append(fill); patched.append((off, off + len(fill))); off += len(fill)
        s = asm.fetch(ch["tname"], ch["cmin"], ch["cmax"]).upper()
        if ch["strand"] == "-": s = rc(s)
        ch["off"] = off; pieces.append(s); off += len(s); prev_qe = ch["qe"]
    scaffold = "".join(pieces)
    with open(f"{OUT}/{hap}.scaffold.fa", "w") as fh:
        fh.write(f">{hap}\n")
        for i in range(0, len(scaffold), 80): fh.write(scaffold[i:i+80] + "\n")
    pd.DataFrame([dict(hap=hap, contig=c["tname"], strand=c["strand"], grch38_ctx_start=c["qs"], grch38_ctx_end=c["qe"],
                       contig_start=c["cmin"], contig_end=c["cmax"], scaffold_offset=c["off"], n_blocks=len(c["blocks"]))
                  for c in chains]).to_csv(f"{OUT}/{hap}.chains.tsv", sep="\t", index=False)
    # diff events of all big blocks (GRCh38 context coords), for background-divergence QC
    blk_segs = []
    all_ev = []
    for ch in chains:
        for blk in ch["blocks"]:
            segs, ev = cs_segments(blk); blk_segs.append((ch, blk, segs)); all_ev.append(ev)
    all_ev = np.sort(np.concatenate(all_ev)) if all_ev else np.zeros(0, np.int64)
    Nmask = np.zeros(len(scaffold), bool)
    for a, b in patched: Nmask[a:b] = True
    Ncum = np.concatenate([[0], np.cumsum(Nmask)])
    for v in P.itertuples():
        Q = v.pos - 1 - CTX_START; r = len(v.ref)
        st, hpos = "unmapped", -1
        for ch, blk, segs in blk_segs:
            t1, t2 = project(blk, segs, Q), project(blk, segs, Q + r - 1)
            if t1 is None or t2 is None: continue
            if ch["strand"] == "+": s1, s2 = ch["off"] + t1 - ch["cmin"], ch["off"] + t2 - ch["cmin"]
            else:                   s1, s2 = ch["off"] + ch["cmax"] - 1 - t1, ch["off"] + ch["cmax"] - 1 - t2
            if s2 - s1 != r - 1: st = "indel_in_ref_span"; break
            hpos = s1
            st = "ok" if scaffold[s1:s1 + r] == v.ref else "ref_mismatch"
            break
        lo, hi = (hpos - WIN // 2, hpos + WIN // 2) if hpos >= 0 else (0, 0)
        n_N = int(Ncum[min(max(hi, 0), len(scaffold))] - Ncum[min(max(lo, 0), len(scaffold))]) + max(0, -lo) + max(0, hi - len(scaffold)) if hpos >= 0 else -1
        g_lo, g_hi = Q - WIN // 2, Q + WIN // 2
        n_ev = int(np.searchsorted(all_ev, g_hi) - np.searchsorted(all_ev, g_lo))
        rows.append(dict(var_idx=v.var_idx, hap=hap, status=st, scaffold_pos0=hpos, n_patched_in_1Mb=n_N, n_diff_events_in_1Mb=n_ev))
    d = pd.DataFrame([x for x in rows if x["hap"] == hap])
    summary.append(dict(hap=hap, scaffold_len=len(scaffold), n_chains=len(chains),
                        contigs=",".join(dict.fromkeys(c["tname"] for c in chains)),
                        ok=(d.status == "ok").sum(), ref_mismatch=(d.status == "ref_mismatch").sum(),
                        unmapped=(d.status == "unmapped").sum(), indel_in_span=(d.status == "indel_in_ref_span").sum(),
                        median_patched_in_1Mb=int(d.loc[d.status == "ok", "n_patched_in_1Mb"].median()),
                        max_patched_in_1Mb=int(d.loc[d.status == "ok", "n_patched_in_1Mb"].max()),
                        median_diff_events=int(d.n_diff_events_in_1Mb.median())))
    print(summary[-1], flush=True)
pd.DataFrame(rows).to_csv(f"{OUT}/projection_all.tsv", sep="\t", index=False)
pd.DataFrame(summary).to_csv(f"{OUT}/hap_summary.tsv", sep="\t", index=False)
