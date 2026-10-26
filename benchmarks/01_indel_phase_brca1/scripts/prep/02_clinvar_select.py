"""Select focal BRCA1 Pathogenic variants and the Benign SNV injection pool from ClinVar.

Focal set : GENEINFO contains BRCA1:672, CLNSIG == "Pathogenic" exactly (no
            Likely_pathogenic, no Pathogenic/Likely_pathogenic), non-symbolic ALT,
            max(len REF, len ALT) <= MAX_LEN.
Benign pool: CLNSIG == "Benign" exactly, SNVs only, inside the GRCh38 context
            region (any gene), so that injecting them never shifts coordinates;
            one ALT per position at multi-allelic sites.
REF alleles are checked against the GRCh38 context FASTA.
"""
import gzip, sys, os
import pandas as pd
import pysam

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VCF = f"{ROOT}/data/raw/clinvar/clinvar.vcf.gz"
CTX_FA = f"{ROOT}/data/processed/ref/grch38_chr17_41.5-44.7M.fa"
CTX_NAME, CTX_START, CTX_END = "chr17_41500000_44700000", 41_500_000, 44_700_000  # 0-based half-open
MAX_LEN = 50
OUT = f"{ROOT}/data/processed/variants"
os.makedirs(OUT, exist_ok=True)

fa = pysam.FastaFile(CTX_FA)
def ref_at(pos1, n):  # 1-based genomic pos
    s = pos1 - 1 - CTX_START
    return fa.fetch(CTX_NAME, s, s + n).upper()

def info_dict(s):
    d = {}
    for kv in s.split(";"):
        k, _, v = kv.partition("=")
        d[k] = v
    return d

path, benign, stats = [], [], {"pathogenic_brca1_all": 0, "drop_symbolic": 0, "drop_len": 0}
with gzip.open(VCF, "rt") as fh:
    for line in fh:
        if line[0] == "#":
            continue
        c = line.rstrip("\n").split("\t")
        if c[0] != "17":
            continue
        pos = int(c[1])
        if not (CTX_START < pos <= CTX_END):
            continue
        info = info_dict(c[7])
        sig = info.get("CLNSIG", "")
        ref, alt = c[3], c[4]
        rec = dict(clinvar_id=c[2], chrom="chr17", pos=pos, ref=ref, alt=alt, clnsig=sig,
                   clnvc=info.get("CLNVC", ""), revstat=info.get("CLNREVSTAT", ""),
                   mc=info.get("MC", ""), geneinfo=info.get("GENEINFO", ""),
                   hgvs=info.get("CLNHGVS", ""), rs=info.get("RS", ""))
        if sig == "Pathogenic" and "BRCA1:672" in rec["geneinfo"]:
            stats["pathogenic_brca1_all"] += 1
            if alt in (".", "") or "<" in alt or not set(ref + alt) <= set("ACGT"):
                stats["drop_symbolic"] += 1; continue
            if max(len(ref), len(alt)) > MAX_LEN:
                stats["drop_len"] += 1; continue
            path.append(rec)
        elif sig == "Benign" and len(ref) == 1 and len(alt) == 1 and set(ref + alt) <= set("ACGT"):
            benign.append(rec)

P = pd.DataFrame(path); B = pd.DataFrame(benign)
for df, name in ((P, "pathogenic"), (B, "benign")):
    ok = [ref_at(p, len(r)) == r for p, r in zip(df.pos, df.ref)]
    bad = (~pd.Series(ok)).sum()
    print(f"{name}: {len(df)} records, REF mismatches vs GRCh38 = {bad}")
    assert bad == 0
P["var_type"] = ["SNV" if len(r) == len(a) == 1 else ("DEL" if len(r) > len(a) else ("INS" if len(r) < len(a) else "MNV/INDEL"))
                 for r, a in zip(P.ref, P.alt)]
P["consequence"] = P.mc.str.split(",").str[0].str.split("|").str[-1]
P = P.sort_values("pos").reset_index(drop=True)
P.insert(0, "var_idx", range(len(P)))
# multi-allelic Benign sites (10 positions) -> keep one ALT per position (lowest ClinVar ID)
n0 = len(B)
B = B.assign(_id=B.clinvar_id.astype(int)).sort_values(["pos", "_id"]).drop_duplicates("pos").drop(columns="_id").reset_index(drop=True)
print(f"benign: dropped {n0 - len(B)} extra alleles at multi-allelic positions -> {len(B)} SNVs")
B.insert(0, "benign_idx", range(len(B)))
P.to_csv(f"{OUT}/brca1_pathogenic.tsv", sep="\t", index=False)
B.to_csv(f"{OUT}/benign_snv_pool.tsv", sep="\t", index=False)
print(stats)
print(P.var_type.value_counts().to_string()); print(P.consequence.value_counts().to_string())
print("benign pool by gene (top):"); print(B.geneinfo.str.split(":").str[0].value_counts().head(8).to_string())
