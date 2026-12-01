#!/usr/bin/env python3
"""Q1: can ClinVar supply ground truth for background (in-cis) context shifts in BRCA1?

Reads the pinned ClinVar GRCh38 release (VCF clinvar_20261004, same file as benchmark 01; md5 c665dba2...)
plus variant_summary_2026-10 (HGVS names) and variation_allele (multi-allele record types).
Writes data/processed/clinvar_brca1.tsv (one row per BRCA1 simple variant, parsed) and
results/clinvar_survey.json (the counts quoted in README Q1).
"""
import gzip, json, os, re, sys
from collections import Counter
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = f"{ROOT}/data/raw/clinvar"
BRCA1 = (43_044_295, 43_125_483)            # GRCh38 gene span, 1-based (same as benchmark 01)
PATH = {"Pathogenic", "Likely_pathogenic", "Pathogenic/Likely_pathogenic"}
BEN = {"Benign", "Likely_benign", "Benign/Likely_benign"}
STARS = {"practice_guideline": 4, "reviewed_by_expert_panel": 3,
         "criteria_provided,_multiple_submitters,_no_conflicts": 2,
         "criteria_provided,_single_submitter": 1, "criteria_provided,_conflicting_classifications": 1}

# ---- VCF: every record whose GENEINFO lists BRCA1
rows = []
with gzip.open(f"{RAW}/clinvar_20261004.vcf.gz", "rt") as fh:
    for line in fh:
        if line[0] == "#" or not line.startswith("17\t"): continue
        c = line.rstrip("\n").split("\t")
        info = dict(kv.split("=", 1) if "=" in kv else (kv, "") for kv in c[7].split(";"))
        if "BRCA1:672" not in info.get("GENEINFO", ""): continue
        rows.append(dict(variation_id=int(c[2]), pos=int(c[1]), ref=c[3], alt=c[4],
                         clnsig=info.get("CLNSIG", ""), revstat=info.get("CLNREVSTAT", ""),
                         clnvc=info.get("CLNVC", ""), mc=info.get("MC", ""),
                         af_tgp=float(info.get("AF_TGP", "nan")), af_exac=float(info.get("AF_EXAC", "nan")),
                         af_esp=float(info.get("AF_ESP", "nan")), rs=info.get("RS", "")))
V = pd.DataFrame(rows)
V["stars"] = V.revstat.map(STARS).fillna(0).astype(int)
V["cls"] = V.clnsig.map(lambda s: "P/LP" if s in PATH else ("B/LB" if s in BEN else "other"))
V["is_snv"] = (V.ref.str.len() == 1) & (V.alt.str.len() == 1) & V.alt.str.fullmatch("[ACGT]")
V["is_mnv"] = (V.ref.str.len() == V.alt.str.len()) & (V.ref.str.len() > 1)
V["len_change"] = V.alt.str.len() - V.ref.str.len()
V["af_max"] = V[["af_tgp", "af_exac", "af_esp"]].max(axis=1)

# ---- HGVS from variant_summary (GRCh38 rows, BRCA1), joined on VariationID
vs = pd.read_csv(f"{RAW}/variant_summary_2026-10.txt.gz", sep="\t", low_memory=False,
                 usecols=["#AlleleID", "Type", "Name", "GeneSymbol", "Assembly", "VariationID"])
vs = vs[(vs.Assembly == "GRCh38") & (vs.GeneSymbol == "BRCA1")].rename(columns={"#AlleleID": "allele_id"})
V = V.merge(vs[["VariationID", "allele_id", "Name"]].rename(columns={"VariationID": "variation_id"}),
            on="variation_id", how="left")
m = V.Name.str.extract(r"(NM_\d+\.\d+)\(BRCA1\):c\.([^ ]+)(?: \(p\.([^)]+)\))?")
V["tx"], V["hgvs_c"], V["hgvs_p"] = m[0], m[1], m[2]
cm = V.hgvs_c.str.extract(r"^(\d+)([ACGT])>([ACGT])$")          # exonic coding SNV only (no intronic offset)
V["cds_pos"] = pd.to_numeric(cm[0], errors="coerce")
V["codon"] = ((V.cds_pos - 1) // 3 + 1)
V["codon_pos"] = ((V.cds_pos - 1) % 3 + 1)
V["truncating"] = V.mc.str.contains("nonsense|frameshift", regex=True)
V["nonsense"] = V.mc.str.contains("nonsense")
V["synonymous"] = V.mc.str.contains("synonymous")
V["missense"] = V.mc.str.contains("missense")
os.makedirs(f"{ROOT}/data/processed", exist_ok=True)
V.to_csv(f"{ROOT}/data/processed/clinvar_brca1.tsv", sep="\t", index=False)

# ---- multi-allele records (haplotypes etc.) that contain a BRCA1 allele
va = pd.read_csv(f"{RAW}/variation_allele.txt.gz", sep="\t", comment="#", header=None,
                 names=["variation_id", "type", "allele_id", "interpreted"])
b_alleles = set(vs.allele_id)
multi = va[(va.type != "Variant") & va.allele_id.isin(b_alleles)]
multi_ids = multi.groupby(["variation_id", "type"]).size().reset_index(name="n_brca1_alleles")

S = {}
S["n_brca1_records"] = len(V)
S["by_class"] = V.cls.value_counts().to_dict()
S["snv_by_class"] = V[V.is_snv].cls.value_counts().to_dict()
S["expert_panel_3star"] = {k: int(v) for k, v in V[V.stars >= 3].cls.value_counts().items()}
S["multi_allele_records_with_brca1"] = {t: int(n) for t, n in multi_ids.type.value_counts().items()}
S["multi_allele_records_interpreted"] = int(va[va.variation_id.isin(multi_ids.variation_id) &
                                               (va.interpreted == "yes")].variation_id.nunique())
mnv = V[V.is_mnv]
snv_key = V[V.is_snv].set_index(["pos", "ref", "alt"]).cls.to_dict()
def parts_classified(r):  # every constituent single-base change of the MNV has its own SNV record?
    out = []
    for i, (a, b) in enumerate(zip(r.ref, r.alt)):
        if a != b: out.append(snv_key.get((r.pos + i, a, b), "absent"))
    return out
mnv = mnv.assign(parts=mnv.apply(parts_classified, axis=1))
S["mnv_records"] = len(mnv)
S["mnv_records_all_parts_classified"] = int(mnv.parts.map(lambda p: len(p) > 1 and "absent" not in p).sum())
S["mnv_examples"] = mnv[mnv.parts.map(lambda p: len(p) > 1 and "absent" not in p)][
    ["pos", "ref", "alt", "cls", "hgvs_c", "hgvs_p", "parts"]].head(20).astype(str).to_dict("records")

ben_snv = V[V.is_snv & (V.cls == "B/LB")]
S["benign_snv"] = len(ben_snv)
S["benign_snv_common_af>=0.01"] = int((ben_snv.af_max >= 0.01).sum())
S["benign_snv_with_any_af"] = int(ben_snv.af_max.notna().sum())
S["benign_snv_by_consequence"] = Counter(m.split("|")[1] if "|" in m else "none"
                                         for m in ben_snv.mc.str.split(",").str[0].fillna("")).most_common(8)

# same-codon pairs: P/LP coding SNV + B/LB coding SNV in the same codon
cod = V[V.is_snv & V.codon.notna()]
pc = cod[cod.cls == "P/LP"][["variation_id", "codon", "codon_pos", "hgvs_c", "hgvs_p", "nonsense", "missense"]]
bc = cod[cod.cls == "B/LB"][["variation_id", "codon", "codon_pos", "hgvs_c", "hgvs_p", "synonymous"]]
sc = pc.merge(bc, on="codon", suffixes=("_p", "_b"))
sc = sc[sc.codon_pos_p != sc.codon_pos_b]
S["same_codon_pairs_PLP_x_BLB"] = len(sc)
S["same_codon_pairs_nonsense_focal"] = int(sc.nonsense.sum())
S["same_codon_pairs_focal_codons"] = int(sc.codon.nunique())

# truncating pairs in cis (masking): P/LP truncating focal + P/LP truncating upstream within 1 kb (genomic)
tr = V[(V.cls == "P/LP") & V.truncating & (V.ref.str.len() <= 50) & (V.alt.str.len() <= 50)]
S["PLP_truncating"] = len(tr)
# frame-restoring pairs: two P/LP frameshifts whose length changes sum to 0 mod 3, within 30 bp
fs = V[(V.cls == "P/LP") & V.mc.str.contains("frameshift") & (V.len_change % 3 != 0)].sort_values("pos")
pos, lc = fs.pos.to_numpy(), fs.len_change.to_numpy()
n_fr = sum(1 for i in range(len(fs)) for j in range(i + 1, len(fs))
           if 0 < pos[j] - pos[i] <= 30 and (lc[i] + lc[j]) % 3 == 0 and pos[j] - pos[i] > len(fs.ref.iloc[i]))
S["frame_restoring_PLP_pairs_within_30bp"] = n_fr
os.makedirs(f"{ROOT}/results", exist_ok=True)
json.dump(S, open(f"{ROOT}/results/clinvar_survey.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in S.items() if k != "mnv_examples"}, indent=1, default=str))
print("MNV examples with every part classified:")
for e in S["mnv_examples"]: print("  ", e)
