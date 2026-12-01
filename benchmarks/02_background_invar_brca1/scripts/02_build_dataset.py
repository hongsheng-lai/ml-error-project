#!/usr/bin/env python3
"""Build benchmark 02 (background invariance vs epistasis, BRCA1): focal panel, background variants,
pairs with pre-registered expectations, and the model-agnostic call list.

A call scores ONE focal SNV F in a context where a background set B (SNVs only) is written into GRCh38.
The movement  eps(F|B) = s(F|B) - s(F|0)  is exactly the pairwise epistasis term
[f(B+F) - f(B)] - [f(F) - f(0)], so "background invariance" means eps = 0.

Backgrounds are SNVs only, so no call changes sequence length and benchmark 01's 128-bp grid-phase
artefact (an indel shifts everything downstream) cannot enter any comparison.

Inputs : data/raw/clinvar/clinvar_20261004.vcf.gz (same release as benchmark 01)
         data/processed/clinvar_brca1.tsv (from 01_survey_clinvar.py: HGVS, codon, class, AF)
         data/raw/1kgp/brca1_1kgp_phased.vcf.gz (1kGP high-coverage phased panel, BRCA1 region)
         data/inputs/focal_panel_bench01.tsv (the 906 focal SNVs of benchmark 01, copied; see SOURCES.txt)
         ../01_indel_phase_brca1/data/reference/grch38_chr17_41.5-44.7M.fa.gz
Outputs: data/focal.tsv, data/backgrounds.tsv, data/pairs.tsv, data/calls.tsv, results/dataset_summary.json
"""
import gzip, json, os
from collections import Counter
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B01 = f"{os.path.dirname(ROOT)}/01_indel_phase_brca1"
CTX_START, CTX_END = 41_500_000, 44_700_000          # 0-based start of the context FASTA (as benchmark 01)
SEED = 20261105
GPN_HALF = 255                                         # 512-bp window: |offset| <= 255 is visible on both sides
BANDS = [("b1", 2, 16), ("b2", 16, 64), ("b3", 64, 255), ("b4", 255, 1_000),
         ("b5", 1_000, 10_000), ("b6", 10_000, 100_000), ("b7", 100_000, 500_000)]   # (lo, hi] in bp
DOSES = [1, 3, 10]
HAP_MIN_AF, N_HAPS, HAP_MIN_SITES = 0.05, 3, 10   # 3 most frequent exact haplotypes with >=10 benign ALT sites
SPLICE_GUARD = 20                                      # null backgrounds stay >20 bp from a splice-class focal
CODON = {a + b + c: aa for (a, b, c), aa in zip(
    [(x, y, z) for x in "TCAG" for y in "TCAG" for z in "TCAG"],
    "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}
AA3 = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H",
       "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W",
       "Tyr": "Y", "Val": "V", "Ter": "*"}
COMP = str.maketrans("ACGT", "TGCA")

REF = "".join(l.strip() for l in gzip.open(f"{B01}/data/reference/grch38_chr17_41.5-44.7M.fa.gz", "rt")
              if not l.startswith(">")).upper()
ref_at = lambda pos1: REF[pos1 - 1 - CTX_START]
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------- ClinVar SNVs in the whole context region
STARS = {"practice_guideline": 4, "reviewed_by_expert_panel": 3,
         "criteria_provided,_multiple_submitters,_no_conflicts": 2,
         "criteria_provided,_single_submitter": 1, "criteria_provided,_conflicting_classifications": 1}
PATH = {"Pathogenic", "Likely_pathogenic", "Pathogenic/Likely_pathogenic"}
BEN = {"Benign", "Likely_benign", "Benign/Likely_benign"}
rows = []
with gzip.open(f"{ROOT}/data/raw/clinvar/clinvar_20261004.vcf.gz", "rt") as fh:
    for line in fh:
        if not line.startswith("17\t"): continue
        c = line.split("\t", 8)
        p = int(c[1])
        if p <= CTX_START or p > CTX_END or len(c[3]) != 1 or len(c[4]) != 1 or c[4] not in "ACGT": continue
        info = dict(kv.split("=", 1) if "=" in kv else (kv, "") for kv in c[7].split(";"))
        sig = info.get("CLNSIG", "")
        rows.append(dict(variation_id=int(c[2]), pos=p, ref=c[3], alt=c[4], clnsig=sig,
                         cls="P/LP" if sig in PATH else ("B/LB" if sig in BEN else "other"),
                         stars=STARS.get(info.get("CLNREVSTAT", ""), 0), mc=info.get("MC", ""),
                         gene=info.get("GENEINFO", "").split(":")[0]))
CV = pd.DataFrame(rows)
assert (CV.ref == CV.pos.map(ref_at)).all(), "ClinVar REF disagrees with the context FASTA"
BR = pd.read_csv(f"{ROOT}/data/processed/clinvar_brca1.tsv", sep="\t")
BR = BR[BR.is_snv]
CV = CV.merge(BR[["variation_id", "hgvs_c", "hgvs_p", "codon", "codon_pos"]], on="variation_id", how="left")

# benign pool for null tiers: B/LB, >= 1 star, not itself a canonical splice-site variant
POOL = CV[(CV.cls == "B/LB") & (CV.stars >= 1) & ~CV.mc.str.contains("splice_acceptor|splice_donor")]
POOL = POOL.drop_duplicates("pos").sort_values("pos").reset_index(drop=True)

# ---------------------------------------------------------------- focal panel (benchmark 01's 906 SNVs)
P01 = pd.read_csv(f"{ROOT}/data/inputs/focal_panel_bench01.tsv", sep="\t")
F = P01[["var_idx", "pos", "ref", "alt", "clinvar_id", "label", "category", "set"]].copy()
F["focal_id"] = "F" + F.var_idx.astype(str)
F = F.merge(CV[["variation_id", "codon", "codon_pos", "hgvs_c", "hgvs_p", "mc"]].rename(
    columns={"variation_id": "clinvar_id"}), on="clinvar_id", how="left")
F["source"] = "bench01_panel"

def null_ok(f, b_pos):
    """Background positions that cannot plausibly interact with focal f (pre-registered rule)."""
    b_pos = np.asarray(b_pos)
    ok = np.abs(b_pos - f.pos) > 2
    if pd.notna(f.codon):                        # never the same codon (BRCA1 is on the minus strand)
        g_codon = {f.pos - (k - int(f.codon_pos)) for k in (1, 2, 3)}
        ok &= ~np.isin(b_pos, list(g_codon))
    if f.category == "Splice SNV":
        ok &= np.abs(b_pos - f.pos) > SPLICE_GUARD
    return ok

BG, PAIRS = {}, []
def bg_id(pos, ref, alt, source, extra=None):
    k = f"{pos}:{ref}>{alt}"
    if k not in BG:
        assert ref_at(pos) == ref, k
        BG[k] = dict(bg_key=k, pos=pos, ref=ref, alt=alt, source=source, **(extra or {}))
    return k

def add_pair(f, tier, sub, keys, band="", expect_protein="null", expect_rna="null", note=""):
    d = [abs(BG[k]["pos"] - f.pos) for k in keys]
    PAIRS.append(dict(tier=tier, subtier=sub, focal_id=f.focal_id, bg_keys=";".join(keys), n_bg=len(keys),
                      band=band, min_dist=min(d), max_dist=max(d), n_in_gpn_window=sum(x <= GPN_HALF for x in d),
                      expect_protein=expect_protein, expect_rna=expect_rna, note=note))

def cv_extra(r):
    return dict(clinvar_id=int(r.variation_id), cls=r.cls, stars=int(r.stars), gene=r.gene,
                mc=r.mc.split("|")[1].split(",")[0] if "|" in r.mc else "", hgvs_c=r.hgvs_c)

# ---------------------------------------------------------------- N1: one benign SNV per distance band
for f in F.itertuples():
    d = np.abs(POOL.pos.to_numpy() - f.pos)
    ok = null_ok(f, POOL.pos.to_numpy())
    for name, lo, hi in BANDS:
        idx = np.where(ok & (d > lo) & (d <= hi))[0]
        if not len(idx): continue
        r = POOL.iloc[idx[np.argmin(d[idx])]]
        add_pair(f, "N1", "single_benign", [bg_id(r.pos, r.ref, r.alt, "clinvar_benign", cv_extra(r))], band=name)

# ---------------------------------------------------------------- N3: dose, k benign SNVs within the GPN window
for f in F.itertuples():
    d = np.abs(POOL.pos.to_numpy() - f.pos)
    idx = np.where(null_ok(f, POOL.pos.to_numpy()) & (d <= GPN_HALF))[0]
    order = rng.permutation(idx)                   # nested sets: the 3 contain the 1, the 10 contain the 3
    for k in DOSES:
        if len(order) < k: continue
        keys = [bg_id(r.pos, r.ref, r.alt, "clinvar_benign", cv_extra(r)) for r in POOL.iloc[order[:k]].itertuples()]
        add_pair(f, "N3", f"dose{k}", keys, band="win255")

# ---------------------------------------------------------------- N2: real common benign haplotypes (1kGP)
sites, haps = [], []
with gzip.open(f"{ROOT}/data/raw/1kgp/brca1_1kgp_phased.vcf.gz", "rt") as fh:
    for line in fh:
        if line[0] == "#": continue
        c = line.rstrip("\n").split("\t")
        if len(c[3]) != 1 or len(c[4]) != 1 or c[4] not in "ACGT": continue
        af = float(dict(kv.split("=", 1) for kv in c[7].split(";") if "=" in kv)["AF"])
        if af < HAP_MIN_AF: continue
        g = np.array([x[0::2] for x in c[9:]]).ravel()      # '0|1' -> '01'; two haplotypes per sample
        sites.append((int(c[1]), c[3], c[4], af)); haps.append(np.array(list("".join(g))) == "1")
H = np.array(haps)                                          # (sites, 6404 haplotypes)
S = pd.DataFrame(sites, columns=["pos", "ref", "alt", "af"])
S = S.merge(CV[["pos", "ref", "alt", "cls", "stars", "variation_id", "mc", "gene", "hgvs_c"]], on=["pos", "ref", "alt"], how="left")
keep = (S.cls == "B/LB").to_numpy()
S, H = S[keep].reset_index(drop=True), H[keep]
pat = Counter(map(bytes, np.packbits(H.T, axis=1)))
top = [p for p, _ in pat.most_common() if np.unpackbits(np.frombuffer(p, np.uint8))[:len(S)].sum() >= HAP_MIN_SITES][:N_HAPS]
HAP_INFO = []
for j, p in enumerate(top):
    bits = np.unpackbits(np.frombuffer(p, np.uint8))[:len(S)].astype(bool)
    HAP_INFO.append(dict(hap=f"hap{j+1}", freq=pat[p] / H.shape[1], n_sites=int(bits.sum()),
                         sites=S[bits].apply(lambda r: f"{r.pos}:{r.ref}>{r.alt}", axis=1).tolist()))
    hs = S[bits]
    for f in F.itertuples():
        hh = hs[null_ok(f, hs.pos.to_numpy())]
        keys = [bg_id(r.pos, r.ref, r.alt, "1kgp_haplotype", cv_extra(r) | {"af_1kgp": r.af}) for r in hh.itertuples()]
        if keys: add_pair(f, "N2", f"hap{j+1}", keys, band="gene")

# ---------------------------------------------------------------- P1: ClinVar benign SNV in the same codon
def codon_bases(g, cpos):          # genomic 1-based positions of codon positions 1..3 (minus strand)
    return [g - (k - cpos) for k in (1, 2, 3)]
def translate(g_positions, edits):
    s = "".join((edits.get(p, ref_at(p))).translate(COMP) for p in g_positions)
    return CODON[s], s
cod = CV[CV.codon.notna() & (CV.gene == "BRCA1")]
PF = cod[cod.cls == "P/LP"]; PB = cod[cod.cls == "B/LB"]
P1_focal, n_drop = [], Counter()
for fr in PF.itertuples():
    gp = codon_bases(fr.pos, int(fr.codon_pos))
    ref_aa = AA3.get(str(fr.hgvs_p)[:3]); alt_aa = AA3.get(str(fr.hgvs_p)[-3:]) if pd.notna(fr.hgvs_p) else None
    aa0, _ = translate(gp, {})
    if ref_aa is None or aa0 != ref_aa: n_drop["focal codon check failed (exon junction / HGVS)"] += 1; continue
    aa1, _ = translate(gp, {fr.pos: fr.alt})
    if alt_aa is not None and aa1 != alt_aa: n_drop["focal ALT translation != HGVS"] += 1; continue
    for br in PB[(PB.codon == fr.codon) & (PB.codon_pos != fr.codon_pos)].itertuples():
        if br.pos not in gp: n_drop["background not in focal codon (junction)"] += 1; continue
        aa2, _ = translate(gp, {fr.pos: fr.alt, br.pos: br.alt})
        fid = f"C{fr.variation_id}"
        if fid not in {x["focal_id"] for x in P1_focal}:
            P1_focal.append(dict(focal_id=fid, var_idx=-1, pos=fr.pos, ref=fr.ref, alt=fr.alt, clinvar_id=fr.variation_id,
                                 label=fr.clnsig, category="Nonsense SNV" if aa1 == "*" else "Missense SNV" if aa1 != aa0 else "Synonymous SNV",
                                 set="same_codon_focal", codon=fr.codon, codon_pos=fr.codon_pos, hgvs_c=fr.hgvs_c,
                                 hgvs_p=fr.hgvs_p, mc=fr.mc, source="clinvar_same_codon"))
        fobj = pd.Series(P1_focal[-1] if P1_focal[-1]["focal_id"] == fid else next(x for x in P1_focal if x["focal_id"] == fid))
        prot = "null" if aa2 == aa1 else "interact"
        rna = "interact" if (aa1 == "*") != (aa2 == "*") else "null"     # NMD trigger gained or lost
        sub = ("stop_lost" if aa1 == "*" and aa2 != "*" else "stop_kept" if aa1 == "*" else
               "stop_gained" if aa2 == "*" else "aa_unchanged" if aa2 == aa1 else "aa_reverted" if aa2 == aa0 else "aa_changed")
        k = bg_id(br.pos, br.ref, br.alt, "clinvar_benign_same_codon", cv_extra(br))
        add_pair(fobj, "P1", sub, [k], band="codon", expect_protein=prot, expect_rna=rna,
                 note=f"{aa0}>{aa1} with bg -> {aa2}")
F = pd.concat([F, pd.DataFrame(P1_focal)], ignore_index=True)

# ---------------------------------------------------------------- P2: second truncating P/LP SNV in cis (masking)
NS = CV[(CV.cls == "P/LP") & (CV.gene == "BRCA1") & CV.mc.str.contains("nonsense")].drop_duplicates("pos")
for f in F[(F.source == "bench01_panel") & (F.category == "Nonsense SNV")].itertuples():
    d = np.abs(NS.pos.to_numpy() - f.pos)
    for band, lo, hi in [("near", 2, GPN_HALF), ("far", GPN_HALF, 100_000)]:
        idx = np.where((d > lo) & (d <= hi))[0]
        if not len(idx): continue
        r = NS.iloc[idx[np.argmin(d[idx])]]
        add_pair(f, "P2", f"second_stop_{band}", [bg_id(r.pos, r.ref, r.alt, "clinvar_pathogenic_stop", cv_extra(r))],
                 band=band, expect_protein="interact", expect_rna="interact",
                 note="protein already truncated in cis: focal adds ~nothing (masking)")

# ---------------------------------------------------------------- L1: ClinVar-observed combinations (MNVs)
BRall = pd.read_csv(f"{ROOT}/data/processed/clinvar_brca1.tsv", sep="\t")
snvrec = CV.set_index(["pos", "ref", "alt"])
L1 = []
for m in BRall[BRall.is_mnv].itertuples():
    parts = [(m.pos + i, a, b) for i, (a, b) in enumerate(zip(m.ref, m.alt)) if a != b]
    if len(parts) != 2 or any(p not in snvrec.index for p in parts): continue
    recs = [snvrec.loc[p] for p in parts]
    recs = [r.iloc[0] if isinstance(r, pd.DataFrame) else r for r in recs]
    for i in (0, 1):
        fp, bp = parts[i], parts[1 - i]
        fr, brr = recs[i], recs[1 - i]
        fid = f"M{m.variation_id}_{i}"
        F = pd.concat([F, pd.DataFrame([dict(focal_id=fid, var_idx=-1, pos=fp[0], ref=fp[1], alt=fp[2],
                       clinvar_id=int(fr.variation_id), label=fr.clnsig, category="MNV component", set="mnv_component",
                       codon=fr.codon, codon_pos=fr.codon_pos, hgvs_c=fr.hgvs_c, hgvs_p=fr.hgvs_p, mc=fr.mc,
                       source="clinvar_mnv")])], ignore_index=True)
        k = bg_id(bp[0], bp[1], bp[2], "clinvar_mnv_component",
                  dict(clinvar_id=int(brr.variation_id), cls=brr.cls, stars=int(brr.stars), gene="BRCA1",
                       mc=brr.mc.split("|")[1].split(",")[0] if "|" in brr.mc else "", hgvs_c=brr.hgvs_c))
        fobj = F.iloc[-1]
        add_pair(fobj, "L1", "mnv", [k], band="adjacent", expect_protein="observed", expect_rna="observed",
                 note=f"MNV {m.hgvs_c} ({m.hgvs_p}) is {m.cls} [{m.clnsig}]; parts {fr.cls} + {brr.cls}")

# ---------------------------------------------------------------- assemble
P = pd.DataFrame(PAIRS)
P.insert(0, "pair_id", [f"p{i:05d}" for i in range(len(P))])
Bk = pd.DataFrame(BG.values())
used_focal = set(P.focal_id) | set(F[F.source == "bench01_panel"].focal_id)
F = F[F.focal_id.isin(used_focal)].drop_duplicates("focal_id").reset_index(drop=True)
assert (F.pos.map(ref_at) == F.ref).all()

calls = []
for f in F.itertuples():   # T0: every focal alone
    calls.append(dict(kind="focal_alone", tier="T0", subtier="baseline", pair_id="", focal_id=f.focal_id,
                      pos=f.pos, ref=f.ref, alt=f.alt, bg_keys=""))
fpos = F.set_index("focal_id")
for p in P.itertuples():   # focal scored with its background written in
    f = fpos.loc[p.focal_id]
    calls.append(dict(kind="focal_with_bg", tier=p.tier, subtier=p.subtier, pair_id=p.pair_id, focal_id=p.focal_id,
                      pos=f.pos, ref=f.ref, alt=f.alt, bg_keys=p.bg_keys))
for b in Bk.itertuples():  # each background alone, centred on itself (defines "model-null" backgrounds)
    calls.append(dict(kind="bg_alone", tier="BG", subtier=b.source, pair_id="", focal_id=b.bg_key,
                      pos=b.pos, ref=b.ref, alt=b.alt, bg_keys=""))
C = pd.DataFrame(calls)
C.insert(0, "call_id", np.arange(len(C)))

os.makedirs(f"{ROOT}/data", exist_ok=True)
F.to_csv(f"{ROOT}/data/focal.tsv", sep="\t", index=False)
Bk.to_csv(f"{ROOT}/data/backgrounds.tsv", sep="\t", index=False)
P.to_csv(f"{ROOT}/data/pairs.tsv", sep="\t", index=False)
C.to_csv(f"{ROOT}/data/calls.tsv", sep="\t", index=False)
summ = dict(n_focal=len(F), focal_by_source=F.source.value_counts().to_dict(), n_backgrounds=len(Bk),
            bg_by_source=Bk.source.value_counts().to_dict(), n_pairs=len(P),
            pairs_by_tier=P.groupby(["tier", "subtier"]).size().astype(int).to_dict(),
            pairs_by_band_N1=P[P.tier == "N1"].band.value_counts().to_dict(),
            pairs_gpn_visible=int((P.n_in_gpn_window > 0).sum()), n_calls=len(C),
            calls_by_kind=C.kind.value_counts().to_dict(), haplotypes=HAP_INFO, p1_drops=dict(n_drop),
            benign_pool=len(POOL), n_common_benign_1kgp_sites=len(S))
summ["pairs_by_tier"] = {f"{a}/{b}": v for (a, b), v in summ["pairs_by_tier"].items()}
json.dump(summ, open(f"{ROOT}/results/dataset_summary.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in summ.items() if k != "haplotypes"}, indent=1, default=str))
for h in HAP_INFO: print(h["hap"], f"freq={h['freq']:.3f}", "n_sites", h["n_sites"], h["sites"][:6])
