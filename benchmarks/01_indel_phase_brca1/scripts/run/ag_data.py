"""Shared loader for the BRCA1 AlphaGenome experiment (run 1 = results/merged, run 2 = next_run/results/merged).

Both runs are treated as one experiment: every (family, condition) block is merged over runs, features are restricted
to the 12 variant-effect scorers present in both runs, and all changes are expressed in units of the across-variant
MAD of the baseline score of the 1,589 core Pathogenic variants (per track).
"""
import os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCORERS = ["ATAC", "DNASE", "CAGE", "PROCAP", "RNA_SEQ", "SPLICE_SITES", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS",
           "POLYADENYLATION", "CHIP_TF", "CHIP_HISTONE", "CONTACT_MAPS"]
RES = {s: "1 bp" for s in SCORERS[:9]} | {"CHIP_TF": "128 bp", "CHIP_HISTONE": "128 bp", "CONTACT_MAPS": "2 kb"}
LABEL = {"ATAC": "ATAC", "DNASE": "DNase", "CAGE": "CAGE", "PROCAP": "PRO-cap", "RNA_SEQ": "RNA-seq",
         "SPLICE_SITES": "Splice sites", "SPLICE_SITE_USAGE": "Splice-site usage", "SPLICE_JUNCTIONS": "Splice junctions",
         "POLYADENYLATION": "PolyA", "CHIP_TF": "ChIP-TF", "CHIP_HISTONE": "ChIP-histone", "CONTACT_MAPS": "Contact maps"}
CATS = ["Benign SNV", "Splice SNV", "Missense SNV", "Other SNV", "Nonsense SNV", "Frameshift indel", "Other indel"]


def _load(d):
    F = pd.read_csv(f"{d}/features.tsv", sep="\t", keep_default_na=False)
    M = pd.read_csv(f"{d}/calls.tsv", sep="\t", keep_default_na=False)
    return F, M, np.load(f"{d}/raw.npy", mmap_mode="r"), np.load(f"{d}/quantile.npy", mmap_mode="r")


F1, M1, raw1, q1 = _load(f"{ROOT}/results/merged")
F2, M2, raw2, q2 = _load(f"{ROOT}/next_run/results/merged")
_k2 = {k: i for i, k in enumerate(zip(F2.scorer, F2.gene, F2.track))}
FEAT = F1[F1.scorer.isin(SCORERS)]
FEAT = FEAT[[k in _k2 for k in zip(FEAT.scorer, FEAT.gene, FEAT.track)]].reset_index(drop=True)
_c1 = FEAT.col.to_numpy(); _c2 = np.array([_k2[k] for k in zip(FEAT.scorer, FEAT.gene, FEAT.track)])
scorer_of = FEAT.scorer.to_numpy()


def _cols(F):
    k = {kk: i for i, kk in enumerate(zip(F.scorer, F.gene, F.track))}
    return np.array([k[kk] for kk in zip(FEAT.scorer, FEAT.gene, FEAT.track)])


def _fill(store, runs):
    for _M, _raw, _q, _c in runs:
        for (fam, cond), g in _M.groupby(["family", "condition"], sort=False):
            r = g.index.to_numpy()
            new = (g.var_idx.to_numpy(), np.asarray(_raw[r][:, _c], np.float32), np.asarray(_q[r][:, _c], np.float32))
            if (fam, cond) in store:
                old = store[(fam, cond)]; assert not np.isin(new[0], old[0]).any(), (fam, cond)
                new = tuple(np.concatenate([o, n]) for o, n in zip(old, new))
            store[(fam, cond)] = new


# run 3 (Tier-1 controls, tier1_run/) is merged into the same store when present; its float32 calls go to STORE32
RUNS = [(M1, raw1, q1, _c1), (M2, raw2, q2, _c2)]
M3 = pd.DataFrame(columns=M1.columns)
if os.path.exists(f"{ROOT}/tier1_run/results/merged/raw.npy"):
    F3, M3, raw3, q3 = _load(f"{ROOT}/tier1_run/results/merged")
    RUNS.append((M3, raw3, q3, _cols(F3)))
STORE, STORE32 = {}, {}
_fill(STORE, RUNS)
STORE[("shift", "tau0")] = STORE[("baseline", "L1048576")]
M32 = pd.DataFrame(columns=M1.columns)
if os.path.exists(f"{ROOT}/tier1_run/results_fp32/merged/raw.npy"):
    F32, M32, raw32, q32 = _load(f"{ROOT}/tier1_run/results_fp32/merged")
    _fill(STORE32, [(M32, raw32, q32, _cols(F32))])


def get(fam, cond, vs):
    """raw, quantile for variants vs (NaN rows where the condition was not run for a variant)."""
    v, R, Q = STORE[(fam, cond)]
    i = pd.Series(np.arange(len(v)), index=v).reindex(vs).to_numpy()
    ok = np.isfinite(i); out_r = np.full((len(vs), R.shape[1]), np.nan, np.float32); out_q = out_r.copy()
    out_r[ok] = R[i[ok].astype(int)]; out_q[ok] = Q[i[ok].astype(int)]
    return out_r, out_q


def has(fam, cond):
    return set(STORE[(fam, cond)][0]) if (fam, cond) in STORE else set()


def phase(tau, vs):
    return get("shift", f"tau{tau}", vs)


# ---- normalisation: per-track MAD over the 1,589 core Pathogenic baseline calls
V_ALL = np.sort([v for v in STORE[("baseline", "L1048576")][0] if v < 100000])
_R0 = get("baseline", "L1048576", V_ALL)[0]
MAD = np.nanmedian(np.abs(_R0 - np.nanmedian(_R0, 0)), 0) * 1.4826
keep = MAD > 0
EFF = np.where(keep)[0]
SC = {s: np.where((scorer_of == s) & keep)[0] for s in SCORERS}
SC_ALL = {s: np.where(scorer_of == s)[0] for s in SCORERS}
RNA = np.where((scorer_of == "RNA_SEQ") & (FEAT.gene.to_numpy() == "BRCA1") & keep)[0]

# ---- variant sets and categories
panels = pd.read_csv(f"{ROOT}/next_run/panels.tsv", sep="\t")
P600 = panels.var_idx[panels.panel == "P600"].to_numpy()
PNT = panels.var_idx[panels.panel == "PNT_SNV"].to_numpy()
B3 = panels.var_idx[panels.panel == "B3"].to_numpy()
B150 = np.sort(M2.var_idx[(M2.exp == "B1") & (M2.family == "baseline")].unique())
_meta = pd.concat([M1, M2, M3]).drop_duplicates("var_idx").set_index("var_idx")
VTYPE = _meta.var_type
_P = pd.read_csv(f"{ROOT}/data/processed/variants/brca1_pathogenic.tsv", sep="\t").set_index("var_idx")
_B = pd.read_csv(f"{ROOT}/data/processed/variants/benign_snv_pool.tsv", sep="\t").set_index("clinvar_id")
_bcons = _B.mc.astype(str).str.split(",").str[0].str.split("|").str[-1]
# Tier-1 Benign indel focal set (var_idx 200000+); empty before run 3
_BI = pd.read_csv(f"{ROOT}/data/processed/variants/benign_indels.tsv", sep="\t").set_index("var_idx") \
    if os.path.exists(f"{ROOT}/data/processed/variants/benign_indels.tsv") else pd.DataFrame(columns=["mc"])
BIND = np.sort([v for v in STORE[("baseline", "L1048576")][0] if v >= 200000])
CATS_X = CATS + ["Benign indel"]   # CATS keeps the v1/v2 layout; Benign indels are reported separately


def category(v):
    if v >= 200000: return "Benign indel"
    if v >= 100000: return "Benign SNV"
    c, t = _P.consequence.get(v, ""), _P.var_type.get(v, "")
    if t == "SNV":
        if c.startswith("splice"): return "Splice SNV"
        if c == "missense_variant": return "Missense SNV"
        if c == "nonsense": return "Nonsense SNV"
        return "Other SNV"
    return "Frameshift indel" if c == "frameshift_variant" else "Other indel"


def consequence(v):
    if v >= 200000: return str(_BI.mc.get(v, ""))
    if v >= 100000: return _bcons.get(int(_meta.clinvar_id[v]), "")
    return _P.consequence.get(v, "")


CAT = {v: category(v) for v in np.r_[V_ALL, B150, BIND]}


# ---- per-variant summaries
def z(R):
    return R / np.where(keep, MAD, np.nan)


def score(R, s):
    """One number per variant and scorer: mean |z| over the scorer's tracks; RNA-seq: signed BRCA1 gene mean z."""
    Z = z(R)
    if s == "RNA_SEQ": return np.nanmean(Z[..., RNA], -1)
    return np.nanmean(np.abs(Z[..., SC[s]]), -1)


def change(Ra, Rb, cols=None):
    """Per-variant context change: median over tracks of |Rb - Ra| / MAD."""
    cols = EFF if cols is None else cols
    return np.nanmedian((np.abs(Rb - Ra) / np.where(keep, MAD, np.nan))[:, cols], 1)


def magnitude(R):
    """Per-variant overall effect size: median over effect tracks of |z|."""
    return np.nanmedian(np.abs(z(R))[:, EFF], 1)


def called(Q, s, t=0.99):
    return (np.abs(Q[:, SC_ALL[s]]) >= t).any(1)


def auroc(score_, lab):
    ok = np.isfinite(score_); score_, lab = score_[ok], lab[ok]
    r = pd.Series(score_).rank().to_numpy(); n1 = lab.sum(); n0 = len(lab) - n1
    return float((r[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); ok = np.isfinite(a) & np.isfinite(b)
    return float(pd.Series(a[ok]).rank().corr(pd.Series(b[ok]).rank()))
