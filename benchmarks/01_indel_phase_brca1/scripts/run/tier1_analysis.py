"""Tier-1 control analysis (run 3, tier1_run/): T1 repeat, F1 float32, T2 Benign SNVs everywhere, T3 Benign indels,
T4 indel representation.

Run from the experiment root (needs the full merged result arrays, which are not in this repo):
  python run/tier1_analysis.py
Writes results/report/tier1.json, results/report/t*_*.tsv and ../figures/v3_t1_*.pdf.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ag_data
from ag_data import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = f"{ROOT}/results/report"; FIG = os.path.join(ROOT, "..", "figures")
rng = np.random.default_rng(31)
res = {}
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.titlesize": 7, "axes.titlelocation": "left", "axes.edgecolor": "#52514e"})
C_B, C_S, C_I, GR, INK, C_BI, C_M = "#1baf7a", "#2a78d6", "#eb6834", "#9a9890", "#0b0b0b", "#0e7a55", "#6250d6"
SCS = [s for s in SCORERS if len(SC[s])]


def ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return [round(float(np.quantile(v, .025)), 3), round(float(np.quantile(v, .975)), 3)]


def boot_auc(s, y, n=1000):
    ok = np.isfinite(s); s, y = s[ok], y[ok]; i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    if len(i1) < 5 or len(i0) < 5: return [np.nan, np.nan, np.nan]
    bs = [auroc(s[np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]], np.r_[np.ones(len(i1)), np.zeros(len(i0))].astype(int)) for _ in range(n)]
    return [round(auroc(s, y), 3)] + ci(bs)


def med_ci(x, n=1000):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return [round(float(np.median(x)), 3)] + ci([np.median(rng.choice(x, len(x))) for _ in range(n)])


# per-scorer floor (median change at +128 over the 1,589 Pathogenic variants), as in analysis_v2 A1
R0P = get("baseline", "L1048576", V_ALL)[0]; R128P = get("shift", "tau128", V_ALL)[0]
FLOOR = np.array([np.nanmedian(change(R0P, R128P, SC[s])) for s in SCS])


def fold(Ra, Rb):
    """Per-variant fold over floor: geometric mean over scorers of c_s(v) / f_s (c_s floored at 1e-3)."""
    C = np.stack([change(Ra, Rb, SC[s]) for s in SCS]) / FLOOR[:, None]
    return np.exp(np.nanmean(np.log(np.maximum(C, 0.1)), 0))


def fold_cell(Ra, Rb):
    """Cell summary as in analysis_v2 A1: geometric mean over scorers of median_v c_s(v) / f_s."""
    med = np.maximum(np.array([np.nanmedian(change(Ra, Rb, SC[s])) for s in SCS]) / FLOOR, 0.1)   # as analysis_v2 A1
    return float(np.exp(np.nanmean(np.log(med))))


# ======================================================================== T1 repeat (determinism) and F1 float32
rep = np.sort(STORE[("repeat", "rep_a")][0])
Ra, Rb = get("repeat", "rep_a", rep)[0], get("repeat", "rep_b", rep)[0]
Rbase = get("baseline", "L1048576", rep)[0]
t1 = {"n": int(len(rep)),
      "within_job_identical_frac_values": round(float(np.mean((Ra == Rb) | (np.isnan(Ra) & np.isnan(Rb)))), 4),
      "within_job_max_abs_diff": float(np.nanmax(np.abs(Ra - Rb))),
      "across_job_identical_frac_values": round(float(np.mean((Ra == Rbase) | (np.isnan(Ra) & np.isnan(Rbase)))), 4),
      "across_job_max_abs_diff_over_MAD": float(np.nanmax(np.abs(Ra - Rbase)[:, EFF] / MAD[EFF])),
      "within_job_fold_cell": round(fold_cell(Ra, Rb), 3) if np.nanmax(np.abs(Ra - Rb)) > 0 else 0.0,
      "across_job_fold_cell": round(fold_cell(Rbase, Ra), 3) if np.nanmax(np.abs(Ra - Rbase)) > 0 else 0.0}
t1["across_job_change_median_MAD"] = round(float(np.nanmedian(change(Rbase, Ra))), 4)
res["T1_repeat"] = t1

f1 = {}
if STORE32:
    v32 = np.sort(STORE32[("baseline", "L1048576")][0])
    B0f, B1f, B128f = (np.full((len(v32), len(FEAT)), np.nan, np.float32) for _ in range(3))

    def get32(c):
        v, R, _ = STORE32[c]; i = pd.Series(np.arange(len(v)), index=v).reindex(v32).to_numpy().astype(int); return R[i]
    B0f, B1f, B128f = get32(("baseline", "L1048576")), get32(("shift", "tau1")), get32(("shift", "tau128"))
    B0h, B1h, B128h = get("baseline", "L1048576", v32)[0], get("shift", "tau1", v32)[0], get("shift", "tau128", v32)[0]
    grp = {"Benign SNV": np.array([CAT[v] == "Benign SNV" for v in v32]), "Path. SNV": np.array([CAT[v] not in ("Benign SNV",) and VTYPE[v] == "SNV" for v in v32]),
           "Path. indel": np.array([VTYPE[v] != "SNV" for v in v32])}
    for g, m in grp.items():
        d = {}
        for lab, (a, b) in {"bf16 +128": (B0h, B128h), "fp32 +128": (B0f, B128f), "bf16 +1": (B0h, B1h), "fp32 +1": (B0f, B1f), "fp32 vs bf16 baseline": (B0h, B0f)}.items():
            ok = m & np.isfinite(b[:, EFF[0]]) & np.isfinite(a[:, EFF[0]])
            d[lab] = {"n": int(ok.sum()), "change": med_ci(change(a[ok], b[ok]), 500),
                      "per_scorer": {s: round(float(np.nanmedian(change(a[ok], b[ok], SC[s]))), 3) for s in SCS}}
        f1[g] = d
    # distinct values per track (quantisation) in fp32 vs bf16 for splice-site usage
    c = SC["SPLICE_SITE_USAGE"]
    f1["SSU_frac_exact_zero_change_tau1"] = {"bf16": round(float(np.mean(B1h[:, c] == B0h[:, c])), 3), "fp32": round(float(np.mean(B1f[:, c] == B0f[:, c])), 3)}
    # does float32 preserve the RNA-seq sign / scores? (rank agreement bf16 vs fp32 at baseline)
    f1["RNA_spearman_bf16_vs_fp32_baseline"] = round(spearman(score(B0h, "RNA_SEQ"), score(B0f, "RNA_SEQ")), 4)
    mi = grp["Path. indel"]
    f1["indel_RNA_spearman_0_vs_1"] = {"bf16": round(spearman(score(B0h[mi], "RNA_SEQ"), score(B1h[mi], "RNA_SEQ")), 3),
                                       "fp32": round(spearman(score(B0f[mi], "RNA_SEQ"), score(B1f[mi], "RNA_SEQ")), 3)}
res["F1_fp32"] = f1

# ======================================================================== T2 Benign SNVs in every family
VS = np.r_[V_ALL, B150, BIND]; cat = np.array([CAT[v] for v in VS]); isSNV = np.array([VTYPE[v] == "SNV" for v in VS])
R0 = get("baseline", "L1048576", VS)[0]
FAMS = ([("flank", c) for c in ["L524288", "L262144", "L131072", "L32768", "L16384"]] +
        [("shift", f"tau{t}") for t in [1, 4, 16, 37, 64, 128, 129, 100000]] + [("rc", "rc")] +
        [("benign", c) for c in ["far100k_all", "rand10", "near1", "all"]] +
        [("edit1", f"{a}_{b}") for a in ["benign", "path", "del1"] for b in "ABCD" if ("edit1", f"{a}_{b}") in STORE] +
        [("hprc", f"{i}.{h}") for i in ["HG002", "HG005", "NA19240"] for h in ["maternal", "paternal"]] +
        [("hap_decomp", f"HG002.{h}.{k}") for h in ["maternal", "paternal"] for k in ["snvonly", "indelonly"]])


def clab(f, c):
    if f == "flank": return f"{int(c[1:]) // 1024} kb window"
    if f == "shift": return "+100 kb" if c == "tau100000" else f"+{c[3:]} bp"
    if f == "rc": return "reverse complement"
    if f == "benign": return {"far100k_all": "benign: all >100 kb", "rand10": "benign: random 10", "near1": "benign: nearest 1", "all": "benign: all in window"}[c]
    if f == "edit1":
        a, b = c.split("_"); return {"benign": "benign SNV", "path": "path. SNV", "del1": "1-bp del."}[a] + " " + {"A": "<1k", "B": "1-10k", "C": "10-100k", "D": ">100k"}[b]
    if f == "hprc": return c.replace(".maternal", " mat").replace(".paternal", " pat")
    return c.replace("HG002.", "HG002 ").replace("maternal.", "mat ").replace("paternal.", "pat ").replace("snvonly", "SNVs only").replace("indelonly", "indels only")


rows, aucrows = [], []
base_auc = {}
for s in ["RNA_SEQ", "SPLICE_SITE_USAGE"]:
    for k_ in ["Splice SNV", "Missense SNV", "Other SNV"]:
        m = np.isin(cat, [k_, "Benign SNV"]); base_auc[(s, k_)] = boot_auc(np.abs(score(R0[m], s)), (cat[m] == k_).astype(int))
for f, c in FAMS:
    R = get(f, c, VS)[0]; ok = np.isfinite(R[:, EFF[0]])
    for k_ in CATS_X:
        m = ok & (cat == k_)
        if m.sum() < 20: continue
        fv = fold(R0[m], R[m])
        rows.append(dict(family=f, condition=c, label=clab(f, c), category=k_, n=int(m.sum()), fold_cell=fold_cell(R0[m], R[m]),
                         fold_var_median=float(np.median(fv))))
    for s in ["RNA_SEQ", "SPLICE_SITE_USAGE"]:
        a = np.abs(score(R, s))
        for k_ in ["Splice SNV", "Missense SNV", "Other SNV"]:
            m = ok & np.isin(cat, [k_, "Benign SNV"])
            if (m & (cat == "Benign SNV")).sum() < 20 or (m & (cat == k_)).sum() < 10: continue
            # paired comparison: same variants at baseline
            yy = (cat[m] == k_).astype(int); a0 = np.abs(score(R0[m], s)); a1 = a[m]
            i1, i0 = np.where(yy == 1)[0], np.where(yy == 0)[0]; dd = []
            for _ in range(500):
                b = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]; dd.append(auroc(a1[b], yy[b]) - auroc(a0[b], yy[b]))
            aucrows.append(dict(family=f, condition=c, label=clab(f, c), scorer=s, category=k_, n_path=len(i1), n_benign=len(i0),
                                auc=round(auroc(a1, yy), 3), auc_base_same_variants=round(auroc(a0, yy), 3), diff_ci=ci(dd)))
T2 = pd.DataFrame(rows); T2.to_csv(f"{OUT}/t2_fold_by_family.tsv", sep="\t", index=False)
T2A = pd.DataFrame(aucrows); T2A.to_csv(f"{OUT}/t2_auroc_by_family.tsv", sep="\t", index=False)
bn = T2[T2.category == "Benign SNV"].set_index("label").fold_cell
res["T2_benign_fold_by_condition"] = bn.round(2).to_dict()
res["T2_benign_conditions_above_2x"] = bn[bn > 2].round(2).to_dict()
sig_drop = T2A[T2A.diff_ci.apply(lambda x: x[1] < 0)]
res["T2_auroc_significant_drops"] = sig_drop[["label", "scorer", "category", "auc_base_same_variants", "auc", "diff_ci"]].to_dict("records")
res["T2_auroc_largest_drop"] = T2A.assign(d=T2A.auc - T2A.auc_base_same_variants).sort_values("d").head(8)[["label", "scorer", "category", "auc_base_same_variants", "auc", "diff_ci"]].to_dict("records")
res["T2_n_conditions_tested"] = int(T2A.label.nunique())

# ======================================================================== T3 Benign indels
fs_ = cat == "Frameshift indel"; oi = cat == "Other indel"; bi = cat == "Benign indel"
t3 = {"n": int(bi.sum()), "n_by_type": pd.Series([VTYPE[v] for v in VS[bi]]).value_counts().to_dict()}
lenchg = {}
P_ = pd.read_csv(f"{ROOT}/data/processed/variants/brca1_pathogenic.tsv", sep="\t").set_index("var_idx")
BI_ = pd.read_csv(f"{ROOT}/data/processed/variants/benign_indels.tsv", sep="\t").set_index("var_idx")
dlen = np.array([abs(len(P_.ref[v]) - len(P_.alt[v])) if v < 100000 else (abs(len(BI_.ref[v]) - len(BI_.alt[v])) if v >= 200000 else 0) for v in VS])
# parity of RNA-seq predictions: phase 0 vs other phases, per class
par = {}
r0 = score(R0, "RNA_SEQ")
for lab, m in [("Frameshift indel", fs_), ("Other indel", oi), ("Benign indel", bi), ("Benign indel, 1-bp", bi & (dlen == 1)), ("Frameshift, 1-bp", fs_ & (dlen == 1))]:
    d = {}
    for t in [1, 4, 16, 37, 64, 128]:
        r = score(phase(t, VS)[0], "RNA_SEQ"); mm = m & np.isfinite(r)
        if mm.sum() < 15: continue
        ag = (np.sign(r[mm]) == np.sign(r0[mm])).astype(float)
        d[f"+{t}"] = {"n": int(mm.sum()), "spearman": round(spearman(r0[mm], r[mm]), 3),
                      "sign_agree": [round(ag.mean(), 3)] + ci([rng.choice(ag, len(ag)).mean() for _ in range(500)])}
    par[lab] = d
t3["parity_rna"] = par
# change relative to floor per condition, three indel classes
fc = {}
for f, c in [("shift", f"tau{t}") for t in [1, 4, 16, 37, 64, 128, 129]] + [("rc", "rc"), ("hprc", "HG002.maternal"), ("hprc", "HG002.paternal"), ("edit1", "del1_B")]:
    R = get(f, c, VS)[0]; ok = np.isfinite(R[:, EFF[0]]); d = {}
    for lab, m in [("Frameshift indel", fs_), ("Other indel", oi), ("Benign indel", bi), ("Benign SNV", cat == "Benign SNV")]:
        mm = ok & m
        if mm.sum() >= 20:
            fv = fold(R0[mm], R[mm])
            d[lab] = {"n": int(mm.sum()), "fold_cell": round(fold_cell(R0[mm], R[mm]), 2), "fold_var": med_ci(fv, 300),
                      "rna_change": round(float(np.nanmedian(np.abs(score(R[mm], "RNA_SEQ") - r0[mm]))), 3)}
    fc[clab(f, c)] = d
t3["fold_by_condition"] = fc
# length x phase for Benign indels (RNA |change|), as Fig. Q3c
lp = {}
for lab, m in [("Benign indel", bi), ("Pathogenic indel", fs_ | oi)]:
    d = {}
    for lo, hi, nm in [(0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 4, "4"), (5, 50, "5+")]:
        mm = m & (dlen >= lo) & (dlen <= hi)
        if mm.sum() < 5: continue
        d[nm] = {"n": int(mm.sum())}
        for t in [1, 37, 64, 128]:
            r = score(phase(t, VS)[0], "RNA_SEQ"); q = mm & np.isfinite(r)
            if q.sum() >= 5: d[nm][f"+{t}"] = round(float(np.nanmedian(np.abs(r[q] - r0[q]))), 3)
    lp[lab] = d
t3["len_x_phase_rna_abs_change"] = lp
# classification: Pathogenic indels vs Benign indels, baseline and 6-phase mean, plus under perturbations
PH6 = [0, 1, 4, 16, 37, 64]
cls = {}
for lab, pm in [("Frameshift vs Benign indel", fs_), ("Other indel vs Benign indel", oi)]:
    m = (pm | bi); yy = pm[m].astype(int); d = {}
    have6 = np.all([np.isfinite(phase(t, VS)[0][:, EFF[0]]) for t in PH6], 0)
    for s in ["RNA_SEQ", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS", "CAGE", "CHIP_HISTONE", "CONTACT_MAPS"]:
        e = {"baseline": boot_auc(np.abs(score(R0[m], s)), yy, 500)}
        for f, c in [("shift", "tau1"), ("shift", "tau37"), ("rc", "rc"), ("hprc", "HG002.maternal")]:
            R = get(f, c, VS)[0]; e[clab(f, c)] = round(auroc(np.abs(score(R[m], s)), yy), 3)
        m6 = m & have6
        if (m6 & pm).sum() >= 20:
            avg = np.nanmean([phase(t, VS)[0][m6] for t in PH6], 0)
            e["6-phase mean (P600 indels)"] = boot_auc(np.abs(score(avg, s)), pm[m6].astype(int), 500)
            e["phase 0, same variants"] = round(auroc(np.abs(score(R0[m6], s)), pm[m6].astype(int)), 3)
        d[s] = e
    cls[lab] = d
t3["classification"] = cls
# location confound: fraction exonic (MANE CDS) for Benign vs Pathogenic indels
g = pd.read_feather(f"{ROOT}/data/annotation/gencode.v46.annotation.gtf.gz.feather")
cds = g[(g.gene_name == "BRCA1") & (g.Feature == "CDS") & g.tag.astype(str).str.contains("MANE_Select")][["Start", "End"]].to_numpy()
posv = np.array([ag_data._meta.pos[v] for v in VS])
inc = np.array([((cds[:, 0] < p) & (p <= cds[:, 1])).any() for p in posv])
t3["frac_in_CDS"] = {"Frameshift indel": round(float(inc[fs_].mean()), 3), "Other indel": round(float(inc[oi].mean()), 3), "Benign indel": round(float(inc[bi].mean()), 3)}
res["T3_benign_indels"] = t3

# ======================================================================== T4 representation (left- vs right-aligned)
rv = np.sort(STORE[("repr", "right_plus")][0])
mr = pd.concat([M3[(M3.family == "repr") & (M3.condition == "right_plus")]]).drop_duplicates("var_idx").set_index("var_idx")
lpos = np.array([ag_data._meta.pos[v] for v in rv]); rpos = mr.pos.reindex(rv).to_numpy()
k = rpos - lpos
L0 = get("baseline", "L1048576", rv)[0]; Rp = get("repr", "right_plus", rv)[0]; Rr = get("repr", "right_rc", rv)[0]; Lr = get("rc", "rc", rv)[0]
isb = rv >= 200000
t4 = {"n": int(len(rv)), "n_benign": int(isb.sum()), "k_distribution": pd.Series(k).value_counts().sort_index().head(12).to_dict()}
fv = fold(L0, Rp)
t4["fold_left_vs_right_plus"] = {"all": med_ci(fv), "Pathogenic": med_ci(fv[~isb]), "Benign": med_ci(fv[isb]),
                                 "frac_above_2x": round(float(np.mean(fv > 2)), 3)}
rl, rr_ = score(L0, "RNA_SEQ"), score(Rp, "RNA_SEQ")
t4["rna_left_vs_right_plus"] = {"spearman": round(spearman(rl, rr_), 3), "sign_agree": round(float(np.mean(np.sign(rl) == np.sign(rr_))), 3),
                                "median_abs_diff": round(float(np.nanmedian(np.abs(rl - rr_))), 3)}
# by parity of k (right alignment moves the window by k bp)
t4["by_k_parity"] = {p: {"n": int((k % 2 == i).sum()), "fold": med_ci(fv[k % 2 == i], 300),
                         "rna_sign_agree": round(float(np.mean(np.sign(rl[k % 2 == i]) == np.sign(rr_[k % 2 == i]))), 3),
                         "rna_spearman": round(spearman(rl[k % 2 == i], rr_[k % 2 == i]), 3)} for i, p in [(1, "odd k"), (0, "even k")]}
# decomposition for k in {1,4,16,37,64}: right_plus(k) has the same window as left at +k -> difference = stitching only
dec = {}
for kk in [1, 4, 16, 37, 64]:
    m = k == kk
    if m.sum() < 10: continue
    Lk = get("shift", f"tau{kk}", rv)[0]; mm = m & np.isfinite(Lk[:, EFF[0]])
    if mm.sum() < 10: continue
    dec[f"k={kk}"] = {"n": int(mm.sum()),
                      "total (left 0 -> right)": med_ci(fold(L0[mm], Rp[mm]), 300),
                      "phase only (left 0 -> left +k)": med_ci(fold(L0[mm], Lk[mm]), 300),
                      "stitching only (left +k -> right)": med_ci(fold(Lk[mm], Rp[mm]), 300),
                      "rna_spearman_left+k_vs_right": round(spearman(score(Lk[mm], "RNA_SEQ"), score(Rp[mm], "RNA_SEQ")), 3)}
t4["decomposition"] = dec
# reverse strand: does representation explain the RC-indel effect? four forms L+, R+, L-, R-
okr = np.isfinite(Lr[:, EFF[0]]) & np.isfinite(Rr[:, EFF[0]])
pairs = {"L+ vs L- (v2 RC effect)": (L0, Lr), "R+ vs R-": (Rp, Rr), "L+ vs R- (same anchor in model frame)": (L0, Rr),
         "R+ vs L- (same anchor in model frame)": (Rp, Lr), "L+ vs R+": (L0, Rp), "L- vs R-": (Lr, Rr)}
t4["rc_pairs_fold"] = {nm: med_ci(fold(a[okr], b[okr]), 300) for nm, (a, b) in pairs.items()}
t4["rc_pairs_rna_spearman"] = {nm: round(spearman(score(a[okr], "RNA_SEQ"), score(b[okr], "RNA_SEQ")), 3) for nm, (a, b) in pairs.items()}
# per scorer, contact maps / ChIP-TF (where v2 saw the RC blow-up)
t4["rc_pairs_per_scorer"] = {nm: {s: round(float(np.nanmedian(change(a[okr], b[okr], SC[s]) / FLOOR[SCS.index(s)])), 2) for s in ["CONTACT_MAPS", "CHIP_TF", "RNA_SEQ", "DNASE"]}
                             for nm, (a, b) in pairs.items()}
res["T4_representation"] = t4

# ======================================================================== figure
fig = plt.figure(figsize=(7.4, 7.0))
gs = fig.add_gridspec(2, 3, hspace=0.9, wspace=0.6)
# (a) repeat + fp32 floors
ax = fig.add_subplot(gs[0, 0])
if f1:
    labs_ = ["bf16 +128", "fp32 +128", "bf16 +1", "fp32 +1"]; xx = np.arange(len(labs_))
    for j, (g_, col) in enumerate([("Benign SNV", C_B), ("Path. SNV", C_S), ("Path. indel", C_I)]):
        y = [f1[g_][l]["change"][0] for l in labs_]
        ax.bar(xx + (j - 1) * 0.26, y, 0.25, color=col, label=g_)
    ax.set_xticks(xx); ax.set_xticklabels(labs_, rotation=30, fontsize=6); ax.set_ylabel("median change (MAD units)")
    ax.axhline(t1["across_job_change_median_MAD"], color=INK, lw=0.8, ls=":")
    ax.legend(frameon=False, fontsize=5.5); ax.set_title("(a) floor: bfloat16 vs float32\n(dotted: repeat across jobs)")
# (b) Benign SNV fold over floor by condition
ax = fig.add_subplot(gs[0, 1:])
sel = T2[T2.category.isin(["Benign SNV", "Missense SNV", "Splice SNV", "Benign indel", "Frameshift indel"])]
order = [clab(*x) for x in FAMS]
for k_, col, mk in [("Benign SNV", C_B, "o"), ("Missense SNV", C_M, "s"), ("Splice SNV", C_S, "^"), ("Benign indel", C_BI, "D"), ("Frameshift indel", C_I, "v")]:
    d = sel[sel.category == k_].set_index("label").fold_cell.reindex(order)
    ax.scatter(np.arange(len(order)), d.to_numpy(), s=9, color=col, marker=mk, label=k_, zorder=3)
ax.axhline(1, color=GR, lw=0.6); ax.axhline(2, color=GR, lw=0.6, ls="--"); ax.set_yscale("log", base=2)
ax.set_xticks(np.arange(len(order))); ax.set_xticklabels(order, rotation=90, fontsize=5); ax.set_ylabel("change / floor")
ax.legend(frameon=False, fontsize=5.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.13)); ax.set_title("(b) every family, now with Benign controls", pad=22)
# (c) parity: sign agreement with phase 0 by phase
ax = fig.add_subplot(gs[1, 0])
for lab, col in [("Frameshift indel", C_I), ("Other indel", "#a3541e"), ("Benign indel", C_BI)]:
    ks_ = [t for t in ["+1", "+4", "+16", "+37", "+64", "+128"] if t in par[lab]]
    ax.plot(range(len(ks_)), [par[lab][t]["spearman"] for t in ks_], "-o", color=col, ms=3, lw=1.6, label=lab)
ax.axhline(0, color=GR, lw=0.6); ax.set_xticks(range(6)); ax.set_xticklabels(["+1", "+4", "+16", "+37", "+64", "+128"])
ax.set_xlabel("offset"); ax.set_ylabel("RNA-seq Spearman with phase 0"); ax.legend(frameon=False, fontsize=5.5); ax.set_title("(c) parity rule, all indel classes")
# (d) T3 classification baseline vs perturbations
ax = fig.add_subplot(gs[1, 1])
conds = ["baseline", "+1 bp", "+37 bp", "reverse complement", "HG002 mat"]
for s, col in [("RNA_SEQ", C_S), ("SPLICE_SITE_USAGE", C_I), ("CHIP_HISTONE", GR)]:
    e = cls["Frameshift vs Benign indel"][s]
    ax.plot(range(len(conds)), [e[c][0] if isinstance(e[c], list) else e[c] for c in conds], "-o", color=col, ms=3, lw=1.6, label=LABEL[s])
ax.axhline(0.5, color=GR, lw=0.6, ls="--"); ax.set_xticks(range(len(conds))); ax.set_xticklabels(["base", "+1", "+37", "RC", "HG002"], fontsize=6)
ax.set_ylabel("AUROC frameshift vs Benign indel"); ax.set_ylim(0.3, 1.0); ax.legend(frameon=False, fontsize=5.5); ax.set_title("(d) frameshift vs Benign indel")
# (e) T4 decomposition
ax = fig.add_subplot(gs[1, 2])
ks = list(dec.keys())
for j, (nm, col) in enumerate([("total (left 0 -> right)", INK), ("phase only (left 0 -> left +k)", C_S), ("stitching only (left +k -> right)", C_I)]):
    ax.bar(np.arange(len(ks)) + (j - 1) * 0.26, [dec[x][nm][0] for x in ks], 0.25, color=col, label={"total": "total", "phase only": "window shift (phase)", "stitching only": "stitching"}[nm.split(" (")[0]])
ax.axhline(1, color=GR, lw=0.6); ax.set_xticks(range(len(ks))); ax.set_xticklabels([f"{x}\n(n={dec[x]['n']})" for x in ks], fontsize=5.5)
ax.set_ylabel("change / floor (median indel)"); ax.set_ylim(0, 6.5); ax.legend(frameon=False, fontsize=5.5, loc="upper right"); ax.set_title("(e) left vs right alignment")
fig.savefig(f"{FIG}/v3_t1_controls.pdf", bbox_inches="tight"); plt.close(fig)

with open(f"{OUT}/tier1.json", "w") as fh:
    json.dump(res, fh, indent=1, default=float)
print(json.dumps(res, indent=1, default=float)[:30000])
