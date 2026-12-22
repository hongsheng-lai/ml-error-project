"""Borzoi BRCA1 indel-phase analysis: the AlphaGenome run 1-4 analyses (twoadic_phase.py, phase_run_analysis.py)
ported to the Borzoi outputs, plus Borzoi-only extras (replicates, reverse strand, fp32, cross-job floor).

Score = mean over the kept RNA-seq tracks of logSED_t / MAD_t (MAD_t: per-track MAD x 1.4826 over the 1,589 core
Pathogenic offset-0 calls, as ag_data.py), divided by the MAD x 1.4826 of that scalar over the same calls
(evaluate.py) -> "MAD units". Tracks kept: unstranded RNA tracks + the stranded tracks of BRCA1's strand (picked from
the data: the strand with the larger median REF exon coverage), with MAD_t > 0.
Usage: python run/analysis.py   -> results/analysis/{borzoi_phase.json, borzoi_predictions_rna.tsv, *.npz}, figures
"""
import glob, json, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D, RES = f"{ROOT}/data", f"{ROOT}/results"
OUT = f"{RES}/analysis"; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261111)
res = {}


def v2(x):
    x = int(abs(x)) % 128
    return 7 if x == 0 else (x & -x).bit_length() - 1


def rho(a, b):
    a, b = pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float)); ok = a.notna().to_numpy() & b.notna().to_numpy()
    return float(pd.Series(a[ok].to_numpy()).rank().corr(pd.Series(b[ok].to_numpy()).rank())) if ok.sum() > 2 else np.nan


def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool); r = pd.Series(s).rank().to_numpy(); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def load(d):
    ids, ls, rs = [], [], []
    for f in sorted(glob.glob(f"{d}/**/part_*.npz", recursive=True)):
        z = np.load(f); ids.append(z["call_id"]); ls.append(z["logsed"]); rs.append(z["refsum"])
    if not ids:
        return np.zeros(0, int), None, None
    return np.concatenate(ids), np.concatenate(ls), np.concatenate(rs)


# ---------------------------------------------------------------- load
M = pd.concat([pd.read_csv(f"{D}/{m}", sep="\t") for m in ("manifest_core.tsv", "manifest_reps.tsv", "manifest_rc.tsv")
               if os.path.exists(f"{D}/{m}")])
M = M.set_index("call_id")
ids, LS, RS = [], [], []
for sub in ("core", "reps", "rc"):
    i, l, r = load(f"{RES}/{sub}")
    if len(i):
        ids.append(i); LS.append(l); RS.append(r)
ids = np.concatenate(ids); LS = np.concatenate(LS).astype(np.float64); RS = np.concatenate(RS)
assert len(np.unique(ids)) == len(ids)
M = M.loc[ids]
res["n_calls_scored"] = {e: int(n) for e, n in M.groupby("exp").size().items()}
res["n_calls_expected"] = int(len(M))
tracks = pd.read_csv(glob.glob(f"{RES}/core/shard_*/tracks.tsv")[0], sep="\t").identifier.astype(str).to_numpy()
V = pd.read_csv(f"{D}/bench_variants.tsv", sep="\t").set_index("var_idx")
V["v2L"] = V.abs_len_change.map(v2)
V["cls"] = np.where(~V.is_indel, "SNV", np.where(V.abs_len_change.eq(0), "MNV (L=0)",
                    V.v2L.map(lambda k: f"v2(L)={k}" if k < 3 else "v2(L)>=3")))

# ---------------------------------------------------------------- tracks and normalisation
base = (M.exp == "core").to_numpy() & (M.condition == "offset0").to_numpy() & (M.replicate == 0).to_numpy()
core0 = base & M.var_idx.map(V.set).eq("pathogenic_core_1589").to_numpy()
strand = np.array([t[-1] if t[-1] in "+-" else "." for t in tracks])
medcov = {s: float(np.median(RS[base][:, strand == s])) for s in "+-."}
bstr = "+" if medcov["+"] > medcov["-"] else "-"
R0 = LS[core0]
MAD = np.median(np.abs(R0 - np.median(R0, 0)), 0) * 1.4826
keep = ((strand == ".") | (strand == bstr)) & (MAD > 0)
res["tracks"] = {"n_rna": int(len(tracks)), "median_ref_exon_coverage_by_strand_label": medcov,
                 "brca1_strand_label_used": bstr, "n_kept": int(keep.sum()),
                 "rule": "unstranded + stranded tracks of the higher-coverage strand label, MAD>0"}
Z = LS[:, keep] / MAD[keep]
M["score_raw"] = Z.mean(1)
x0 = M.score_raw[core0]
SMAD = float(np.median(np.abs(x0 - x0.median())) * 1.4826)
M["score"] = M.score_raw / SMAD
res["SMAD_raw"] = SMAD
M["track_change_key"] = np.arange(len(M))

# benchmark-format predictions for evaluate.py
bp = M[(M.bench_call_id >= 0) & (M.replicate == 0)]
bp[["bench_call_id", "score_raw"]].rename(columns={"bench_call_id": "call_id", "score_raw": "score"}).to_csv(
    f"{OUT}/borzoi_predictions_rna.tsv", sep="\t", index=False)


def piv(mask, col="score", by="condition"):
    return M[mask].pivot_table(index="var_idx", columns=by, values=col, aggfunc="first")


r0 = (M.replicate == 0).to_numpy()
core = (M.exp == "core").to_numpy() & r0
C = piv(core)  # var x condition (offsets, rc, right_plus)
OFFS = [0, 1, 4, 16, 37, 64, 128, 129]

# ---------------------------------------------------------------- A. runs 1-3 analogues (benchmark offsets)
a = {}
for k in ["v2(L)=0", "v2(L)=1", "v2(L)=2", "v2(L)>=3", "MNV (L=0)", "SNV"]:
    ix = V.index[V.cls == k].intersection(C.index)
    d = {"n": int(len(ix))}
    for o in OFFS[1:]:
        d[f"+{o}"] = {"spearman_vs_0": round(rho(C.loc[ix, "offset0"], C.loc[ix, f"offset{o}"]), 3),
                      "median_abs_change": round(float(np.median(np.abs(C.loc[ix, f"offset{o}"] - C.loc[ix, "offset0"]))), 3)}
    d["rc"] = {"spearman_vs_0": round(rho(C.loc[ix, "offset0"], C.loc[ix, "rc"]), 3),
               "median_abs_change": round(float(np.median(np.abs(C.loc[ix, "rc"] - C.loc[ix, "offset0"]))), 3)}
    a[k] = d
res["A_offset_agreement_by_class"] = a
fs = V.index[(V.category == "Frameshift indel") & (V.abs_len_change == 1)].intersection(C.index)
bi = V.index[(V.category == "Benign indel") & (V.abs_len_change == 1)].intersection(C.index)
ps = V.index[(V.category.isin(["Missense SNV", "Nonsense SNV", "Splice SNV", "Other SNV"]))].intersection(C.index)
res["A_headline_spearman_vs_offset0"] = {
    nm: {"n": int(len(ix)), **{f"+{o}": round(rho(C.loc[ix, "offset0"], C.loc[ix, f"offset{o}"]), 3) for o in OFFS[1:]}}
    for nm, ix in {"1-bp frameshift": fs, "1-bp Benign indel": bi, "Pathogenic SNV": ps}.items()}
# periodicity
per = {}
for k in ["v2(L)=0", "v2(L)=1", "v2(L)=2"]:
    ix = V.index[V.cls == k].intersection(C.index)
    per[k] = round(rho(C.loc[ix, "offset1"] - C.loc[ix, "offset0"], C.loc[ix, "offset129"] - C.loc[ix, "offset128"]), 3)
res["A_periodicity_rho(D1-D0, D129-D128)"] = per

# P1: per-track change collapses on m = max(v2(o), v2(L))
key = {(int(v), c): i for i, (v, c) in enumerate(zip(M.var_idx, M.condition)) if core[i]}
cells = []
for k in ["v2(L)=0", "v2(L)=1", "v2(L)=2", "v2(L)>=3", "MNV (L=0)"]:
    ix = V.index[V.cls == k].intersection(C.index)
    for o in OFFS[1:]:
        ch = [np.median(np.abs(Z[key[(v, f"offset{o}")]] - Z[key[(v, "offset0")]])) for v in ix]
        vL = 7 if k == "MNV (L=0)" else int(k[-1]) if k != "v2(L)>=3" else 3
        m = max(v2(o), vL)
        cells.append(dict(cls=k, o=o, m=min(m, 7), med=float(np.median(ch)), n=len(ix)))
P1 = pd.DataFrame(cells)
lg = np.log(P1.med)


def r2(groups):
    g = P1.groupby(groups).med.transform(lambda s: np.log(s).mean())
    return float(1 - ((lg - g) ** 2).sum() / ((lg - lg.mean()) ** 2).sum())


res["P1_collapse"] = {"R2_m": round(r2("m"), 3), "R2_offset": round(r2("o"), 3), "R2_class": round(r2("cls"), 3),
                      "median_change_by_m": {int(m): [round(float(g.med.min()), 3), round(float(g.med.max()), 3)]
                                             for m, g in P1.groupby("m")},
                      "cells": P1.round(4).to_dict("records")}

# ---------------------------------------------------------------- B. E10: 128-phase ground truth
e10v = sorted(M[M.exp == "E10"].var_idx.unique())


def e10_matrix(rep, strand="+"):
    exps = ["core", "E10", f"rep{rep}"] if strand == "+" else [f"rc_rep{rep}"]
    m = (M.replicate == rep).to_numpy() & M.var_idx.isin(e10v).to_numpy() & M.condition.str.match(r"^offset\d+$").to_numpy() \
        & M.exp.isin(exps).to_numpy() & (M.strand == strand).to_numpy() & (M.stitch == 1).to_numpy()
    P = M[m].pivot_table(index="var_idx", columns="shift", values="score", aggfunc="first")
    return P[[o for o in range(128)]].dropna()


def energy_table(Dm, cls):
    out = {}
    for k in ["v2(L)=0", "v2(L)=1", "v2(L)=2", "MNV (L=0)"]:
        m = (cls == k).to_numpy(); e = {}; prev = np.zeros(m.sum())
        for J in range(1, 8):
            A = np.stack([Dm[m][:, r::2 ** J].mean(1) for r in range(2 ** J)], 1); vJ = A.var(1)
            e[f"j={J}"] = round(float(np.median(vJ - prev)), 4); prev = vJ
        T = Dm[m].mean(1)
        e["phase_var"] = round(float(np.median((Dm[m] - T[:, None]).var(1))), 4)
        e["truth_var_between_variants"] = round(float(T.var()), 4)
        out[k] = {"n": int(m.sum()), **e}
    return out


E10 = e10_matrix(0)
cls10 = V.loc[E10.index, "cls"]
Dm = E10.to_numpy(); T = Dm.mean(1)
res["B_E10_dyadic_energy_rep0"] = energy_table(Dm, cls10)

# estimator errors vs the 128-phase mean
ind10 = (cls10 != "MNV (L=0)").to_numpy()
v2s = V.loc[E10.index, "v2L"].clip(upper=6).to_numpy()


def est_err(fn, m):
    errs = []
    for b in range(128):
        for i in np.where(m)[0]:
            offs = np.asarray(fn(b, i)) % 128
            errs.append(abs(Dm[i, offs].mean() - T[i]))
    return round(float(np.median(errs)), 3)


est = {}
for nm, mk in {"random": lambda K: (lambda b, i: rng.choice(128, K, replace=False)),
               "consecutive": lambda K: (lambda b, i: b + np.arange(K)),
               "evenly spread": lambda K: (lambda b, i: b + np.arange(K) * (128 // K)),
               "length-adaptive": lambda K: (lambda b, i: b + (2 ** v2s[i]) * np.arange(K))}.items():
    est[nm] = {f"K={K}": est_err(mk(K), ind10) for K in (1, 2, 4, 8, 16, 32)}
res["B_E10_estimator_error_all_indels"] = est
res["B_E10_estimator_error_by_class_consecutive"] = {
    k: {f"K={K}": est_err((lambda K: lambda b, i: b + np.arange(K))(K), (cls10 == k).to_numpy()) for K in (1, 2, 4, 8, 16, 32)}
    for k in ["v2(L)=0", "v2(L)=1", "v2(L)=2", "MNV (L=0)"]}

# ---------------------------------------------------------------- C. E11a: offsets 0..7 on the other indels
O8 = C[[f"offset{o}" for o in range(8)]].dropna()
O8.columns = range(8)
O8 = O8[~O8.index.isin(e10v)]
cls8 = V.loc[O8.index, "cls"]
inv = {}
for k in ["v2(L)=0", "v2(L)=1", "v2(L)=2", "v2(L)>=3", "MNV (L=0)"]:
    w = O8[(cls8 == k).to_numpy()]
    if len(w) < 8:
        continue
    d = {"n": int(len(w))}
    for nm, (g1, g2) in {"K=1: 0 vs 1": ([0], [1]), "J=1: {0,1} vs {2,3}": ([0, 1], [2, 3]),
                         "J=2: {0..3} vs {4..7}": ([0, 1, 2, 3], [4, 5, 6, 7]),
                         "same parity: {0,2} vs {1,3}": ([0, 2], [1, 3])}.items():
        x, y = w[g1].mean(1), w[g2].mean(1)
        d[nm] = {"spearman": round(rho(x, y), 3), "median_abs_diff": round(float(np.median(np.abs(x - y))), 3)}
    inv[k] = d
res["C_E11a_placement_invariance"] = inv
cat = V.loc[O8.index, "category"]
au = {}
for nm, pos in {"Other Pathogenic vs Benign indel": "Other indel", "Frameshift vs Benign indel": "Frameshift indel"}.items():
    m = cat.isin([pos, "Benign indel"]).to_numpy(); y = (cat[m] == pos).to_numpy(); w = O8[m]
    E = {"offset0": w[0], "mean(0,1)": w[[0, 1]].mean(1), "mean(0..3)": w[[0, 1, 2, 3]].mean(1), "mean(0..7)": w.mean(1)}
    d = {"n_pos": int(y.sum()), "n_neg": int((~y).sum())}
    i1, i0 = np.where(y)[0], np.where(~y)[0]
    for en, s in E.items():
        bs = []
        for _ in range(1000):
            ii = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]
            bs.append(auroc(s.abs().to_numpy()[ii], y[ii]) - auroc(E["offset0"].abs().to_numpy()[ii], y[ii]))
        d[en] = {"auroc": round(auroc(s.abs(), y), 3), "gain_CI95": [round(float(np.percentile(bs, 2.5)), 3),
                                                                     round(float(np.percentile(bs, 97.5)), 3)]}
    au[nm] = d
res["C_E11a_auroc_abs_score"] = au

# ---------------------------------------------------------------- D. E12: stitching off
OFF = piv((M.exp == "E12").to_numpy(), by="shift")
st = {}
on8 = E10[list(range(8))]; off8 = OFF.reindex(E10.index)[list(range(8))]
for k in ["v2(L)=0", "v2(L)=1", "v2(L)=2", "MNV (L=0)"]:
    m = (cls10 == k).to_numpy(); x, y = on8[m], off8[m]
    st[f"E10 {k}"] = {"n": int(m.sum()), "SD over 0-7 stitch ON": round(float(np.median(x.std(1))), 3),
                      "SD over 0-7 stitch OFF": round(float(np.median(y.std(1))), 3),
                      "median ratio OFF/ON": round(float(np.median(y.std(1) / x.std(1))), 2),
                      "spearman(mean ON, mean OFF)": round(rho(x.mean(1), y.mean(1)), 3)}
for k in ["v2(L)=0", "v2(L)=1", "v2(L)=2", "MNV (L=0)"]:
    ix = V.index[V.cls == k].intersection(OFF.index).intersection(C.index)
    st[f"all {k}"] = {"n": int(len(ix)),
                      "median |D1-D0| ON": round(float(np.median(np.abs(C.loc[ix, "offset1"] - C.loc[ix, "offset0"]))), 3),
                      "median |D1-D0| OFF": round(float(np.median(np.abs(OFF.loc[ix, 1] - OFF.loc[ix, 0]))), 3),
                      "spearman(D0,D1) ON": round(rho(C.loc[ix, "offset0"], C.loc[ix, "offset1"]), 3),
                      "spearman(D0,D1) OFF": round(rho(OFF.loc[ix, 0], OFF.loc[ix, 1]), 3)}
res["D_E12_stitching_off"] = st

# ---------------------------------------------------------------- E. E13: grid anchoring
G13 = piv((M.exp == "E13").to_numpy()); W13 = piv((M.exp == "E13").to_numpy(), col="win_start")
same = W13.grid_left == W13.grid_right
g = {}
for nm, mk in {"all": same | ~same, "same snapped window": same, "different snapped window": ~same}.items():
    ix = G13.index[mk.reindex(G13.index).to_numpy()]
    if len(ix) < 3:
        continue
    g[nm] = {"n": int(len(ix)), "grid spearman(left,right)": round(rho(G13.loc[ix, "grid_left"], G13.loc[ix, "grid_right"]), 3),
             "grid median|left-right|": round(float(np.median(np.abs(G13.loc[ix, "grid_left"] - G13.loc[ix, "grid_right"]))), 4),
             "centred spearman(left,right)": round(rho(C.loc[ix, "offset0"], C.loc[ix, "right_plus"]), 3),
             "centred median|left-right|": round(float(np.median(np.abs(C.loc[ix, "offset0"] - C.loc[ix, "right_plus"]))), 3)}
res["E_E13_grid_anchored"] = g

# ---------------------------------------------------------------- F. E14 SNV control and floors
bs = V.index[V.category == "Benign SNV"].intersection(C.index)
res["F_E14_benign_snv"] = {f"+{o}": {"median_abs_change": round(float(np.median(np.abs(C.loc[bs, f"offset{o}"] - C.loc[bs, "offset0"]))), 3),
                                    "spearman_vs_0": round(rho(C.loc[bs, "offset0"], C.loc[bs, f"offset{o}"]), 3)}
                           for o in (1, 2, 3, 128)}
FP = piv((M.exp == "fp32").to_numpy())
fp = {}
for o in (0, 1, 128):
    c = f"fp32_offset{o}"
    if c in FP:
        ix = FP.index
        fp[f"+{o}"] = {"median |fp32-bf16|": round(float(np.median(np.abs(FP.loc[ix, c] - C.loc[ix, f"offset{o}"]))), 4)}
if "fp32_offset0" in FP and "fp32_offset1" in FP:
    for k in ["SNV", "v2(L)=0", "v2(L)=1", "v2(L)=2", "MNV (L=0)"]:
        ix = FP.index[V.loc[FP.index, "cls"].eq(k).to_numpy()]
        if len(ix) >= 3:
            fp[f"{k} (n={len(ix)}) median|D1-D0| fp32 vs bf16"] = [
                round(float(np.median(np.abs(FP.loc[ix, "fp32_offset1"] - FP.loc[ix, "fp32_offset0"]))), 3),
                round(float(np.median(np.abs(C.loc[ix, "offset1"] - C.loc[ix, "offset0"]))), 3)]
res["F_fp32_control"] = fp
# cross-job floor: smoke job vs main run, same call ids
si, sl, _ = load(f"{RES}/smoke")
if len(si):
    pos = {c: i for i, c in enumerate(ids)}
    j = [pos[c] for c in si if c in pos]; s_ok = [k for k, c in enumerate(si) if c in pos]
    zs = (sl[s_ok][:, keep] / MAD[keep]).mean(1) / SMAD
    res["F_cross_job_floor"] = {"n": len(j), "median |smoke - main| (MAD units)": round(float(np.median(np.abs(zs - M.score.to_numpy()[j]))), 4),
                                "max": round(float(np.max(np.abs(zs - M.score.to_numpy()[j]))), 4)}

# ---------------------------------------------------------------- G. replicates (E10 x 128 offsets)
rp = {}
mats = {0: E10}
for r in (1, 2, 3):
    X = e10_matrix(r)
    if len(X) == len(E10):
        mats[r] = X.loc[E10.index]
if len(mats) == 4:
    for r, X in mats.items():
        rp[f"rep{r} energy"] = energy_table(X.to_numpy(), cls10)
    ens = sum(X.to_numpy() for X in mats.values()) / 4
    rp["4-replicate ensemble energy"] = energy_table(ens, cls10)
    # are the phase errors shared across replicates?  correlation of (D(o) - mean_o D) between replicate pairs
    dev = {r: X.to_numpy() - X.to_numpy().mean(1, keepdims=True) for r, X in mats.items()}
    cc = {}
    for k in ["v2(L)=0", "v2(L)=1", "v2(L)=2"]:
        m = (cls10 == k).to_numpy()
        cc[k] = round(float(np.median([np.corrcoef(dev[a][i], dev[b][i])[0, 1] for a in range(4) for b in range(a + 1, 4)
                                       for i in np.where(m)[0]])), 3)
    rp["median corr of phase error between replicate pairs"] = cc
    rp["truth agreement between replicates (spearman of 128-phase means, rep0 vs others)"] = {
        f"rep{r}": round(rho(mats[0].mean(1), mats[r].mean(1)), 3) for r in (1, 2, 3)}
res["G_replicates"] = rp


# ---------------------------------------------------------------- H. preprint protocol on E10: 4 replicates x (fwd + rc), stitched
# (Korsakova et al. average coverage over replicates and strands before scoring; we average the per-call scores, which
#  is the same to first order for effects this small)
hp = {}
rcm = {}
for r in range(4):
    X = e10_matrix(r, "-")
    if len(X) == len(E10):
        rcm[r] = X.loc[E10.index]
if len(rcm) == 4 and len(mats) == 4:
    hp["rc rep0 energy"] = energy_table(rcm[0].to_numpy(), cls10)
    fr = {k: round(float(np.median([np.corrcoef(mats[0].to_numpy()[i] - mats[0].to_numpy()[i].mean(), rcm[0].to_numpy()[i] - rcm[0].to_numpy()[i].mean())[0, 1]
                                    for i in np.where((cls10 == k).to_numpy())[0]])), 3) for k in ["v2(L)=0", "v2(L)=1", "v2(L)=2"]}
    hp["median corr of phase error, fwd vs rc (rep0)"] = fr
    P = (sum(X.to_numpy() for X in mats.values()) + sum(X.to_numpy() for X in rcm.values())) / 8
    hp["protocol (4 rep x fwd/rc) energy"] = energy_table(P, cls10)
    TP = P.mean(1); ind = ind10
    hp["protocol: single-placement error vs own 128-phase mean, all indels (median |P(o) - mean|)"] = round(float(np.median(np.abs(P[ind] - TP[ind, None]))), 3)
    hp["protocol: spearman P(0) vs P(1), indels"] = round(rho(P[ind, 0], P[ind, 1]), 3)
    hp["protocol: spearman P(0) vs P(64), indels"] = round(rho(P[ind, 0], P[ind, 64]), 3)
    Dsave = Dm
    Dm = P; T = TP
    hp["protocol + length-adaptive K-offset error (all indels)"] = {f"K={K}": est_err((lambda K: lambda b, i: b + (2 ** v2s[i]) * np.arange(K))(K), ind10) for K in (1, 2, 4, 8, 16)}
    Dm = Dsave; T = Dm.mean(1)
    # does the protocol's 128-phase mean agree with rep0-forward's 128-phase mean?
    hp["spearman(128-phase mean protocol, 128-phase mean rep0 fwd), indels"] = round(rho(TP[ind], mats[0].to_numpy()[ind].mean(1)), 3)
    np.savez_compressed(f"{OUT}/e10_rc_matrices.npz", var_idx=E10.index.to_numpy(), **{f"rc{r}": X.to_numpy() for r, X in rcm.items()})
res["H_preprint_protocol_E10"] = hp

json.dump(res, open(f"{OUT}/borzoi_phase.json", "w"), indent=1)
np.savez_compressed(f"{OUT}/e10_matrices.npz", var_idx=E10.index.to_numpy(), **{f"rep{r}": X.to_numpy() for r, X in mats.items()})
M[["var_idx", "exp", "condition", "shift", "strand", "stitch", "dtype", "replicate", "win_start", "score"]].to_csv(
    f"{OUT}/borzoi_scores.tsv.gz", sep="\t")
print(json.dumps({k: v for k, v in res.items() if k != "P1_collapse"}, indent=1))
print(json.dumps({k: v for k, v in res["P1_collapse"].items() if k != "cells"}, indent=1))
