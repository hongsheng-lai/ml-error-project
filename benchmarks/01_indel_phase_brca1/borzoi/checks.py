"""Review checks for the report -> results/analysis/borzoi_checks.json
1. E11a on AlphaGenome's exact subset (indels outside E10 that had offset 4 in runs 1-3, i.e. the benchmark offset4 set)
2. reverse-strand sanity: REF exon coverage (kept tracks) on rc vs offset0, same variants and windows
3. P1 R^2 excluding m = 7 cells
4. length of the figure (d) variant
"""
import glob, json, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D, A = f"{ROOT}/data", f"{ROOT}/results/analysis"
rng = np.random.default_rng(20261112)
out = {}


def rho(a, b):
    a, b = pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))
    return float(a.rank().corr(b.rank()))


def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool); r = pd.Series(s).rank().to_numpy(); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


S = pd.read_csv(f"{A}/borzoi_scores.tsv.gz", sep="\t", index_col=0)
V = pd.read_csv(f"{D}/bench_variants.tsv", sep="\t").set_index("var_idx")
BC = pd.read_csv(f"{D}/bench_calls.tsv", sep="\t")
AG4 = pd.read_csv(f"{D}/ag_run4_calls.tsv", sep="\t")
ag_e11 = set(AG4[AG4.exp == "E11a"].var_idx) & set(BC[BC.condition == "offset4"].var_idx)
C = S[(S.exp == "core") & (S.replicate == 0)].pivot_table(index="var_idx", columns="condition", values="score", aggfunc="first")
O8 = C[[f"offset{o}" for o in range(8)]].dropna(); O8.columns = range(8)
O8 = O8[O8.index.isin(ag_e11)]
cat = V.loc[O8.index, "category"]
au = {}
for nm, pos in {"Other Pathogenic vs Benign indel": "Other indel", "Frameshift vs Benign indel": "Frameshift indel"}.items():
    m = cat.isin([pos, "Benign indel"]).to_numpy(); y = (cat[m] == pos).to_numpy(); w = O8[m]
    E = {"offset0": w[0], "mean(0,1)": w[[0, 1]].mean(1), "mean(0..7)": w.mean(1)}
    d = {"n_pos": int(y.sum()), "n_neg": int((~y).sum())}
    i1, i0 = np.where(y)[0], np.where(~y)[0]
    for en, s in E.items():
        bs = [auroc(s.abs().to_numpy()[ii], y[ii]) - auroc(E["offset0"].abs().to_numpy()[ii], y[ii])
              for ii in (np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))] for _ in range(1000))]
        d[en] = {"auroc": round(auroc(s.abs(), y), 3), "gain_CI95": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]}
    au[nm] = d
odd = O8[V.loc[O8.index, "abs_len_change"].mod(2).eq(1).to_numpy()]
out["E11a_on_AG_subset"] = {"n_variants": int(len(O8)), "auroc": au,
                            "odd L: n": int(len(odd)),
                            "odd L: median|D0-D1|": round(float(np.median(np.abs(odd[0] - odd[1]))), 3),
                            "odd L: spearman D0,D1": round(rho(odd[0], odd[1]), 3),
                            "odd L: median|mean0..3 - mean4..7|": round(float(np.median(np.abs(odd[[0, 1, 2, 3]].mean(1) - odd[[4, 5, 6, 7]].mean(1)))), 3)}

# 2. reverse-strand REF coverage
M = pd.read_csv(f"{D}/manifest_core.tsv", sep="\t").set_index("call_id")
ids, rs = [], []
for f in sorted(glob.glob(f"{ROOT}/results/core/shard_*/part_*.npz")):
    z = np.load(f); ids.append(z["call_id"]); rs.append(z["refsum"])
ids = np.concatenate(ids); RS = pd.DataFrame(np.concatenate(rs), index=ids)
tracks = pd.read_csv(glob.glob(f"{ROOT}/results/core/shard_*/tracks.tsv")[0], sep="\t").identifier.astype(str).to_numpy()
strand = np.array([t[-1] if t[-1] in "+-" else "." for t in tracks])
M = M.loc[ids]
snv = M[(M.var_type == "SNV")]
f0 = snv[snv.condition == "offset0"].reset_index().set_index("var_idx").call_id
r0 = snv[snv.condition == "rc"].reset_index().set_index("var_idx").call_id
ix = f0.index.intersection(r0.index)
rc = {}
for s in ("-", ".", "+"):
    a = RS.loc[f0[ix].to_numpy()].to_numpy()[:, strand == s]; b = RS.loc[r0[ix].to_numpy()].to_numpy()[:, strand == s]
    rc[f"tracks '{s}'"] = {"median REF exon sum fwd": round(float(np.median(a)), 3), "median REF exon sum rc": round(float(np.median(b)), 3),
                           "median per-track log2(rc/fwd)": round(float(np.median(np.log2((b + 1) / (a + 1)))), 3),
                           "spearman across tracks (variant 0)": round(rho(a[0], b[0]), 3)}
out["rc_ref_coverage_SNV_windows"] = {"n_variants": int(len(ix)), **rc}

# 3. P1 without the floor cells
J = json.load(open(f"{A}/borzoi_phase.json"))
P1 = pd.DataFrame(J["P1_collapse"]["cells"]); P1 = P1[P1.m < 7]
lg = np.log(P1.med)


def r2(g):
    gg = P1.groupby(g).med.transform(lambda s: np.log(s).mean())
    return round(float(1 - ((lg - gg) ** 2).sum() / ((lg - lg.mean()) ** 2).sum()), 3)


out["P1_excluding_m7"] = {"n_cells": int(len(P1)), "R2_m": r2("m"), "R2_offset": r2("o"), "R2_class": r2("cls"),
                          "spearman(m, median change)": round(rho(P1.m, P1.med), 3)}
AGT = json.load(open(f"{A}/ag_twoadic_phase.json")) if os.path.exists(f"{A}/ag_twoadic_phase.json") else None
if AGT:
    out["AG_twoadic_keys"] = list(AGT)[:20]
# 4. figure (d) variant
out["fig_d_variant_22"] = V.loc[22, ["var_type", "ref", "alt", "abs_len_change", "category"]].astype(str).to_dict()
json.dump(out, open(f"{A}/borzoi_checks.json", "w"), indent=1)
print(json.dumps(out, indent=1))
