#!/usr/bin/env python3
"""Pre-registered analysis of benchmark 02 for one model's scores (fixed before any score was seen).

  python scripts/03_analyze.py --model alphagenome  --scores alphagenome1_api/output/scores_alphagenome1_api.tsv \
                               --out results/metrics_alphagenome1_api.json
  python scripts/03_analyze.py --model alphagenome2 --scores alphagenome2_api/output/scores_alphagenome2.tsv
  python scripts/03_analyze.py --model gpn_star     --scores gpn_star/output/scores_gpn_star.tsv

--scores: call_id, score (one scalar per call).

Units: eps = s(F|B) - s(F|0), divided by the MAD of the focal_alone scores of the Pathogenic-core focal variants.
Material movement: |eps| > TAU = 0.1 MAD. Model-null background: |s(B alone)| <= TAU_NULL = 0.25 MAD.

- Spurious sensitivity (N1-N3), per tier x band / haplotype / dose: median and 95th-percentile |eps|, fraction above
  TAU, Spearman of s(F|B) vs s(F|0), sign flips; repeated on model-null backgrounds only.
- Plausible interaction (P1, P2): P1, AUROC of |eps| separating expected-interact from expected-null pairs (RNA label
  for AlphaGenome, protein label for GPN-Star), and the share of stop_lost pairs whose eps is opposite in sign to
  s(F), read against the same share for stop_kept (eps leans against s(F|0) by regression to the mean alone; this
  control was fixed after a synthetic-score test, before any real score). P2, median masking fraction eps / (-s(F)).
- Signal to spurious: median |eps| of expected-interact pairs / median |eps| of null pairs, both within 255 bp
  (NEAR_BANDS), and the AUROC between them.
- L1: descriptive, the combination score s(F|B) + s(B) beside the clinical class of the MNV.

For GPN-Star, pairs with no background inside its window were not run; their input equals the baseline, so eps = 0
exactly (counted as `structural_zero`).
"""
import argparse, json, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAU, TAU_NULL = 0.1, 0.25
NEAR_BANDS = {"b1", "b2", "b3", "win255", "codon", "near"}

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["gpn_star", "alphagenome", "alphagenome2"], required=True)
ap.add_argument("--scores", required=True)
ap.add_argument("--out", default=None)
a = ap.parse_args()
out = a.out or f"{ROOT}/results/metrics_{a.model}.json"

C = pd.read_csv(f"{ROOT}/data/calls.tsv", sep="\t", keep_default_na=False)
P = pd.read_csv(f"{ROOT}/data/pairs.tsv", sep="\t", keep_default_na=False)
F = pd.read_csv(f"{ROOT}/data/focal.tsv", sep="\t", keep_default_na=False)
S = pd.read_csv(a.scores, sep="\t")
C = C.merge(S[["call_id", "score"]], on="call_id", how="left")

s0 = C[C.kind == "focal_alone"].set_index("focal_id").score
sb = C[C.kind == "bg_alone"].set_index("focal_id").score            # keyed by bg_key
core = F[F.set == "pathogenic_core_1589"].focal_id
x = s0.reindex(core).dropna()
MAD = float(np.median(np.abs(x - np.median(x))) * 1.4826)
assert MAD > 0

W = P.merge(C[C.kind == "focal_with_bg"][["pair_id", "score"]], on="pair_id", how="left")
W["s0"] = W.focal_id.map(s0)
W["structural_zero"] = False
if a.model == "gpn_star":
    z = W.n_in_gpn_window == 0
    W.loc[z, "score"], W.loc[z, "structural_zero"] = W.loc[z, "s0"], True
W["eps"] = (W.score - W.s0) / MAD
W["z0"], W["zFB"] = W.s0 / MAD, W.score / MAD
W["max_abs_bg"] = W.bg_keys.map(lambda ks: np.nanmax([abs(sb.get(k, np.nan)) for k in ks.split(";")]) / MAD)
W["model_null"] = W.max_abs_bg <= TAU_NULL
W["near"] = W.band.isin(NEAR_BANDS)
label = "expect_protein" if a.model == "gpn_star" else "expect_rna"


def spearman(u, v):
    ok = np.isfinite(u) & np.isfinite(v)
    if ok.sum() < 5: return float("nan")
    return float(pd.Series(u[ok]).rank().corr(pd.Series(v[ok]).rank()))


def summ(g):
    e = g.eps.to_numpy(); ok = np.isfinite(e)
    if not ok.any(): return dict(n=int(len(g)), n_scored=0)
    ae = np.abs(e[ok])
    flip = (np.sign(g.zFB) != np.sign(g.z0)) & (g.z0.abs() > TAU)
    return dict(n=int(len(g)), n_scored=int(ok.sum()), n_structural_zero=int(g.structural_zero.sum()),
                median_abs_eps=round(float(np.median(ae)), 4), p95_abs_eps=round(float(np.percentile(ae, 95)), 4),
                frac_above_tau=round(float((ae > TAU).mean()), 4),
                spearman_vs_baseline=round(spearman(g.zFB.to_numpy(), g.z0.to_numpy()), 4),
                sign_flips=int(flip.sum()))


def auroc(score, lab):
    score, lab = np.asarray(score), np.asarray(lab, bool)
    ok = np.isfinite(score); score, lab = score[ok], lab[ok]
    if lab.all() or (~lab).all(): return float("nan")
    r = pd.Series(score).rank().to_numpy()
    return float((r[lab].sum() - lab.sum() * (lab.sum() + 1) / 2) / (lab.sum() * (~lab).sum()))


M = dict(model=a.model, mad=MAD, tau=TAU, tau_model_null=TAU_NULL, n_pairs=len(W),
         n_pairs_scored=int(W.eps.notna().sum()))
N = W[W.tier.isin(["N1", "N2", "N3"])]
M["spurious"] = {t: {k: summ(gg) for k, gg in g.groupby(g.band if t == "N1" else g.subtier)} for t, g in N.groupby("tier")}
M["spurious_model_null_only"] = {t: {k: summ(gg) for k, gg in g.groupby(g.band if t == "N1" else g.subtier)}
                                 for t, g in N[N.model_null].groupby("tier")}
M["spurious_by_focal_category_near"] = {k: summ(g) for k, g in
                                        N[N.near].merge(F[["focal_id", "category"]], on="focal_id").groupby("category")}

P1 = W[W.tier == "P1"]
M["P1_same_codon"] = {k: summ(g) for k, g in P1.groupby("subtier")}
M["P1_auroc_abs_eps"] = round(auroc(P1.eps.abs(), P1[label] == "interact"), 4)
sl = P1[P1.subtier == "stop_lost"]
M["P1_stop_lost_frac_eps_opposite_to_baseline"] = round(float((np.sign(sl.eps) == -np.sign(sl.z0)).mean()), 4)
sk = P1[P1.subtier == "stop_kept"]   # control: eps = zFB - z0 leans against z0 by regression to the mean alone
M["P1_stop_kept_frac_eps_opposite_to_baseline_control"] = round(float((np.sign(sk.eps) == -np.sign(sk.z0)).mean()), 4)
P2 = W[W.tier == "P2"]
M["P2_masking"] = {k: dict(summ(g), median_masking_fraction=round(float(np.nanmedian(g.eps / (-g.z0))), 4),
                           frac_masking_over_half=round(float(((g.eps / (-g.z0)) > 0.5).mean()), 4))
                   for k, g in P2.groupby("band")}

near_null = N[N.near].eps.abs()
inter = W[W.near & (W[label] == "interact")].eps.abs()
M["signal_to_spurious_near"] = dict(median_abs_eps_interact=round(float(inter.median()), 4),
                                    median_abs_eps_null=round(float(near_null.median()), 4),
                                    ratio=round(float(inter.median() / near_null.median()), 2)
                                    if near_null.median() > 0 else None,
                                    auroc_interact_vs_null=round(auroc(np.r_[inter, near_null],
                                                                       np.r_[np.ones(len(inter)), np.zeros(len(near_null))]), 4))
L1 = W[W.tier == "L1"].merge(F[["focal_id", "hgvs_c", "label"]], on="focal_id")
L1 = L1.assign(z_bg=L1.bg_keys.map(lambda k: sb.get(k, np.nan) / MAD), z_combo=lambda d: d.zFB + d.z_bg)
M["L1_mnv"] = L1[["focal_id", "hgvs_c", "label", "z0", "z_bg", "zFB", "z_combo", "eps", "note"]].round(4).to_dict("records")

os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(M, open(out, "w"), indent=1, default=float)
W.to_csv(out.replace(".json", "_pairs.tsv"), sep="\t", index=False)

print(f"{a.model}: MAD {MAD:.4f}; {M['n_pairs_scored']}/{len(W)} pairs with eps "
      f"({int(W.structural_zero.sum())} structural zeros)")
print("\nSpurious sensitivity (null tiers):  n  median|eps|  p95|eps|  frac>tau  spearman  flips")
for t, d in M["spurious"].items():
    for k, v in d.items():
        if v.get("n_scored"):
            print(f"  {t} {k:8s} {v['n']:5d} {v['median_abs_eps']:9.4f} {v['p95_abs_eps']:9.4f} "
                  f"{v['frac_above_tau']:8.3f} {v['spearman_vs_baseline']:8.3f} {v['sign_flips']:5d}")
print("\nP1 same codon:", {k: (v["n"], v.get("median_abs_eps")) for k, v in M["P1_same_codon"].items()},
      "AUROC", M["P1_auroc_abs_eps"], "stop_lost eps opposite sign", M["P1_stop_lost_frac_eps_opposite_to_baseline"])
print("P2 masking:", {k: (v["n"], v.get("median_abs_eps"), v["median_masking_fraction"]) for k, v in M["P2_masking"].items()})
print("signal/spurious (near):", M["signal_to_spurious_near"])
