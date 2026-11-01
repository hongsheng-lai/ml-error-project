"""Step 4: the statistical tests, once per experiment, into one tidy stats.csv.

Primary set: variants coded 0..3, excluding the frameshift blind-spot control (v06).
VUS is excluded from every test. Primary test: one-sided Spearman rho with a
permutation p (Monte Carlo, 200,000 permutations, fixed seed).
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (CODE, N_BOOT, RESULTS, SEED_BOOT, auroc, boot, jt_pvalue,
                    perm_pvalue)

COLUMNS = ["experiment", "score", "set", "n", "rho", "rho_ci_lo", "rho_ci_hi",
           "p_rho", "tau_b", "p_tau", "p_jt", "auroc", "auroc_ci_lo",
           "auroc_ci_hi", "p_mw"]


def mw_p(x, y):
    """One-sided Mann-Whitney p for P/LP > B/LB; exact when there are no ties."""
    path, ben = y[x >= 2], y[x <= 1]
    if len(path) == 0 or len(ben) == 0:
        return np.nan
    try:
        return stats.mannwhitneyu(path, ben, alternative="greater",
                                  method="exact").pvalue
    except ValueError:
        return stats.mannwhitneyu(path, ben, alternative="greater").pvalue


def run_tests(experiment, score, set_name, x, y):
    x = np.asarray(x, dtype=int)
    y = np.asarray(y, dtype=float)
    rho = stats.spearmanr(x, y)[0]
    rho_lo, rho_hi = boot(lambda a, b: stats.spearmanr(a, b)[0], x, y)
    tau = stats.kendalltau(x, y, variant="b", alternative="greater")
    auc = auroc(x, y)
    auc_lo, auc_hi = boot(auroc, x, y)
    return {
        "experiment": experiment, "score": score, "set": set_name, "n": len(y),
        "rho": rho, "rho_ci_lo": rho_lo, "rho_ci_hi": rho_hi,
        "p_rho": perm_pvalue(x, y),
        "tau_b": tau.statistic, "p_tau": tau.pvalue,
        "p_jt": jt_pvalue(x, y),
        "auroc": auc, "auroc_ci_lo": auc_lo, "auroc_ci_hi": auc_hi,
        "p_mw": mw_p(x, y),
    }


def delta_auroc(x, y_avi, y_spl, B=N_BOOT, seed=SEED_BOOT):
    """Paired bootstrap for AUROC(AVI) - AUROC(splice) on the same resamples."""
    rng = np.random.default_rng(seed)
    idx_by_class = [np.where(x == c)[0] for c in np.unique(x)]
    out = []
    for _ in range(B):
        idx = np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by_class])
        out.append(auroc(x[idx], y_avi[idx]) - auroc(x[idx], y_spl[idx]))
    out = np.asarray(out, dtype=float)
    lo, hi = np.nanpercentile(out, [2.5, 97.5])
    return auroc(x, y_avi) - auroc(x, y_spl), lo, hi


def main():
    ag = pd.read_csv(os.path.join(RESULTS, "variant_scores.csv"))
    avi = pd.read_csv(os.path.join(RESULTS, "avi_scores.csv"))

    ag["x"] = ag.clinvar_class.map(CODE)          # VUS -> NaN
    ag["is_fs"] = ag.consequence.str.contains("frameshift", case=False)

    rows = []

    # ---- Experiment 1 ------------------------------------------------------
    primary = ag.dropna(subset=["x"])
    p1 = primary[~primary.is_fs]
    rows.append(run_tests("1_alphagenome", "splice_max_q", "primary",
                          p1.x, p1.splice_max_q))

    # sensitivity: frameshift added back
    rows.append(run_tests("1_alphagenome", "splice_max_q", "with_frameshift",
                          primary.x, primary.splice_max_q))

    # sensitivity: alternative scores on the primary set
    for alt in ["ag_rank", "expr_max_lfc", "any_max_q"]:
        rows.append(run_tests("1_alphagenome", alt, "primary", p1.x, p1[alt]))

    # ---- Experiment 2 ------------------------------------------------------
    a = avi.copy()
    a["x"] = a.clinvar_class.map(CODE)
    a["is_fs"] = a.consequence.str.contains("frameshift", case=False)
    a_scored = a.dropna(subset=["x", "avi_phred"])
    p2 = a_scored[~a_scored.is_fs]
    rows.append(run_tests("2_avi", "avi_phred", "primary", p2.x, p2.avi_phred))

    with_fs = a.dropna(subset=["x", "avi_phred"])
    rows.append(run_tests("2_avi", "avi_phred", "with_frameshift",
                          with_fs.x, with_fs.avi_phred))
    rows.append(run_tests("2_avi", "avi_raw", "primary", p2.x, p2.avi_raw))

    # ---- paired delta AUROC on the variants both experiments scored --------
    both = p1.merge(a[["variant_id", "avi_phred"]], on="variant_id").dropna(
        subset=["avi_phred"])
    d, d_lo, d_hi = delta_auroc(both.x.to_numpy(int),
                                both.avi_phred.to_numpy(float),
                                both.splice_max_q.to_numpy(float))
    rows.append({c: np.nan for c in COLUMNS} | {
        "experiment": "2_minus_1", "score": "delta_auroc_avi_minus_splice",
        "set": "primary_paired", "n": len(both),
        "auroc": d, "auroc_ci_lo": d_lo, "auroc_ci_hi": d_hi})

    out = pd.DataFrame(rows)[COLUMNS]
    path = os.path.join(RESULTS, "stats.csv")
    out.to_csv(path, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(out.round(4).to_string(index=False))
    print(f"\nwrote {path}")

    # ---- supplementary comparison reports ---------------------------------
    agree_rho, agree_p = stats.spearmanr(both.splice_max_q, both.avi_phred)
    comp = [{"metric": "spearman_splice_vs_avi", "value": agree_rho,
             "detail": f"two-sided p = {agree_p:.4f}, n = {len(both)}"}]
    fi_cols = [c for c in a.columns if c.startswith("fi_")]
    by_class = (a.dropna(subset=["x", "avi_phred"])
                 .groupby("x")[["fi_MERGED_SPLICING", "fi_ALPHAMISSENSE"]].mean())
    for cls, r in by_class.iterrows():
        comp.append({"metric": "mean_fi_MERGED_SPLICING", "value": r.fi_MERGED_SPLICING,
                     "detail": f"class code {int(cls)}"})
        comp.append({"metric": "mean_fi_ALPHAMISSENSE", "value": r.fi_ALPHAMISSENSE,
                     "detail": f"class code {int(cls)}"})
    pd.DataFrame(comp).to_csv(os.path.join(RESULTS, "comparison.csv"), index=False)
    print(f"\nagreement: Spearman rho(splice_max_q, avi_phred) = {agree_rho:.3f} "
          f"(two-sided p = {agree_p:.4f}, n = {len(both)})")
    print("\nmean feature importance by class code:")
    print(by_class.round(4).to_string())
    print("\ntop_modality per variant:")
    print(a[["variant_id", "hgvs_c", "clinvar_class", "avi_phred",
             "top_modality"]].to_string(index=False))
    print(f"\nn per class (primary set, Experiment 1): "
          f"{p1.x.astype(int).value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main()
