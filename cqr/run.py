#!/usr/bin/env python3
"""Conformalized quantile regression for S2F variant scores under nuisance context shifts (benchmark 01).

  conda activate alphagenome2
  python run.py --pred alphagenome1_local                 # AlphaGenome 1, local-weights predictions
  python run.py --pred alphagenome2_api --alpha 0.1    # any key of data.PREDICTIONS, or a path to (call_id, score)

Workflow, repeated over --seeds region-blocked splits:
  1 table        one row per (variant, shifted call): target y = shifted score; features = baseline score s0,
                 variant features, shift features (data.py)
  2 split        whole --block-bp genomic blocks -> train / calib / test (60/20/20)
  3 quantiles    gradient-boosted quantile regression for alpha/2 and 1-alpha/2 on train
  4 calibrate    Mondrian CQR offset per variant group (substitution = SNV/MNV, frameshift, inframe_indel) on calib
  5 intervals    [q_lo - Q_g, q_hi + Q_g] for test calls
  6 evaluate     coverage and width per group / shift family; baseline: constant-width s0 +/- Q_g
  7 flag         threshold t on s0 from train ClinVar labels (Youden); a call is UNSTABLE if its interval
                 contains t (its pathogenic/benign side could flip under the shift); compared to the real flips

Outputs (output/<pred>/): metrics.json (mean and sd over seeds), per_seed.tsv, intervals_test_seed0.tsv.

--mode variant: ONE interval per variant that must contain the scores of ALL shifts in a fixed panel
(+1, +37, +64, +128, reverse strand; plus right-aligned +/- strand for indels whose description is ambiguous).
Quantile models of the per-variant min / max shifted score from variant features only; calibration units are
variants (exchangeable), E_v = max(q_lo - min_k y_k, max_k y_k - q_hi). Outputs in output/<pred>/variant/.
"""
import argparse, json, os

import numpy as np
import pandas as pd

import cqr as C
import data as D

HERE = os.path.dirname(os.path.abspath(__file__))


def evaluate(T: pd.DataFrame, lo: str, hi: str) -> dict:
    cov = ((T.y >= T[lo]) & (T.y <= T[hi]))
    w = T[hi] - T[lo]
    out = {"coverage": float(cov.mean()), "median_width": float(w.median()), "n": int(len(T))}
    for key in ("group", "shift_family"):
        for g, idx in T.groupby(key).groups.items():
            out[f"coverage[{key}={g}]"] = float(cov.loc[idx].mean())
            out[f"median_width[{key}={g}]"] = float(w.loc[idx].median())
            out[f"n[{key}={g}]"] = int(len(idx))
    return out


def one_seed(S, X, a, seed):
    split = C.block_split(S, a.block_bp, seed=seed)
    tr, ca, te = (split == "train").to_numpy(), (split == "calib").to_numpy(), (split == "test").to_numpy()
    y, g = S.y.to_numpy(), S.group.to_numpy()

    qlo, qhi = C.fit_quantiles(X[tr], y[tr], a.alpha, seed=seed)
    lo_c, hi_c = qlo.predict(X[ca]), qhi.predict(X[ca])
    E = np.maximum(lo_c - y[ca], y[ca] - hi_c)
    Q = C.mondrian_offsets(E, g[ca], a.alpha)
    Qabs = C.mondrian_offsets(np.abs(y[ca] - S.s0.to_numpy()[ca]), g[ca], a.alpha)   # constant-width baseline

    T = S[te].copy()
    q_t = np.array([Q.get(x, np.inf) for x in T.group])
    T["q_lo"], T["q_hi"] = qlo.predict(X[te]), qhi.predict(X[te])
    T["lo"], T["hi"] = T.q_lo - q_t, T.q_hi + q_t
    qa = np.array([Qabs.get(x, np.inf) for x in T.group])
    T["lo_const"], T["hi_const"] = T.s0 - qa, T.s0 + qa

    # 7: ClinVar threshold from TRAIN variants (one baseline score per variant), then the unstable flag
    V = S[tr].drop_duplicates("var_idx")
    t, d, auc = C.threshold_from_labels(V.s0.to_numpy(), V.label.to_numpy())
    T["unstable"] = (T.lo <= t) & (T.hi >= t)
    T["flipped"] = np.sign(T.y - t) != np.sign(T.s0 - t)          # the real flip under this shift

    m = {"seed": seed, "threshold": t, "pathogenic_below": d < 0, "train_auroc_s0": auc,
         "n_train": int(tr.sum()), "n_calib": int(ca.sum()), "n_test": int(te.sum())}
    m |= {f"Q[{k}]": v for k, v in Q.items()}
    m |= {f"cqr_{k}": v for k, v in evaluate(T, "lo", "hi").items()}
    m |= {f"const_{k}": v for k, v in evaluate(T, "lo_const", "hi_const").items()}
    fl, fp = T.unstable, T.flipped
    m |= {"frac_unstable_calls": float(fl.mean()), "frac_flipped_calls": float(fp.mean()),
          "flip_recall": float(fl[fp].mean()) if fp.any() else np.nan,        # real flips that were flagged
          "flip_precision": float(fp[fl].mean()) if fl.any() else np.nan,     # flagged calls that really flipped
          "frac_unstable_variants": float(T.groupby("var_idx").unstable.any().mean())}
    return m, T


def evaluate_variant(T: pd.DataFrame, lo: str, hi: str) -> dict:
    cov = (T.ymin >= T[lo]) & (T.ymax <= T[hi])                  # ALL panel shifts inside the interval
    w = T[hi] - T[lo]
    out = {"coverage": float(cov.mean()), "median_width": float(w.median()), "n": int(len(T))}
    for g, idx in T.groupby("group").groups.items():
        out[f"coverage[group={g}]"] = float(cov.loc[idx].mean())
        out[f"median_width[group={g}]"] = float(w.loc[idx].median())
        out[f"n[group={g}]"] = int(len(idx))
    return out


def one_seed_variant(V, X, a, seed):
    """One interval per variant that must contain s0 and ALL panel shifts (simultaneous coverage, residualized).

    Targets are the shift residuals relative to s0: dmin = min(s0, min_k y_k) - s0 <= 0 and
    dmax = max(s0, max_k y_k) - s0 >= 0. Predicting residuals eliminates tree leaf saturation on extreme tail
    variants and works directly in raw model score units (no MAD required).
    Conformity score per calibration variant E_v = max(dq_lo - dmin, dmax - dq_hi); Mondrian per group.
    """
    split = C.block_split(V, a.block_bp, seed=seed)
    tr, ca, te = (split == "train").to_numpy(), (split == "calib").to_numpy(), (split == "test").to_numpy()
    g, dmin, dmax, s0 = V.group.to_numpy(), V.dmin.to_numpy(), V.dmax.to_numpy(), V.s0.to_numpy()

    mlo = C.fit_quantile(X[tr], dmin[tr], a.alpha / 2, seed=seed)
    mhi = C.fit_quantile(X[tr], dmax[tr], 1 - a.alpha / 2, seed=seed)
    dlo_c = np.minimum(mlo.predict(X[ca]), 0.0)
    dhi_c = np.maximum(mhi.predict(X[ca]), 0.0)
    E = np.maximum(dlo_c - dmin[ca], dmax[ca] - dhi_c)
    Q = C.mondrian_offsets(E, g[ca], a.alpha)
    Eabs = np.maximum(-dmin[ca], dmax[ca])                            # constant-width baseline: s0 +/- Q
    Qabs = C.mondrian_offsets(Eabs, g[ca], a.alpha)

    T = V[te].copy()
    q_t = np.array([Q.get(x, np.inf) for x in T.group])
    T["dq_lo"] = np.minimum(mlo.predict(X[te]), 0.0)
    T["dq_hi"] = np.maximum(mhi.predict(X[te]), 0.0)
    T["q_lo"], T["q_hi"] = T.s0 + T.dq_lo, T.s0 + T.dq_hi
    T["lo"] = np.minimum(T.s0, T.q_lo - q_t)
    T["hi"] = np.maximum(T.s0, T.q_hi + q_t)
    qa = np.array([Qabs.get(x, np.inf) for x in T.group])
    T["lo_const"], T["hi_const"] = T.s0 - qa, T.s0 + qa

    t, d, auc = C.threshold_from_labels(s0[tr], V.label.to_numpy()[tr])
    T["unstable"] = (T.lo <= t) & (T.hi >= t)
    T["flipped"] = (T.ymin < t) & (T.ymax > t)                        # s0 is already inside [ymin, ymax]

    m = {"seed": seed, "threshold": t, "pathogenic_below": d < 0, "train_auroc_s0": auc,
         "n_train": int(tr.sum()), "n_calib": int(ca.sum()), "n_test": int(te.sum())}
    m |= {f"Q[{k}]": v for k, v in Q.items()}
    m |= {f"cqr_{k}": v for k, v in evaluate_variant(T, "lo", "hi").items()}
    m |= {f"const_{k}": v for k, v in evaluate_variant(T, "lo_const", "hi_const").items()}
    fl, fp = T.unstable, T.flipped
    m |= {"frac_unstable_variants": float(fl.mean()), "frac_flipped_variants": float(fp.mean()),
          "flip_recall": float(fl[fp].mean()) if fp.any() else np.nan,
          "flip_precision": float(fp[fl].mean()) if fl.any() else np.nan}
    for grp, idx in T.groupby("group").groups.items():
        m[f"frac_unstable[group={grp}]"] = float(fl.loc[idx].mean())
        m[f"frac_flipped[group={grp}]"] = float(fp.loc[idx].mean())
    return m, T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="alphagenome1_local")
    ap.add_argument("--mode", choices=["shift", "variant"], default="shift",
                    help="shift: one interval per (variant, shift); variant: one interval per variant covering "
                         "all shifts of the fixed panel (data.PANEL, + data.PANEL_INDEL where they exist)")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--block-bp", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()

    S = D.load_benchmark01(a.pred)
    tag = os.path.splitext(os.path.basename(a.pred))[0] if os.sep in a.pred else a.pred
    out = os.path.join(HERE, "output", tag) + ("" if a.mode == "shift" else "/variant")
    os.makedirs(out, exist_ok=True)
    if a.mode == "variant":
        return main_variant(S, a, out)
    X = D.design(S).to_numpy()
    print(f"{len(S)} shifted calls, {S.var_idx.nunique()} variants; groups {S.group.value_counts().to_dict()}")

    rows = []
    for s in range(a.seeds):
        m, T = one_seed(S, X, a, s)
        rows.append(m)
        if s == 0:
            T.to_csv(os.path.join(out, "intervals_test_seed0.tsv"), sep="\t", index=False)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(out, "per_seed.tsv"), sep="\t", index=False)
    num = R.select_dtypes("number").drop(columns="seed")
    summ = dict(pred=a.pred, alpha=a.alpha, target_coverage=1 - a.alpha, block_bp=a.block_bp, seeds=a.seeds,
                mean=num.mean().round(4).to_dict(), sd=num.std().round(4).to_dict())
    json.dump(summ, open(os.path.join(out, "metrics.json"), "w"), indent=1)

    mu, sd = summ["mean"], summ["sd"]
    print(f"\ntarget coverage {1 - a.alpha:.2f}; mean (sd) over {a.seeds} region-blocked splits")
    print(f"{'':28s}{'CQR cov':>14s}{'CQR width':>12s}{'const cov':>14s}{'const width':>12s}")
    keys = [""] + sorted({k.split("coverage")[1] for k in mu if k.startswith("cqr_coverage[")})
    for k in keys:
        c, w = f"cqr_coverage{k}", f"cqr_median_width{k}"
        cc, cw = f"const_coverage{k}", f"const_median_width{k}"
        print(f"{(k or 'all'):28s}{mu[c]:8.3f} ({sd[c]:.3f}){mu[w]:12.3f}{mu[cc]:8.3f} ({sd[cc]:.3f}){mu[cw]:12.3f}")
    print(f"\nthreshold t = {mu['threshold']:.3f} (train AUROC of s0 {mu['train_auroc_s0']:.3f}); "
          f"unstable calls {mu['frac_unstable_calls']:.3f}, unstable variants {mu['frac_unstable_variants']:.3f}; "
          f"real flips {mu['frac_flipped_calls']:.3f}, flagged {mu['flip_recall']:.3f} of them, "
          f"precision {mu['flip_precision']:.3f}")
    print(f"-> {out}/metrics.json")


def main_variant(S, a, out):
    V = D.variant_table(S)
    X = D.design_variant(V).to_numpy()
    print(f"{len(V)} variants with the full panel; groups {V.group.value_counts().to_dict()}; "
          f"shifts per variant {V.n_shifts.value_counts().sort_index().to_dict()}")
    rows = []
    for s in range(a.seeds):
        m, T = one_seed_variant(V, X, a, s)
        rows.append(m)
        if s == 0:
            T.to_csv(os.path.join(out, "intervals_test_seed0.tsv"), sep="\t", index=False)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(out, "per_seed.tsv"), sep="\t", index=False)
    num = R.select_dtypes("number").drop(columns="seed")
    summ = dict(pred=a.pred, mode="variant", residualized=True, panel=D.PANEL, panel_indel=D.PANEL_INDEL,
                features=list(D.design_variant(V.head(1)).columns), alpha=a.alpha,
                target_coverage=1 - a.alpha, block_bp=a.block_bp, seeds=a.seeds,
                mean=num.mean().round(6).to_dict(), sd=num.std().round(6).to_dict())
    json.dump(summ, open(os.path.join(out, "metrics.json"), "w"), indent=1)
    mu, sd = summ["mean"], summ["sd"]
    print(f"\ntarget: s0 + ALL panel shifts inside, {1 - a.alpha:.2f}; mean (sd) over {a.seeds} region-blocked splits")
    print(f"{'':22s}{'CQR cov':>14s}{'CQR width':>12s}{'const cov':>14s}{'const width':>12s}{'unstable':>10s}{'flipped':>9s}")
    for k in [""] + sorted({k.split("coverage")[1] for k in mu if k.startswith("cqr_coverage[")}):
        c, w, cc, cw = f"cqr_coverage{k}", f"cqr_median_width{k}", f"const_coverage{k}", f"const_median_width{k}"
        u = mu.get(f"frac_unstable{k}", mu["frac_unstable_variants"])
        f = mu.get(f"frac_flipped{k}", mu["frac_flipped_variants"])
        print(f"{(k or 'all'):22s}{mu[c]:8.3f} ({sd[c]:.3f}){mu[w]:12.5f}{mu[cc]:8.3f} ({sd[cc]:.3f}){mu[cw]:12.5f}"
              f"{u:10.3f}{f:9.3f}")
    print(f"\nthreshold t = {mu['threshold']:.5f} (train AUROC {mu['train_auroc_s0']:.3f}); real flips flagged "
          f"{mu['flip_recall']:.3f}, precision {mu['flip_precision']:.3f}\n-> {out}/metrics.json")


if __name__ == "__main__":
    main()
