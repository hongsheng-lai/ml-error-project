#!/usr/bin/env python3
"""Score a variant-effect predictor on the indel length-change x window-offset benchmark.

Input: a TSV with columns call_id, score (one scalar per row of data/calls.tsv; rows you did not score may be
missing). Any signed scalar works, e.g. a predicted expression log-fold change of BRCA1.

  python evaluate.py --pred alphagenome1_local/predictions_rna.tsv --normalize none   # reproduces reference_metrics.json
  python evaluate.py --pred my_model.tsv                                       # scores divided by their MAD

Reports, for every offset tau, the agreement of the prediction at offset tau with offset 0 (Spearman, sign
agreement), the median |change| by |indel length change| x offset, the 128-bp periodicity check, strand
(reverse complement) and representation (left- vs right-aligned indel) invariance. Writes JSON with --json.
A model that is invariant to these nuisance changes scores Spearman 1 and |change| 0 everywhere.
Needs only numpy and pandas.
"""
import argparse, json, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LEN_BINS = [("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4", 4, 4), ("5+", 5, 10**9)]


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); ok = np.isfinite(a) & np.isfinite(b)
    return float(pd.Series(a[ok]).rank().corr(pd.Series(b[ok]).rank())) if ok.sum() >= 3 else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, help="TSV with call_id, score")
    ap.add_argument("--normalize", choices=["mad", "none"], default="mad",
                    help="mad: divide scores by the MAD of offset-0 scores of the Pathogenic core variants (default)")
    ap.add_argument("--min-n", type=int, default=5, help="smallest group reported")
    ap.add_argument("--json", help="write all metrics here")
    a = ap.parse_args()

    C = pd.read_csv(f"{HERE}/data/calls.tsv", sep="\t")
    V = pd.read_csv(f"{HERE}/data/variants.tsv", sep="\t").set_index("var_idx")
    P = pd.read_csv(a.pred, sep="\t")[["call_id", "score"]]
    C = C.merge(P, on="call_id", how="left")
    print(f"{C.score.notna().sum()} / {len(C)} benchmark calls have a prediction")
    W = C.pivot_table(index="var_idx", columns="condition", values="score", aggfunc="first")
    W = W.join(V[["category", "label", "abs_len_change", "is_indel"]], how="left")
    if a.normalize == "mad":
        x = W.loc[V.loc[W.index, "set"].eq("pathogenic_core_1589").to_numpy(), "offset0"].dropna()
        mad = float(np.median(np.abs(x - np.median(x))) * 1.4826)
        assert mad > 0, "offset-0 scores have zero MAD"
        for c in [c for c in W.columns if c.startswith("offset") or c in ("rc", "right_plus", "right_rc")]:
            W[c] = W[c] / mad
    offsets = sorted([c for c in W.columns if c.startswith("offset") and c != "offset0"], key=lambda c: int(c[6:]))

    classes = {
        "Frameshift indel, 1 bp": (W.category == "Frameshift indel") & (W.abs_len_change == 1),
        "Benign indel, 1 bp": (W.category == "Benign indel") & (W.abs_len_change == 1),
        "Frameshift indel": W.category == "Frameshift indel",
        "Other Pathogenic indel": W.category == "Other indel",
        "Benign indel": W.category == "Benign indel",
        "Pathogenic SNV": (W.label == "Pathogenic") & ~W.is_indel,
        "Benign SNV": W.category == "Benign SNV",
    }
    res = {"normalize": a.normalize, "n_scored": int(C.score.notna().sum()), "n_calls": int(len(C))}

    # 1. offset agreement with offset 0 (the parity rule)
    t = {}
    for lab, m in classes.items():
        d = {}
        for o in offsets:
            q = m & W.offset0.notna() & W[o].notna()
            if q.sum() < a.min_n: continue
            x0, x1 = W.offset0[q], W[o][q]
            d[f"+{o[6:]}"] = {"n": int(q.sum()), "spearman": round(spearman(x0, x1), 3),
                              "sign_agree": round(float(np.mean(np.sign(x0) == np.sign(x1))), 3),
                              "median_abs_change": round(float(np.median(np.abs(x1 - x0))), 3)}
        t[lab] = d
    res["offset_agreement"] = t

    # 2. |length change| x offset: median |score(offset) - score(offset 0)|
    lp = {}
    for lab, m in [("Pathogenic indel", (W.label == "Pathogenic") & W.is_indel), ("Benign indel", W.category == "Benign indel"),
                   ("Pathogenic SNV", (W.label == "Pathogenic") & ~W.is_indel), ("Benign SNV", W.category == "Benign SNV")]:
        d = {}
        for nm, lo, hi in LEN_BINS:
            mm = m & (W.abs_len_change >= lo) & (W.abs_len_change <= hi)
            if mm.sum() < a.min_n: continue
            d[nm] = {"n": int(mm.sum())}
            for o in offsets:
                q = mm & W.offset0.notna() & W[o].notna()
                if q.sum() >= a.min_n:
                    d[nm][f"+{o[6:]}"] = round(float(np.median(np.abs(W[o][q] - W.offset0[q]))), 3)
        lp[lab] = d
    res["len_x_offset_median_abs_change"] = lp

    # 3. 128-bp periodicity: offset +129 should equal offset +1 if the model is periodic in its 128-bp grid
    ind = W.is_indel.astype(bool)
    if {"offset1", "offset129"} <= set(W.columns):
        q = ind & W.offset1.notna() & W.offset129.notna()
        res["periodicity_indel_spearman_+1_vs_+129"] = {"n": int(q.sum()), "spearman": round(spearman(W.offset1[q], W.offset129[q]), 3)}

    # 4. strand: offset 0 on + vs the reverse-complemented window
    if "rc" in W:
        res["reverse_strand"] = {lab: {"n": int((m & W.rc.notna() & W.offset0.notna()).sum()),
                                       "spearman": round(spearman(W.offset0[m], W.rc[m]), 3)}
                                 for lab, m in classes.items() if (m & W.rc.notna()).sum() >= a.min_n}

    # 5. representation: the same indel written left-aligned (VCF) vs right-aligned
    R = C[C.condition == "right_plus"][["var_idx", "pos", "score"]].rename(columns={"pos": "pos_right", "score": "right"})
    if len(R):
        R = R.merge(C[C.condition == "offset0"][["var_idx", "pos", "score"]], on="var_idx").dropna()
        R["k"] = R.pos_right - R.pos
        rep = {"n": int(len(R)), "spearman_left_vs_right": round(spearman(R.score, R.right), 3),
               "sign_agree": round(float(np.mean(np.sign(R.score) == np.sign(R.right))), 3),
               "by_k_parity": {p: {"n": int(m.sum()), "spearman": round(spearman(R.score[m], R.right[m]), 3)}
                               for p, m in [("odd k", R.k % 2 == 1), ("even k", R.k % 2 == 0)] if m.sum() >= a.min_n}}
        # right-aligned = left-aligned window moved by k: compare with the left form at offset +k (same window)
        dec = {}
        for kk in sorted(set(R.k)):
            col = f"offset{kk}"
            if col not in W: continue
            m = (R.k == kk).to_numpy()
            left_k = W[col].reindex(R.var_idx[m]).to_numpy(); ok = np.isfinite(left_k)
            if ok.sum() >= a.min_n:
                dec[f"k={kk}"] = {"n": int(ok.sum()), "spearman_left_offset0_vs_right": round(spearman(R.score[m][ok], R.right[m][ok]), 3),
                                  "spearman_left_offsetk_vs_right": round(spearman(left_k[ok], R.right[m][ok]), 3)}
        rep["same_window_check"] = dec
        res["representation"] = rep

    # ---- print
    print(f"\n[1] Spearman with offset 0 (normalize={a.normalize})")
    cols = sorted({k for d in t.values() for k in d}, key=lambda s: int(s[1:]))
    print(f"{'class':26s}" + "".join(f"{c:>9s}" for c in cols))
    for lab, d in t.items():
        print(f"{lab:26s}" + "".join(f"{d[c]['spearman']:9.3f}" if c in d else f"{'':9s}" for c in cols))
    print("\n[2] median |change| vs offset 0, by |length change|")
    for lab, d in lp.items():
        print(f"  {lab}")
        for nm, e in d.items():
            print(f"    |dlen|={nm:3s} n={e['n']:4d} " + " ".join(f"{k}:{v:.3f}" for k, v in e.items() if k != "n"))
    for k in ("periodicity_indel_spearman_+1_vs_+129", "reverse_strand", "representation"):
        if k in res:
            print(f"\n[{k}]\n" + json.dumps(res[k], indent=1))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
