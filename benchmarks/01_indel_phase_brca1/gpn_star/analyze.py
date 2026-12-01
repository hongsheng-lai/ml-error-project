#!/usr/bin/env python3
"""Turn output/scores_gpn_star_512bp.tsv into the same statistics the AlphaGenome arm reports.

  python analyze.py --scores output/scores_gpn_star_512bp.tsv --json metrics_gpn_star.json

Reports, per variant category:
  axis 1  Spearman / sign agreement / median |change| of offset tau vs offset 0
  axis 2  Spearman of reverse strand vs forward strand
and the CLI-equivalence check (cli_avg should equal mean of the two orientations).

Scores are divided by the MAD of the offset-0 scores, matching
`evaluate.py --normalize mad` in the parent benchmark, so "median |change| = 1"
means a shift moved the prediction by one typical variant's worth of signal.
A perfectly invariant model scores Spearman 1 and median |change| 0 everywhere.

GPN-Star inference is deterministic fp32, so unlike the AlphaGenome arm there is
no GPU-noise floor to subtract; 0 really is 0.
"""
import argparse
import json

import numpy as np
import pandas as pd


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    return float(pd.Series(a[ok]).rank().corr(pd.Series(b[ok]).rank()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", default="data/calls_gpn_star_512bp.tsv")
    ap.add_argument("--panel", default="data/panel_gpn_star.tsv")
    ap.add_argument("--scores", default="output/scores_gpn_star_512bp.tsv")
    ap.add_argument("--normalize", choices=["mad", "none"], default="mad")
    ap.add_argument("--min-n", type=int, default=5)
    ap.add_argument("--json")
    a = ap.parse_args()

    C = pd.read_csv(a.calls, sep="\t").merge(
        pd.read_csv(a.scores, sep="\t")[["call_id", "score"]], on="call_id", how="left")
    P = pd.read_csv(a.panel, sep="\t").set_index("var_idx")
    print(f"{C.score.notna().sum()} / {len(C)} calls scored")

    W = C.pivot_table(index="var_idx", columns="condition", values="score", aggfunc="first")
    W = W.join(P[["category", "label"]], how="left")
    if "offset0" not in W:
        raise SystemExit("no offset0 scores -- nothing to compare against")

    if a.normalize == "mad":
        x = W.offset0.dropna()
        mad = float(np.median(np.abs(x - np.median(x))) * 1.4826)
        if mad <= 0:
            raise SystemExit("offset-0 scores have zero MAD")
        print(f"normalizing by offset-0 MAD = {mad:.4f}")
        for c in [c for c in W.columns if c.startswith("offset") or c in ("rc", "cli_avg")]:
            W[c] = W[c] / mad

    offsets = sorted([c for c in W.columns if c.startswith("offset") and c != "offset0"],
                     key=lambda c: int(c[6:]))
    cats = ["Nonsense SNV", "Splice SNV", "Missense SNV", "Other SNV", "Benign SNV", "Pathogenic SNV"]
    # "Pathogenic SNV" pools every Pathogenic SNV, the same class as ../evaluate.py reports for AlphaGenome
    mask = {c: (W.label == "Pathogenic") if c == "Pathogenic SNV" else (W.category == c) for c in cats}
    res = {"normalize": a.normalize, "n_scored": int(C.score.notna().sum()), "n_calls": int(len(C))}

    # ---- axis 1: window offset
    print("\n=== axis 1: window offset vs offset 0 (Spearman / sign agree / median |change|) ===")
    hdr = f"{'category':16s}" + "".join(f"{o[6:]:>20s}" for o in offsets)
    print(hdr)
    agree = {}
    for cat in cats:
        m = mask[cat]
        row, cells = {}, ""
        for o in offsets:
            q = m & W.offset0.notna() & W[o].notna()
            if q.sum() < a.min_n:
                cells += f"{'-':>20s}"; continue
            x0, x1 = W.offset0[q], W[o][q]
            d = {"n": int(q.sum()), "spearman": round(spearman(x0, x1), 3),
                 "sign_agree": round(float(np.mean(np.sign(x0) == np.sign(x1))), 3),
                 "median_abs_change": round(float(np.median(np.abs(x1 - x0))), 3)}
            row[f"+{o[6:]}"] = d
            cells += f"{d['spearman']:>8.3f}{d['sign_agree']:>6.2f}{d['median_abs_change']:>6.2f}"
        agree[cat] = row
        print(f"{cat:16s}{cells}")
    res["offset_agreement"] = agree

    # ---- axis 2: reverse strand
    if "rc" in W:
        print("\n=== axis 2: reverse strand vs forward ===")
        rc = {}
        for cat in cats:
            q = mask[cat] & W.offset0.notna() & W.rc.notna()
            if q.sum() < a.min_n:
                continue
            d = {"n": int(q.sum()), "spearman": round(spearman(W.offset0[q], W.rc[q]), 3),
                 "median_abs_change": round(float(np.median(np.abs(W.rc[q] - W.offset0[q]))), 3)}
            rc[cat] = d
            print(f"  {cat:16s} n={d['n']:<5d} spearman {d['spearman']:+.3f}   "
                  f"median |change| {d['median_abs_change']:.3f}")
        res["reverse_strand"] = rc

    # ---- the CLI-equivalence check
    if "cli_avg" in W and "rc" in W:
        q = W.offset0.notna() & W.rc.notna() & W.cli_avg.notna()
        resid = float(np.nanmax(np.abs(W.cli_avg[q] - (W.offset0[q] + W.rc[q]) / 2)))
        res["cli_avg_matches_mean_of_orientations"] = {"n": int(q.sum()), "max_abs_residual": resid}
        print(f"\ncli_avg == mean(fwd, rc): max residual {resid:.2e} over n={int(q.sum())}")
        print("  (this is why the published score cannot show axis 2 -- it averages it away)")

    # ---- axis 3
    res["representation"] = {
        "testable": False,
        "reason": "all 691 left/right-aligned pairs in the parent benchmark are indels "
                  "(425 DEL, 266 INS); GPN-Star VEP accepts biallelic SNVs only.",
    }
    print("\n=== axis 3: representation (left- vs right-aligned indel) ===")
    print("  NOT TESTABLE -- all 691 pairs are indels; GPN-Star scores SNVs only.")

    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
