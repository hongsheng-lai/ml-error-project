#!/usr/bin/env python3
"""Compare the hosted-API replay against the shipped local-weights reference.

  python compare.py                       # agreement + headline metric diff
  python compare.py --no-evaluate         # per-call agreement only

Two levels, because they answer different questions:

  PER-CALL   do the two models give the same number for the same input?
             Expect NO: the hosted service is not the alphagenome-all-folds
             checkpoint, and the disagreement is about the size of the RNA_SEQ
             floor (0.085). This is a model-version difference, not an error.

  PER-METRIC do the two models show the same INVARIANCE FAILURES?
             Expect YES. This is what the benchmark actually claims, and it is
             what a replication has to reproduce.

The metric level is produced by the project's own ../evaluate.py, run unchanged on
the API predictions, so the two columns cannot differ because of analysis code.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

import ag_api

FLOOR = 0.085234


def agree(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return dict(n=int(ok.sum()), pearson=np.nan, spearman=np.nan, med_abs=np.nan)
    x, y = a[ok], b[ok]
    return dict(n=int(ok.sum()),
                pearson=float(np.corrcoef(x, y)[0, 1]),
                spearman=float(pd.Series(x).rank().corr(pd.Series(y).rank())),
                med_abs=float(np.median(np.abs(y - x))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="results/predictions_rna_api.tsv")
    ap.add_argument("--json", default="results/metrics_api.json")
    ap.add_argument("--no-evaluate", action="store_true")
    a = ap.parse_args()

    C = ag_api.load_calls()
    L = pd.read_csv(f"{ag_api.BENCH}/alphagenome1_local/predictions_rna.tsv", sep="\t") \
        .rename(columns={"score": "local"})
    H = pd.read_csv(a.api, sep="\t").rename(columns={"score": "hosted"})
    D = C.merge(L, on="call_id", how="left").merge(H, on="call_id", how="inner")
    cov = len(H) / len(C)
    print(f"API predictions: {len(H)} / {len(C)} calls ({cov:.1%} coverage)")
    if cov < 0.999:
        print("  NOTE: partial replay -- metric comparisons below are on this subset only")
    both = D.local.notna() & D.hosted.notna()
    print(f"calls with both local and hosted: {int(both.sum())}\n")

    print("=== PER-CALL agreement (expected to differ ~ the floor) ===")
    g = agree(D.local.to_numpy(), D.hosted.to_numpy())
    print(f"{'subset':22s} {'n':>6s} {'Pearson':>9s} {'Spearman':>9s} {'med|diff|':>10s} {'/floor':>7s}")
    print(f"{'all':22s} {g['n']:>6d} {g['pearson']:>+9.4f} {g['spearman']:>+9.4f} "
          f"{g['med_abs']:>10.4f} {g['med_abs']/FLOOR:>7.1f}x")
    for fam, sub in D.groupby("family"):
        s = agree(sub.local.to_numpy(), sub.hosted.to_numpy())
        print(f"{'  family=' + fam:22s} {s['n']:>6d} {s['pearson']:>+9.4f} {s['spearman']:>+9.4f} "
              f"{s['med_abs']:>10.4f} {s['med_abs']/FLOOR:>7.1f}x")

    if a.no_evaluate:
        return

    print("\n=== PER-METRIC: running the project's own evaluate.py on the API scores ===")
    ev = f"{ag_api.BENCH}/evaluate.py"
    cmd = [sys.executable, ev, "--pred", os.path.abspath(a.api),
           "--normalize", "none", "--json", os.path.abspath(a.json)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:]); print(r.stderr[-2000:])
        sys.exit("evaluate.py failed")
    print(f"  wrote {a.json}")

    ref = json.load(open(f"{ag_api.BENCH}/alphagenome1_local/reference_metrics.json"))
    api = json.load(open(a.json))

    def diff_block(title, getter):
        print(f"\n--- {title} ---")
        print(f"{'key':44s} {'local':>8s} {'hosted':>8s} {'delta':>8s}")
        for key, lv, hv in getter(ref, api):
            if lv is None or hv is None:
                print(f"{key:44s} {str(lv):>8s} {str(hv):>8s} {'-':>8s}")
            else:
                print(f"{key:44s} {lv:>+8.3f} {hv:>+8.3f} {hv - lv:>+8.3f}")

    def offsets(ref, api):
        out = []
        for cls, taus in ref.get("offset_agreement", {}).items():
            for tau, d in taus.items():
                h = api.get("offset_agreement", {}).get(cls, {}).get(tau)
                out.append((f"{cls} @ {tau}", d.get("spearman"),
                            h.get("spearman") if h else None))
        return out

    def strand(ref, api):
        return [(cls, d.get("spearman"),
                 (api.get("reverse_strand", {}).get(cls) or {}).get("spearman"))
                for cls, d in ref.get("reverse_strand", {}).items()]

    def repr_(ref, api):
        rr, ra = ref.get("representation", {}), api.get("representation", {})
        out = [("spearman_left_vs_right", rr.get("spearman_left_vs_right"),
                ra.get("spearman_left_vs_right"))]
        for p in ("odd k", "even k"):
            out.append((f"parity {p}",
                        (rr.get("by_k_parity", {}).get(p) or {}).get("spearman"),
                        (ra.get("by_k_parity", {}).get(p) or {}).get("spearman")))
        for k in rr.get("same_window_check", {}):
            for f in ("spearman_left_offset0_vs_right", "spearman_left_offsetk_vs_right"):
                out.append((f"{k} {f.replace('spearman_', '')}",
                            rr["same_window_check"][k].get(f),
                            (ra.get("same_window_check", {}).get(k) or {}).get(f)))
        return out

    diff_block("axis 1: offset agreement (Spearman vs offset 0)", offsets)
    diff_block("axis 2: reverse strand (Spearman vs forward)", strand)
    diff_block("axis 3: representation (left- vs right-aligned)", repr_)
    print("\nRead the DELTA column: small deltas mean the invariance failures replicate.")


if __name__ == "__main__":
    main()
