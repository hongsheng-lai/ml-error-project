#!/usr/bin/env python3
"""Preflight for the hosted-API replay. Costs ~2N+2 calls (default N=12).

  python check_setup.py            # ~26 scoring calls
  python check_setup.py -n 40      # tighter agreement estimate

Checks, in order:
  1. the API key resolves and one 1 Mb call returns a BRCA1 row
  2. the hosted model is deterministic (a repeated call is bit-identical)
  3. the window we build matches the manifest's own win_start / win_end, for every
     family and both strands -- this is what guards the use_strand trap
  4. our offset-0 scores agree with the shipped local-weights predictions

Step 4 is EXPECTED to disagree slightly: the hosted service is not the
alphagenome-all-folds checkpoint. Treat ~0.1 median |difference| as normal and read
the correlation, not the residual.
"""
import argparse
import sys

import numpy as np
import pandas as pd

import ag_api

FLOOR_RNA = 0.085234   # alphagenome1_local/scorer_floor.tsv, RNA_SEQ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--n-agree", type=int, default=12)
    a = ap.parse_args()

    C = ag_api.load_calls()
    print(f"[1] manifest: {len(C)} calls, seq_len {sorted(C.seq_len.unique())}, "
          f"families {sorted(C.family.unique())}")
    r = C[(C.family == "baseline") & (C.strand == "+")].iloc[0]
    var, iv = ag_api.build_interval(r.pos, r.ref, r.alt, r.seq_len, r["shift"], r.strand)
    print(f"    probe call_id {r.call_id}: {var}")
    print(f"    interval {iv}  ({iv.end - iv.start:,} bp)")
    s1 = ag_api.score(r.pos, r.ref, r.alt, r.seq_len, r["shift"], r.strand,
                      win_start=r.win_start, win_end=r.win_end)
    print(f"    score = {s1:+.6f}")

    print("[2] determinism: repeating the same call ...")
    s2 = ag_api.score(r.pos, r.ref, r.alt, r.seq_len, r["shift"], r.strand)
    print(f"    repeat = {s2:+.6f}   bit-identical = {s1 == s2}")
    if s1 != s2:
        print("    WARNING: not deterministic; compare.py's residuals will include this noise")

    print("[3] window reconstruction vs the manifest (no API calls) ...")
    bad, checked = 0, 0
    for (fam, strand), g in C.groupby(["family", "strand"]):
        sub = g.sample(min(400, len(g)), random_state=0)
        for t in sub.itertuples():
            _, iv = ag_api.build_interval(t.pos, t.ref, t.alt, t.seq_len,
                                          getattr(t, "shift"), t.strand)
            checked += 1
            if iv.start != t.win_start or iv.end != t.win_end:
                bad += 1
        print(f"    {fam:9s} strand {strand}  n={len(g):<6d} sampled {len(sub):<4d} mismatches {bad}")
    print(f"    total checked {checked}, mismatches {bad}")
    if bad:
        sys.exit("window reconstruction disagrees with the manifest -- do not run the replay")

    print(f"[4] agreement with the shipped local-weights predictions (n={a.n_agree}) ...")
    P = pd.read_csv(f"{ag_api.BENCH}/alphagenome1_local/predictions_rna.tsv", sep="\t")
    base = C[(C.family == "baseline") & (C.strand == "+")].merge(P, on="call_id")
    samp = base.sample(min(a.n_agree, len(base)), random_state=0)
    rows = []
    for t in samp.itertuples():
        h = ag_api.score(t.pos, t.ref, t.alt, t.seq_len, getattr(t, "shift"), t.strand,
                         win_start=t.win_start, win_end=t.win_end)
        rows.append((t.call_id, t.score, h))
    D = pd.DataFrame(rows, columns=["call_id", "local", "hosted"])
    D["diff"] = D.hosted - D.local
    print(D.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    pear = float(np.corrcoef(D.local, D.hosted)[0, 1])
    spear = float(D.local.rank().corr(D.hosted.rank()))
    med = float(D["diff"].abs().median())
    print(f"\n    Pearson {pear:+.4f} | Spearman {spear:+.4f} | median |diff| {med:.4f}"
          f"  (RNA_SEQ floor {FLOOR_RNA:.3f})")
    print("\nsetup OK -- safe to run run_api.py")
    if med > 3 * FLOOR_RNA:
        print("NOTE: median |diff| is well above the floor; check the scorer and MAD alignment")


if __name__ == "__main__":
    main()
