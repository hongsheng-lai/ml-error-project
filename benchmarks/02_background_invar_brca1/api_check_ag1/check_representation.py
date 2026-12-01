#!/usr/bin/env python3
"""Does score_variant treat a composite as a plain sequence substitution? (exact, score_variant only)

If the server simply writes ALT over REF in the window and runs the model, then two descriptions of the SAME edited
sequence must give bit-identical scores:
  plain   : the edits as one composite spanning leftmost..rightmost edited base (what ../alphagenome2_api/run.py sends)
  padded  : the same composite extended by `pad` unchanged reference bases on each side
For a single SNV, `plain` is the ordinary SNV call. Any difference means the server does something representation-
dependent (alignment, special multi-base handling), which would break the composite workaround.

  python check_representation.py --n 12
"""
import argparse, json, os
import numpy as np
import pandas as pd

import check_composite as cc
from alphagenome.data import genome


def score(ws, lo, ref, alt):
    a = cc.retry(lambda: cc.client().score_variant(genome.Interval("chr17", ws, ws + cc.L),
                                                   genome.Variant("chr17", lo, ref, alt), [cc.SCORER]))[0]
    r = np.where(a.obs["gene_name"].astype(str).to_numpy() == cc.GENE)[0][0]
    return np.asarray(a.X, np.float64)[r]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--pad", type=int, default=3)
    a = ap.parse_args()
    C = pd.read_csv(os.path.join(cc.ROOT, "data", "calls.tsv"), sep="\t", keep_default_na=False)
    W = C[C.kind == "focal_with_bg"].sample(frac=1, random_state=1).groupby("tier").head(max(1, a.n // 6))
    rows = []
    for r in W.itertuples():
        ws = int(r.pos) - cc.L // 2
        for label, ed in [("F", [(int(r.pos), r.ref, r.alt)]),
                          ("B+F", cc.parse(r.bg_keys) + [(int(r.pos), r.ref, r.alt)])]:
            lo, ref, alt = cc.composite(ed)
            x = score(ws, lo, ref, alt)
            p = a.pad
            pref = cc.SEQ[lo - 1 - p - cc.CTX_START: lo - 1 - cc.CTX_START]
            suf = cc.SEQ[lo - 1 + len(ref) - cc.CTX_START: lo - 1 + len(ref) + p - cc.CTX_START]
            y = score(ws, lo - p, pref + ref + suf, pref + alt + suf)
            rows.append(dict(call_id=int(r.call_id), tier=r.tier, what=label, span=len(ref),
                             identical=bool(np.array_equal(x, y)), max_abs_diff=float(np.nanmax(np.abs(x - y)))))
            print(rows[-1], flush=True)
    D = pd.DataFrame(rows)
    os.makedirs(cc.OUT, exist_ok=True)
    D.to_csv(os.path.join(cc.OUT, "representation_check.tsv"), sep="\t", index=False)
    s = dict(n=len(D), all_identical=bool(D.identical.all()), max_abs_diff=float(D.max_abs_diff.max()),
             max_span=int(D.span.max()))
    json.dump(s, open(os.path.join(cc.OUT, "representation_check_summary.json"), "w"), indent=1)
    print(s)


if __name__ == "__main__":
    main()
