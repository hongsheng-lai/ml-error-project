#!/usr/bin/env python3
"""Score every row of data/calls_gpn_star_512bp.tsv with GPN-Star. Resumable.

  python run_shifts.py --msa-path /data/multiz100way/100/all.zarr \
      --n-species 100 --device cuda --out output/scores_gpn_star_512bp.tsv

Appends to --out as it goes and skips call_ids already present, so an interrupted
run resumes by re-issuing the same command. A REF mismatch or an out-of-window
offset is recorded as NaN with the reason in --errors rather than killing the run,
because one bad variant should not cost you the other 905.
"""

import argparse
import os
import time
import pandas as pd
from gpn_star_scorer import GPNStarScorer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", default="data/calls_gpn_star_512bp.tsv")
    ap.add_argument("--model-path", default="songlab/gpn-star-hg38-v100-200m")
    ap.add_argument("--msa-path", required=True)
    ap.add_argument("--n-species", type=int, default=100)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="output/scores_gpn_star_512bp.tsv")
    ap.add_argument("--errors", default="output/errors_gpn_star_512bp.tsv")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N todo rows")
    a = ap.parse_args()

    C = pd.read_csv(a.calls, sep="\t")
    window_sizes = C.window_size.unique()
    if len(window_sizes) != 1:
        raise SystemExit(f"mixed window sizes in {a.calls}: {window_sizes}")
    window_size = int(window_sizes[0])

    done = set()
    if os.path.exists(a.out):
        done = set(pd.read_csv(a.out, sep="\t").call_id)
    todo = C[~C.call_id.isin(done)]
    if a.limit:
        todo = todo.head(a.limit)
    print(f"{len(C)} calls, {len(done)} done, {len(todo)} to do (window_size {window_size})")
    if todo.empty:
        return

    s = GPNStarScorer(a.model_path, a.msa_path, a.n_species, window_size, a.device)

    for path in (a.out, a.errors):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    new = not os.path.exists(a.out)
    fh = open(a.out, "a")
    if new:
        fh.write("call_id\tscore\n")
    ef = open(a.errors, "a")
    t0, n_err = time.time(), 0
    for k, r in enumerate(todo.itertuples()):
        try:
            score = s.score(r.chrom, int(r.pos), r.ref, r.alt, shift=int(r.shift), strand=r.strand)
        except Exception as exc:
            score, n_err = float("nan"), n_err + 1
            ef.write(f"{r.call_id}\t{r.var_idx}\t{r.condition}\t{type(exc).__name__}\t{exc}\n")
            ef.flush()
        fh.write(f"{r.call_id}\t{score:.6f}\n")
        if k % 200 == 0:
            fh.flush()
            el = time.time() - t0
            rate = (k + 1) / el
            print(f"  {k+1}/{len(todo)}  {rate:.1f} calls/s  "
                  f"ETA {(len(todo)-k-1)/rate/60:.1f} min  errors {n_err}", flush=True)
    fh.close(); ef.close()
    print(f"done in {(time.time()-t0)/60:.1f} min, {n_err} errors -> {a.out}")


if __name__ == "__main__":
    main()
