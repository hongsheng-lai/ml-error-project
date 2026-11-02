#!/usr/bin/env python3
"""Re-score a subset of the manifest keeping the full 371-track BRCA1 RNA-seq vector.

`run_api.py` collapses each call to one scalar (the mean over tracks of raw/MAD), which is all
`evaluate.py` and figures 1-2 need. Figure 3 needs more: its bars are the benchmark's
`change(Ra, Rb) = median over tracks of |Rb - Ra| / MAD` (`scripts/run/ag_data.py:144`), a
*pairwise* distance between two calls' track vectors. The shipped `summary.tsv.gz` only stores
each call's change against its own baseline, and the per-track matrix it was computed from is
the ~530 MB array that is explicitly not in git -- so the "stitching only" bar cannot be
recovered from the export for either arm. It can be recomputed from the API, which is what
this script is for.

Scope: the calls the representation figure touches -- offset0 / offset{k} / right_plus for the
691 indels that have a right-aligned form, plus offset128 as the floor control. ~3.1k calls,
~10 min at 8 workers.

  python run_tracks.py                      # -> results/tracks_api.npz
  python run_tracks.py --limit 50           # smoke test

Output is an .npz with `call_id` (int, n) and `X` (float32, n x 371, the published track order
from ../alphagenome/rna_seq_brca1_tracks.npz). Resumable: an existing output is loaded and
only the missing call_ids are fetched.
"""
import argparse, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import ag_api

HERE = os.path.dirname(os.path.abspath(__file__))
CONDITIONS = ["offset0", "offset1", "offset4", "offset128", "right_plus"]


def subset(C: pd.DataFrame) -> pd.DataFrame:
    """The calls figure 3 reads: every condition above, for indels that have a right form."""
    have_right = set(C.loc[C.condition == "right_plus", "var_idx"])
    return C[C.var_idx.isin(have_right) & C.condition.isin(CONDITIONS)].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=f"{HERE}/results/tracks_api.npz")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="score only the first N missing calls")
    a = ap.parse_args()

    todo = subset(ag_api.load_calls())
    done: dict[int, np.ndarray] = {}
    if os.path.exists(a.out):
        z = np.load(a.out)
        done = {int(c): x for c, x in zip(z["call_id"], z["X"])}
        print(f"resuming: {len(done)} calls already in {os.path.basename(a.out)}")
    todo = todo[~todo.call_id.isin(done)]
    if a.limit:
        todo = todo.head(a.limit)
    print(f"{len(todo)} calls to score, {a.workers} workers")
    if not len(todo):
        return

    lock, t0, n_err = threading.Lock(), time.time(), 0

    def one(r):
        nonlocal n_err
        try:
            # strand is always '+' here; right_plus and the offsets are forward-strand calls
            x = ag_api.raw_tracks(r.pos, r.ref, r.alt, r.seq_len, r["shift"], r.strand,
                                  win_start=r.win_start, win_end=r.win_end)
        except Exception as e:                                    # noqa: BLE001
            with lock:
                n_err += 1
                print(f"  ERROR call_id={r.call_id}: {type(e).__name__}: {e}", file=sys.stderr)
            x = np.full(len(ag_api.TRACKS), np.nan)
        return int(r.call_id), x.astype(np.float32)

    rows = [r for _, r in todo.iterrows()]
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (cid, x) in enumerate(ex.map(one, rows), 1):
            done[cid] = x
            if i % 250 == 0 or i == len(rows):
                rate = i / (time.time() - t0)
                print(f"  {i}/{len(rows)}  {rate:.1f} calls/s  "
                      f"ETA {(len(rows) - i) / rate / 60:5.1f} min  errors {n_err}", flush=True)

    cid = np.array(sorted(done), dtype=np.int64)
    np.savez_compressed(a.out, call_id=cid, X=np.stack([done[c] for c in cid]),
                        track=np.array(ag_api.TRACKS, dtype=object))
    print(f"\ndone: {len(cid)} calls, {n_err} errors -> {os.path.relpath(a.out, HERE)}")


if __name__ == "__main__":
    main()
