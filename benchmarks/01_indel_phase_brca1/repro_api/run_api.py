#!/usr/bin/env python3
"""Replay benchmark 01's call manifest through the hosted AlphaGenome API.

  python run_api.py --limit 300                  # pilot: measure the rate first
  python run_api.py                              # full 19,541 calls (~70 min at 6 workers)
  python run_api.py                              # re-run to resume after an interruption

Writes `call_id<TAB>score`, the SAME schema as alphagenome/predictions_rna.tsv, so the
project's own evaluator consumes it with no changes:

  python ../evaluate.py --pred results/predictions_rna_api.tsv --normalize none

Resumable: call_ids already present in --out are skipped. A failed call is recorded as
NaN and logged to --errors rather than aborting the run, because one bad call should not
cost the other 19,540. evaluate.py tolerates missing rows.
"""
import argparse
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import ag_api


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/predictions_rna_api.tsv")
    ap.add_argument("--errors", default="results/errors_api.tsv")
    ap.add_argument("--scorer", default="RNA_SEQ", help="any gene-based recommended scorer")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N remaining calls")
    ap.add_argument("--families", default="", help="comma list, e.g. repr,rc")
    a = ap.parse_args()

    C = ag_api.load_calls()
    if a.families:
        C = C[C.family.isin(a.families.split(","))]
    done = set()
    if os.path.exists(a.out):
        done = set(pd.read_csv(a.out, sep="\t").call_id)
    todo = C[~C.call_id.isin(done)]
    if a.limit:
        todo = todo.head(a.limit)
    print(f"{len(C)} calls in scope, {len(done)} already done, {len(todo)} to do")
    print(f"scorer {a.scorer}, {a.workers} workers -> {a.out}")
    if todo.empty:
        return

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    new = not os.path.exists(a.out)
    fh = open(a.out, "a")
    if new:
        fh.write("call_id\tscore\n")
    ef = open(a.errors, "a")
    lock = threading.Lock()
    state = {"n": 0, "err": 0, "t0": time.time()}

    def work(t):
        try:
            s = ag_api.score(t.pos, t.ref, t.alt, t.seq_len, getattr(t, "shift"), t.strand,
                             name=a.scorer, win_start=t.win_start, win_end=t.win_end)
            err = None
        except Exception as exc:                      # noqa: BLE001 - one call must not kill the run
            s, err = float("nan"), f"{type(exc).__name__}: {exc}"
        with lock:
            fh.write(f"{t.call_id}\t{s:.6f}\n")
            if err:
                state["err"] += 1
                ef.write(f"{t.call_id}\t{t.family}\t{t.condition}\t{err}\n")
                ef.flush()
            state["n"] += 1
            n = state["n"]
            if n % 250 == 0 or n == len(todo):
                fh.flush()
                el = time.time() - state["t0"]
                rate = n / el
                print(f"  {n}/{len(todo)}  {rate:.1f} calls/s  "
                      f"ETA {(len(todo)-n)/rate/60:6.1f} min  errors {state['err']}", flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(work, todo.itertuples()))
    fh.close(); ef.close()
    el = time.time() - state["t0"]
    print(f"\ndone: {state['n']} calls in {el/60:.1f} min, {state['err']} errors -> {a.out}")
    if state["err"]:
        print(f"see {a.errors}")


if __name__ == "__main__":
    main()
