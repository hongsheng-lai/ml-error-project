#!/usr/bin/env python3
"""Score benchmark 02 calls with GPN-Star (512-bp window, forward strand). Resumable.

Scored: every focal_alone and bg_alone call, and every focal_with_bg call with >= 1 background inside the
window. focal_with_bg calls whose backgrounds all lie outside the window are NOT run: their input is
bit-identical to the focal_alone call, so eps = 0 exactly (analysis marks them `structural_zero`).
"""
import argparse, os, time
import pandas as pd
from background_scorer import BackgroundScorer

ap = argparse.ArgumentParser()
ap.add_argument("--calls", default="../data/calls.tsv")
ap.add_argument("--pairs", default="../data/pairs.tsv")
ap.add_argument("--model-path", default="songlab/gpn-star-hg38-v100-200m")
ap.add_argument("--msa-path", required=True)
ap.add_argument("--n-species", type=int, default=100)
ap.add_argument("--window-size", type=int, default=512)
ap.add_argument("--device", default="cpu")
ap.add_argument("--out", default="output/scores_gpn_star.tsv")
ap.add_argument("--errors", default="output/errors_gpn_star.tsv")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

C = pd.read_csv(a.calls, sep="\t", keep_default_na=False)
P = pd.read_csv(a.pairs, sep="\t", keep_default_na=False)
half = a.window_size // 2 - 1
vis = set(P[P.n_in_gpn_window > 0].pair_id) if half == 255 else None
if vis is None:   # other window sizes: recompute visibility
    vis = {p.pair_id for p in P.itertuples() if p.min_dist <= half}
C = C[(C.kind != "focal_with_bg") | C.pair_id.isin(vis)]
done = set(pd.read_csv(a.out, sep="\t").call_id) if os.path.exists(a.out) else set()
todo = C[~C.call_id.isin(done)]
if a.limit: todo = todo.head(a.limit)
print(f"{len(C)} calls to score at W={a.window_size}, {len(done)} done, {len(todo)} to do", flush=True)
if todo.empty: raise SystemExit(0)

s = BackgroundScorer(a.model_path, a.msa_path, a.n_species, a.window_size, a.device)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
new = not os.path.exists(a.out)
fh, ef = open(a.out, "a"), open(a.errors, "a")
if new: fh.write("call_id\tscore\tn_bg_applied\n")
t0, nerr = time.time(), 0
for k, r in enumerate(todo.itertuples()):
    bg = []
    for key in filter(None, r.bg_keys.split(";")):
        p, ra = key.split(":"); bg.append((int(p), *ra.split(">")))
    try:
        sc, n = s.score_with_background("chr17", int(r.pos), r.ref, r.alt, bg)
    except Exception as e:
        sc, n, nerr = float("nan"), -1, nerr + 1
        ef.write(f"{r.call_id}\t{type(e).__name__}\t{e}\n"); ef.flush()
    fh.write(f"{r.call_id}\t{sc:.6f}\t{n}\n")
    if k % 500 == 0:
        fh.flush(); rate = (k + 1) / (time.time() - t0)
        print(f"  {k+1}/{len(todo)}  {rate:.1f} calls/s  ETA {(len(todo)-k-1)/rate/60:.1f} min  errors {nerr}", flush=True)
fh.close(); ef.close()
print(f"done in {(time.time()-t0)/60:.1f} min, {nerr} errors -> {a.out}")
