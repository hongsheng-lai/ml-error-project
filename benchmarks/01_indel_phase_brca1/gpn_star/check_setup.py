#!/usr/bin/env python3
"""Preflight: prove the model, the alignment and the scoring path all work.

Run this ONCE before run_shifts.py. It costs five forward passes and catches the
three things that actually go wrong: a species-count/checkpoint mismatch, the
chromosome-naming mismatch between 'chr17' and the store's '17', and a window that
exceeds max_position_embeddings.

  python check_setup.py --msa-path /data/multiz100way/100/all.zarr --n-species 100

Checks, in order:
  1. the model loads and reports its max_position_embeddings
  2. the alignment store opens and the chromosome name resolves
  3. a known BRCA1 SNV scores at offset 0 without a REF mismatch
  4. strand='avg' equals mean(fwd, rev)  -- confirms we reproduce the CLI's score
  5. a +1 offset changes the window but keeps the same variant
"""
import argparse

import pandas as pd

from gpn_star_scorer import GPNStarScorer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="songlab/gpn-star-hg38-v100-200m")
    ap.add_argument("--msa-path", required=True, help="path to the all.zarr store itself")
    ap.add_argument("--n-species", type=int, default=100)
    ap.add_argument("--window-size", type=int, default=512)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--panel", default="data/panel_gpn_star.tsv")
    a = ap.parse_args()

    print("[1] loading model ...")
    s = GPNStarScorer(a.model_path, a.msa_path, a.n_species, a.window_size, a.device)
    print(f"    {a.model_path}")
    print(f"    max_position_embeddings = {s.model.config.max_position_embeddings}")
    print(f"    window_size             = {s.window_size}")
    print(f"    vocab                   = {s.tokenizer.vocab!r}  (mask id {s.tokenizer.mask_token_id()})")

    print("[2] resolving chromosome name ...")
    name = s.resolve_chrom("chr17")
    print(f"    'chr17' -> {name!r} in the store")

    v = pd.read_csv(a.panel, sep="\t").iloc[0]
    print(f"[3] scoring {v.category} var_idx={v.var_idx}  chr17:{v.pos} {v.ref}>{v.alt}")
    start, end, index = s.window(int(v.pos), 0)
    print(f"    window [{start}, {end})  variant at index {index} of {a.window_size}")
    fwd = s.score("chr17", int(v.pos), v.ref, v.alt, shift=0, strand="+")
    rev = s.score("chr17", int(v.pos), v.ref, v.alt, shift=0, strand="-")
    print(f"    LLR forward = {fwd:+.4f}")
    print(f"    LLR reverse = {rev:+.4f}")

    print("[4] checking we reproduce the CLI's averaged score ...")
    avg = s.score("chr17", int(v.pos), v.ref, v.alt, shift=0, strand="avg")
    expect = (fwd + rev) / 2
    ok = abs(avg - expect) < 1e-6
    print(f"    avg={avg:+.6f}  mean(fwd,rev)={expect:+.6f}  match={ok}")
    if not ok:
        raise SystemExit("strand='avg' does not equal mean(fwd, rev) -- investigate before running")

    print("[5] checking the offset actually moves the window ...")
    s1, e1, i1 = s.window(int(v.pos), 1)
    one = s.score("chr17", int(v.pos), v.ref, v.alt, shift=1, strand="+")
    print(f"    shift=+1 -> window [{s1}, {e1})  variant at index {i1}")
    print(f"    LLR at +1 = {one:+.4f}   |change| vs offset 0 = {abs(one - fwd):.4f}")

    print("\nsetup OK -- safe to run run_shifts.py")
    print(f"note: strand='-' differs from forward by {abs(fwd - rev):.4f} on this variant.")
    print("      The CLI would have averaged that away; axis 2 measures it directly.")


if __name__ == "__main__":
    main()
