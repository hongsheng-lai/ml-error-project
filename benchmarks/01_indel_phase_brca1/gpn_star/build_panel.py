#!/usr/bin/env python3
"""Build the GPN-Star call manifest from the benchmark's variant table.

GPN-Star scores SNVs only, so this selects the SNV subset of ../data/variants.tsv
and expands it into one row per (variant x context condition). Runs in a second
and needs no model or alignment -- inspect `data/calls_gpn_star_512bp.tsv` before committing
to a GPU run.

  python build_panel.py --window-size 512 --out data/calls_gpn_star_512bp.tsv

Conditions
  offset0      centred window, forward strand   -- the baseline every axis is read against
  offset<tau>  window slid right by tau bp      -- axis 1
  rc           centred window, reverse strand   -- axis 2
  cli_avg      centred, mean(fwd, rev)          -- what `gpn star vep` would report

Axis 3 (left- vs right-aligned indel) is absent on purpose: see README.md.
"""
import argparse

import pandas as pd

# The AlphaGenome benchmark's offsets, so the two models are read on a shared grid.
# 100000 is dropped -- it exceeds any GPN-Star window by two orders of magnitude.
AG_OFFSETS = [1, 4, 16, 28, 37, 51, 64, 75, 97, 128, 129]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="../data/variants.tsv")
    ap.add_argument("--window-size", type=int, default=512)
    ap.add_argument("--chrom", default="chr17")
    ap.add_argument("--out", default="data/calls_gpn_star_512bp.tsv")
    ap.add_argument("--panel-out", default="data/panel_gpn_star.tsv")
    a = ap.parse_args()

    V = pd.read_csv(a.variants, sep="\t")
    snv = V[V.var_type == "SNV"].copy()
    print(f"{len(V)} benchmark variants -> {len(snv)} SNVs eligible for GPN-Star")
    dropped = V[V.var_type != "SNV"].var_type.value_counts().to_dict()
    print(f"  dropped (no alignment representation): {dropped}")
    print(f"  eligible by category: {snv.category.value_counts().to_dict()}")

    # A variant this close to a window edge cannot take the full offset grid.
    limit = a.window_size // 2 - 1
    offsets = [t for t in AG_OFFSETS if t <= limit]
    skipped = [t for t in AG_OFFSETS if t > limit]
    print(f"\nwindow_size {a.window_size} -> offsets {offsets}")
    if skipped:
        print(f"  skipped (>= window_size//2): {skipped}")

    snv.to_csv(a.panel_out, sep="\t", index=False)

    rows = []
    for r in snv.itertuples():
        base = dict(var_idx=r.var_idx, chrom=a.chrom, pos=r.pos, ref=r.ref, alt=r.alt,
                    window_size=a.window_size)
        rows.append({**base, "family": "baseline", "condition": "offset0", "shift": 0, "strand": "+"})
        for t in offsets:
            rows.append({**base, "family": "shift", "condition": f"offset{t}", "shift": t, "strand": "+"})
        rows.append({**base, "family": "rc", "condition": "rc", "shift": 0, "strand": "-"})
        rows.append({**base, "family": "cli_avg", "condition": "cli_avg", "shift": 0, "strand": "avg"})

    C = pd.DataFrame(rows)
    C.insert(0, "call_id", range(len(C)))
    C.to_csv(a.out, sep="\t", index=False)
    print(f"\n{len(C)} calls -> {a.out}")
    print(C.family.value_counts().to_string())
    # 'avg' costs two forward passes; everything else costs one.
    passes = int((C.strand == "avg").sum() * 2 + (C.strand != "avg").sum())
    print(f"\nforward passes: {passes}")


if __name__ == "__main__":
    main()
