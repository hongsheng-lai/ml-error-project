#!/usr/bin/env python3
"""Reduce the per-shard outputs of run_borzoi.py / run_cerberus.py to one raw score per call.

Both scorers write `<out>/shard_*/part_*.npz` holding `call_id` and `logsed` (one logSED per RNA
track). The score this project reports is the raw mean over that model's BRCA1 RNA tracks, with no
MAD normalisation and no rescaling of any kind:

    score(call) = mean_t logSED_t

Two reductions, matching the two benchmarks:

  --mode scores   call_id, score                       (benchmark 02: scores_<model>.tsv)
  --mode gap      model, var_idx, condition, score     (benchmark 01: the conditions a model's
                  original run did not cover, plus `offset0_arch`, its baseline re-scored on the
                  same software stack; joined to the manifest to recover var_idx and condition)

A benchmark-01 condition scored on a rebuilt environment is always read against `offset0_arch`,
never against a baseline from the other stack, so no comparison straddles the two.

  python models/collect_logsed_scores.py --mode scores --results <run>/results/bg \
      --out benchmarks/02_background_invar_brca1/borzoi/output/scores_borzoi.tsv
  python models/collect_logsed_scores.py --mode gap --results <run>/results/gap \
      --manifest <run>/data/manifest_gap.tsv --model borzoi --out gap_borzoi.tsv
"""
from __future__ import annotations

import argparse
import glob

import numpy as np
import pandas as pd


def load(results_dir: str) -> dict[int, float]:
    """{call_id: raw track-mean logSED} over every shard written under results_dir."""
    out: dict[int, float] = {}
    for f in sorted(glob.glob(f"{results_dir}/shard_*/part_*.npz")):
        z = np.load(f)
        for cid, ls in zip(z["call_id"], z["logsed"]):
            out[int(cid)] = float(np.mean(ls))
    if not out:
        raise SystemExit(f"no shard_*/part_*.npz under {results_dir}")
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["scores", "gap"], required=True)
ap.add_argument("--results", required=True, help="the scorer's output directory, e.g. results/bg")
ap.add_argument("--manifest", help="manifest_gap.tsv; required for --mode gap")
ap.add_argument("--model", help="model tag written into the gap table, e.g. borzoi")
ap.add_argument("--out", required=True)
a = ap.parse_args()

s = load(a.results)
if a.mode == "scores":
    pd.DataFrame({"call_id": sorted(s), "score": [s[c] for c in sorted(s)]}) \
      .to_csv(a.out, sep="\t", index=False)
    print(f"{len(s):,} calls -> {a.out}")
else:
    if not (a.manifest and a.model):
        raise SystemExit("--mode gap needs --manifest and --model")
    M = pd.read_csv(a.manifest, sep="\t", keep_default_na=False)
    M = M[M.call_id.isin(s)].copy()
    M["score"] = M.call_id.map(s)
    M = M.assign(model=a.model)[["model", "var_idx", "condition", "score"]]
    M.to_csv(a.out, sep="\t", index=False)
    print(f"{len(M):,} calls, {M.condition.nunique()} conditions "
          f"({(M.condition == 'offset0_arch').sum():,} baselines) -> {a.out}")
