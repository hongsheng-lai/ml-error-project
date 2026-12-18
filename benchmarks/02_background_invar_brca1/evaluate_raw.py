#!/usr/bin/env python3
"""MAD-free, within-model Benchmark 02 evaluator using raw track-averaged RNA-seq scores.

  conda activate alphagenome2
  python evaluate_raw.py --model alphagenome1_api
  python evaluate_raw.py --model alphagenome2_api

Metrics (no MAD normalization):
  - Relative score change (%): |s(F|B) - s(F|0)| / |s(F|0)| * 100  (NaN when s(F|0) == 0)
  - Spearman rank correlation: rho(s(F|0), s(F|B)) per tier and subtier/band

Outputs (in <model>/output/):
  raw_scores_<model>.tsv
  per_pair_rel_change_<model>.tsv
  tier_metrics_raw_<model>.tsv
  metrics_raw_<model>.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
TIER_ORDER = ["N1", "N2", "N3", "P1", "P2", "L1"]


def load_raw_tracks(model_key: str) -> tuple[pd.DataFrame, int, Path]:
    out_dir = ROOT / model_key / "output"
    if model_key == "alphagenome1_api":
        df = pd.read_parquet(out_dir / "raw_tracks_alphagenome1_api.parquet")
        if "call_id" in df.columns:
            call_ids = df["call_id"].astype(int).to_numpy()
            vals = df.drop(columns=["call_id"]).to_numpy(dtype=np.float64)
        else:
            call_ids = df.index.astype(int).to_numpy()
            vals = df.to_numpy(dtype=np.float64)
    elif model_key == "alphagenome2_api":
        df = pd.read_csv(out_dir / "raw_tracks_alphagenome2.tsv", sep="\t")
        call_ids = df["call_id"].astype(int).to_numpy()
        vals = df.drop(columns=["call_id"]).to_numpy(dtype=np.float64)
    else:
        raise ValueError(f"Unsupported model: {model_key}")
    raw_df = pd.DataFrame({"call_id": call_ids, "score": np.nanmean(vals, axis=1)})
    return raw_df, int(vals.shape[1]), out_dir


def summarize_group(g: pd.DataFrame) -> dict:
    ok_sp = g["s0"].notna() & g["score"].notna()
    if ok_sp.sum() >= 3 and g.loc[ok_sp, "s0"].nunique() > 1 and g.loc[ok_sp, "score"].nunique() > 1:
        rho, pval = spearmanr(g.loc[ok_sp, "s0"], g.loc[ok_sp, "score"])
    else:
        rho, pval = np.nan, np.nan
    rc = g["rel_change_pct"].dropna().to_numpy()
    if len(rc) > 0:
        med = float(np.median(rc))
        p25 = float(np.percentile(rc, 25))
        p75 = float(np.percentile(rc, 75))
        iqr = p75 - p25
    else:
        med = p25 = p75 = iqr = np.nan
    return {
        "n": int(ok_sp.sum()),
        "n_nonzero_s0": int(len(rc)),
        "spearman": float(rho) if np.isfinite(rho) else np.nan,
        "spearman_p": float(pval) if np.isfinite(pval) else np.nan,
        "median_rel_change_pct": med,
        "p25_rel_change_pct": p25,
        "p75_rel_change_pct": p75,
        "iqr_rel_change_pct": iqr,
    }


def evaluate_model(model_key: str) -> None:
    calls = pd.read_csv(ROOT / "data/calls.tsv", sep="\t", keep_default_na=False)
    pairs = pd.read_csv(ROOT / "data/pairs.tsv", sep="\t", keep_default_na=False)
    raw_df, n_tracks, out_dir = load_raw_tracks(model_key)
    n_rows_total = len(raw_df)
    raw_df = raw_df.drop_duplicates(subset="call_id", keep="first").sort_values("call_id").reset_index(drop=True)
    raw_df.to_csv(out_dir / f"raw_scores_{model_key}.tsv", sep="\t", index=False)

    c_merged = calls.merge(raw_df, on="call_id", how="left")
    s0_map = c_merged[c_merged["kind"] == "focal_alone"].set_index("focal_id")["score"]
    fwb = c_merged[c_merged["kind"] == "focal_with_bg"][["pair_id", "score"]].drop_duplicates("pair_id")

    w = pairs[["pair_id", "tier", "subtier", "band", "focal_id", "min_dist", "max_dist", "n_bg"]].merge(
        fwb, on="pair_id", how="left"
    )
    w["s0"] = w["focal_id"].map(s0_map)
    w["rel_change_pct"] = np.where(
        (w["s0"].notna()) & (w["score"].notna()) & (w["s0"] != 0.0),
        np.abs(w["score"] - w["s0"]) / np.abs(w["s0"]) * 100.0,
        np.nan,
    )
    w.to_csv(out_dir / f"per_pair_rel_change_{model_key}.tsv", sep="\t", index=False)

    rows = []
    for t in TIER_ORDER:
        sub = w[w["tier"] == t]
        d = summarize_group(sub)
        d.update({"tier": t, "stratum": "ALL"})
        rows.append(d)
        stratum_col = "band" if t == "N1" else "subtier"
        for st, grp in sub.groupby(stratum_col, sort=True):
            d2 = summarize_group(grp)
            d2.update({"tier": t, "stratum": str(st)})
            rows.append(d2)

    tier_df = pd.DataFrame(rows)[
        ["tier", "stratum", "n", "n_nonzero_s0", "spearman", "spearman_p",
         "median_rel_change_pct", "p25_rel_change_pct", "p75_rel_change_pct", "iqr_rel_change_pct"]
    ]
    tier_df.to_csv(out_dir / f"tier_metrics_raw_{model_key}.tsv", sep="\t", index=False)

    summary = {
        "model": model_key,
        "n_tracks": n_tracks,
        "n_raw_track_rows": int(n_rows_total),
        "n_unique_calls": int(len(raw_df)),
        "n_pairs": int(len(w)),
        "n_pairs_scored": int((w["s0"].notna() & w["score"].notna()).sum()),
        "metrics_definition": {
            "relative_change_pct": "|s(F|B) - s(F|0)| / |s(F|0)| * 100 (NaN if s(F|0) == 0)",
            "spearman": "Spearman rank correlation between s(F|0) and s(F|B)",
        },
        "by_tier": tier_df[tier_df["stratum"] == "ALL"].set_index("tier").to_dict(orient="index"),
    }
    (out_dir / f"metrics_raw_{model_key}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[{model_key}] {summary['n_pairs_scored']}/{len(w)} pairs -> {out_dir / f'metrics_raw_{model_key}.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["alphagenome1_api", "alphagenome2_api"], required=True)
    args = ap.parse_args()
    evaluate_model(args.model)


if __name__ == "__main__":
    main()
