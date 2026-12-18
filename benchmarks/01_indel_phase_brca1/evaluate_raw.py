#!/usr/bin/env python3
"""MAD-free, within-model benchmark 01 evaluator using raw track-averaged scores.

Metrics (v1):
  1. Per-call relative score change (%): |y - s0| / |s0| * 100  (NaN if s0 == 0)
  2. Per-subgroup (variant class x shift condition):
       - Spearman rank correlation between s0 and y
       - Median (and IQR) relative score change (%)

Inputs (--input):
  - Raw per-track TSV (call_id + track columns, e.g., raw_tracks_alphagenome1_api.tsv or raw_tracks_alphagenome2.tsv)
  - Raw per-track NPZ (call_id + raw/X array, e.g., alphagenome1_local/rna_seq_brca1_tracks.npz)
  - Pre-averaged 2-column raw score TSV (call_id, score)

Example:
  conda activate alphagenome2
  python evaluate_raw.py \\
    --input alphagenome2_api/output/raw_tracks_alphagenome2.tsv \\
    --out-scores alphagenome2_api/output/raw_scores_alphagenome2_api.tsv \\
    --out-calls alphagenome2_api/output/per_call_rel_change_alphagenome2_api.tsv \\
    --out-summary alphagenome2_api/output/subgroup_metrics_raw_alphagenome2_api.tsv \\
    --json alphagenome2_api/output/metrics_raw_alphagenome2_api.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    return float(pd.Series(a[ok]).rank().corr(pd.Series(b[ok]).rank()))


def load_raw_scores(path: str) -> pd.DataFrame:
    """Return DataFrame(call_id, score) of plain unnormalized mean across raw tracks (no MAD)."""
    if path.endswith(".npz"):
        z = np.load(path, allow_pickle=True)
        cids = z["call_id"].astype(np.int64)
        mat = z["raw"] if "raw" in z else z["X"]
        scores = np.nanmean(mat.astype(np.float64), axis=1)
        return pd.DataFrame({"call_id": cids, "score": scores})
    df = pd.read_csv(path, sep="\t")
    if list(df.columns) == ["call_id", "score"]:
        return df[["call_id", "score"]].copy()
    track_cols = [c for c in df.columns if c != "call_id"]
    scores = df[track_cols].to_numpy(dtype=np.float64)
    return pd.DataFrame({"call_id": df["call_id"].astype(np.int64), "score": np.nanmean(scores, axis=1)})


def shift_family(cond: str) -> str:
    if cond == "rc":
        return "reverse_complement"
    if cond.startswith("right"):
        return "indel_alignment"
    return "large_offset" if cond == "offset100000" else "window_offset"


def variant_group(ref: str, alt: str) -> str:
    d = len(alt) - len(ref)
    if d == 0:
        return "substitution"
    return "frameshift" if d % 3 else "inframe_indel"


def build_subgroups(V: pd.DataFrame) -> dict[str, pd.Series]:
    """Standard benchmark 01 variant subgroups (index = var_idx).
    Note: Benign indel filters on len_change != 0 so the 12 length-0 MNVs in benign_indel_253
    are not mixed with indels; Benign SNV/MNV covers all benign len_change == 0 variants.
    """
    is_indel_true = V["len_change"] != 0
    return {
        "Frameshift indel, 1 bp": (V["category"] == "Frameshift indel") & (V["abs_len_change"] == 1),
        "Benign indel, 1 bp": (V["label"] == "Benign") & (V["abs_len_change"] == 1),
        "Frameshift indel": V["category"] == "Frameshift indel",
        "In-frame Pathogenic indel": (V["label"] == "Pathogenic") & is_indel_true & (V["len_change"] % 3 == 0),
        "Benign indel": (V["label"] == "Benign") & is_indel_true,
        "Pathogenic splice SNV": (V["label"] == "Pathogenic") & ~is_indel_true & V["consequence"].str.contains("splice", na=False),
        "Pathogenic nonsense SNV": (V["label"] == "Pathogenic") & ~is_indel_true & (V["consequence"] == "nonsense"),
        "Pathogenic missense SNV": (V["label"] == "Pathogenic") & ~is_indel_true & (V["consequence"] == "missense_variant"),
        "Pathogenic SNV": (V["label"] == "Pathogenic") & ~is_indel_true,
        "Benign SNV/MNV": (V["label"] == "Benign") & ~is_indel_true,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="raw tracks (.tsv or .npz) or 2-col raw score TSV")
    ap.add_argument("--out-scores", help="optional path to save plain raw mean scores (call_id, score)")
    ap.add_argument("--out-calls", help="optional path to save per-call relative change TSV")
    ap.add_argument("--out-summary", help="optional path to save per-subgroup summary TSV")
    ap.add_argument("--json", help="optional path to save structured JSON summary")
    ap.add_argument("--min-n", type=int, default=5)
    a = ap.parse_args()

    P = load_raw_scores(a.input)
    if a.out_scores:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_scores)), exist_ok=True)
        P.to_csv(a.out_scores, sep="\t", index=False, float_format="%.7g")

    C = pd.read_csv(os.path.join(HERE, "data", "calls.tsv"), sep="\t")
    V = pd.read_csv(os.path.join(HERE, "data", "variants.tsv"), sep="\t").set_index("var_idx")
    M = C.merge(P, on="call_id", how="inner").dropna(subset=["score"]).copy()

    base = M[M["condition"] == "offset0"].set_index("var_idx")["score"]
    S = M[M["condition"] != "offset0"].copy()
    S = S[S["var_idx"].isin(base.index)].copy()
    S["s0"] = base.reindex(S["var_idx"]).to_numpy()
    S["y"] = S["score"].to_numpy()
    S["abs_change"] = np.abs(S["y"] - S["s0"])
    S["rel_change_pct"] = np.where(S["s0"] != 0.0, S["abs_change"] / np.abs(S["s0"]) * 100.0, np.nan)
    S["shift_family"] = S["condition"].map(shift_family)

    vinfo = V.reindex(S["var_idx"])
    S["variant_group"] = [variant_group(r, al) for r, al in zip(vinfo["ref"], vinfo["alt"])]
    S["label"] = vinfo["label"].to_numpy()
    S["category"] = vinfo["category"].to_numpy()
    S["consequence"] = vinfo["consequence"].to_numpy()
    S["len_change"] = vinfo["len_change"].to_numpy()
    S["abs_len_change"] = vinfo["abs_len_change"].to_numpy()

    if a.out_calls:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_calls)), exist_ok=True)
        cols = [
            "call_id", "var_idx", "condition", "shift_family", "variant_group",
            "label", "category", "consequence", "len_change", "abs_len_change",
            "s0", "y", "abs_change", "rel_change_pct",
        ]
        S[cols].to_csv(a.out_calls, sep="\t", index=False, float_format="%.7g")

    # Per-subgroup (variant_class x condition) summary
    subgroups = build_subgroups(V)
    conds_offset = sorted(
        [c for c in S["condition"].unique() if c.startswith("offset")],
        key=lambda c: int(c[6:]),
    )
    conds_other = [c for c in ["rc", "right_plus", "right_rc"] if c in S["condition"].unique()]
    all_conds = conds_offset + conds_other

    summary_rows = []
    nested: dict[str, dict[str, dict]] = {}
    for gname, vmask in subgroups.items():
        vids = set(V.index[vmask])
        Sg = S[S["var_idx"].isin(vids)]
        nested[gname] = {}
        for cond in all_conds:
            sub = Sg[Sg["condition"] == cond]
            if len(sub) < a.min_n:
                continue
            rel = sub["rel_change_pct"].dropna().to_numpy()
            rho = spearman(sub["s0"], sub["y"])
            med = float(np.median(rel)) if len(rel) else float("nan")
            p25 = float(np.percentile(rel, 25)) if len(rel) else float("nan")
            p75 = float(np.percentile(rel, 75)) if len(rel) else float("nan")
            iqr = p75 - p25 if np.isfinite(p25) and np.isfinite(p75) else float("nan")
            sa = float(np.mean(np.sign(sub["s0"]) == np.sign(sub["y"])))
            row = {
                "subgroup": gname,
                "condition": cond,
                "shift_family": shift_family(cond),
                "n": int(len(sub)),
                "n_nonzero_s0": int(len(rel)),
                "spearman": round(rho, 4),
                "median_rel_change_pct": round(med, 2),
                "p25_rel_change_pct": round(p25, 2),
                "p75_rel_change_pct": round(p75, 2),
                "iqr_rel_change_pct": round(iqr, 2),
                "sign_agree": round(sa, 4),
            }
            summary_rows.append(row)
            nested[gname][cond] = {k: v for k, v in row.items() if k not in ("subgroup", "condition")}

    summary_df = pd.DataFrame(summary_rows)
    if a.out_summary:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_summary)), exist_ok=True)
        summary_df.to_csv(a.out_summary, sep="\t", index=False)

    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as fh:
            json.dump(
                {
                    "input": a.input,
                    "unit": "raw_track_mean (no MAD)",
                    "n_calls_scored": int(len(M)),
                    "n_shifted_calls": int(len(S)),
                    "n_variants": int(S["var_idx"].nunique()),
                    "subgroups": nested,
                },
                fh,
                indent=1,
            )

    # Compact console table for key conditions
    key_conds = [c for c in ["offset1", "offset4", "offset37", "offset64", "offset128", "offset100000", "rc", "right_plus"] if c in all_conds]
    print(f"Loaded {len(M)} calls ({len(S)} shifted, {S['var_idx'].nunique()} variants) from {a.input}")
    print("\n[Spearman rho]")
    print(f"{'subgroup':27s}" + "".join(f"{c:>11s}" for c in key_conds))
    for gname in subgroups:
        print(f"{gname:27s}" + "".join(
            f"{nested[gname][c]['spearman']:11.3f}" if c in nested[gname] else f"{'':11s}" for c in key_conds
        ))
    print("\n[Median relative score change (%)]")
    print(f"{'subgroup':27s}" + "".join(f"{c:>11s}" for c in key_conds))
    for gname in subgroups:
        print(f"{gname:27s}" + "".join(
            f"{nested[gname][c]['median_rel_change_pct']:10.1f}%" if c in nested[gname] else f"{'':11s}" for c in key_conds
        ))


if __name__ == "__main__":
    main()
