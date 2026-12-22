#!/usr/bin/env python3
"""Benchmark 02 (background shifts) in raw score units, read against the +128 bp grid floor.

This is the analysis behind the background-shift table of the course report
("Are Sequence-to-Function Models Robust under Context Shifts for Variant Effect Predictions?").
It reduces the 13,174 focal-background pairs of Benchmark 02 to one quantity per control, the
median |s(F|B) - s(F|0)| in each model's raw score units, and compares it with one reference, the
median |D(+128 bp) - D(0)| of Benchmark 01: the movement a biologically neutral, grid-aligned
window shift already produces in the same model. The +128 bp shift is one full pooling period for
the 128-bp models (AlphaGenome 1/2, Borzoi) and four full periods for the 32-bp model (Cerberus),
so pooling alignment repeats in all four and the architecture itself predicts the score should not
move. A background that moves the score no more than that is indistinguishable from nothing
happening.

Distance ladder (negative and positive controls are matched in distance, so only the biology
differs):
  same codon (1-2 bp)   P1 aa_unchanged  = synonymous partner, cannot change the protein
                        P1 aa_changed / stop_lost / stop_gained = must interact
  near (3-245 bp)       N1 bands b1-b3
  far (~135 kb)         N1 band b7

Inputs (all in this repository):
  benchmarks/02_background_invar_brca1/data/{calls,pairs,focal}.tsv
  benchmarks/02_background_invar_brca1/alphagenome1_api/output/raw_scores_alphagenome1_api.tsv
  benchmarks/02_background_invar_brca1/alphagenome2_api/output/raw_scores_alphagenome2_api.tsv
  benchmarks/02_background_invar_brca1/borzoi/output/scores_borzoi.tsv       one raw scalar per call
  benchmarks/02_background_invar_brca1/cerberus/output/scores_cerberus.tsv   one raw scalar per call
  course_report/data/floor_offset128_raw.tsv             Benchmark 01 offset 0 and +128 bp, raw

Output:
  course_report/results/bg_raw_units.json

Each arm's scores are produced by its own pipeline: models/{borzoi,cerberus}/run_<model>.py on the
manifest built by benchmarks/02_background_invar_brca1/<model>/manifests/02_manifest_bg.py, reduced
to one scalar per call by models/collect_logsed_scores.py. The AlphaGenome arms come through the
hosted APIs, evaluated by the benchmark's own evaluate_raw.py.

Run from anywhere:  python course_report/analysis_bg_raw.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "course_report"
B2 = ROOT / "benchmarks" / "02_background_invar_brca1"

MODELS = {
    "alphagenome1_api": B2 / "alphagenome1_api" / "output" / "raw_scores_alphagenome1_api.tsv",
    "alphagenome2_api": B2 / "alphagenome2_api" / "output" / "raw_scores_alphagenome2_api.tsv",
    "borzoi": B2 / "borzoi" / "output" / "scores_borzoi.tsv",
    "cerberus": B2 / "cerberus" / "output" / "scores_cerberus.tsv",
}
NEAR_BANDS = ["b1", "b2", "b3"]
FAR_BAND = "b7"
PCODON = ["aa_changed", "stop_lost", "stop_gained"]      # same codon, must interact
NCODON = "aa_unchanged"                                  # same codon, cannot interact

C = pd.read_csv(B2 / "data" / "calls.tsv", sep="\t", keep_default_na=False)
P = pd.read_csv(B2 / "data" / "pairs.tsv", sep="\t", keep_default_na=False)
FL = pd.read_csv(HERE / "data" / "floor_offset128_raw.tsv", sep="\t")


def med_abs(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.median(np.abs(x))) if len(x) else float("nan")


OUT: dict[str, dict] = {}
for model, path in MODELS.items():
    s = pd.read_csv(path, sep="\t").set_index("call_id").score
    s = s[s.index < 1_000_000]                            # drop the determinism replicates

    s0 = C[C.kind == "focal_alone"].assign(score=lambda d: d.call_id.map(s)).set_index("focal_id").score
    W = P.merge(C[C.kind == "focal_with_bg"][["pair_id", "call_id"]], on="pair_id", how="left")
    W["score"] = W.call_id.map(s)
    W["s0"] = W.focal_id.map(s0)
    W["change"] = W.score - W.s0                          # raw units, s(F|B) - s(F|0)

    tier, sub, band = W.tier, W.subtier, W.band
    groups = {
        "codon_cannot_interact": (tier == "P1") & (sub == NCODON),
        "near": (tier == "N1") & band.isin(NEAR_BANDS),
        "far": (tier == "N1") & (band == FAR_BAND),
        "dose10": (tier == "N3") & (sub == "dose10"),
        "codon_must_interact": (tier == "P1") & sub.isin(PCODON),
        "second_stop_near": (tier == "P2") & (sub == "second_stop_near"),
        "second_stop_far": (tier == "P2") & (sub == "second_stop_far"),
    }

    f = FL[(FL.model == model) & (FL.var_class == "pathogenic_snv")]
    floor = med_abs(f.s_offset128 - f.s_offset0)          # the reference: a neutral +128 bp shift

    d = {"floor_128bp": floor, "n_floor_variants": int(len(f)), "floor_stack": str(f["stack"].iloc[0])}
    for name, m in groups.items():
        d[name] = med_abs(W.change[m])
        d[f"{name}_over_floor"] = d[name] / floor
        d[f"n_{name}"] = int(m.sum())
    # the three haplotype panels are reported as their median
    hap = [med_abs(W.change[(tier == "N2") & (sub == f"hap{i}")]) for i in (1, 2, 3)]
    d["haplotype"] = float(np.median(hap))
    d["haplotype_over_floor"] = d["haplotype"] / floor
    d["n_haplotype"] = int(((tier == "N2")).sum())
    # sign-reversal control: removing the focal stop should push the score back the other way,
    # keeping it should not (same definition as the frozen benchmark analysis)
    for key, st in (("stop_lost_sign_reversed", "stop_lost"), ("stop_kept_sign_reversed", "stop_kept")):
        g = W[(tier == "P1") & (sub == st)]
        d[key] = round(float((np.sign(g.change) == -np.sign(g.s0)).mean()), 4)
        d[f"n_{key}"] = int(len(g))
    OUT[model] = d

OUT["counts"] = {"n_focal": int(P.focal_id.nunique()), "n_pairs": int(len(P)),
                 "n_positive_pairs": int(P.tier.isin(["P1", "P2"]).sum()),
                 "by_tier": {k: int(v) for k, v in P.tier.value_counts().items()}}
(HERE / "results").mkdir(exist_ok=True)
json.dump(OUT, open(HERE / "results" / "bg_raw_units.json", "w"), indent=1)
print("wrote", HERE / "results" / "bg_raw_units.json")

hdr = f"{'':34s}" + "".join(f"{m.replace('_api',''):>12s}" for m in MODELS)
print(hdr)
for row in ("floor_128bp", "codon_cannot_interact", "near", "far", "haplotype", "dose10",
            "codon_must_interact", "second_stop_near", "second_stop_far"):
    print(f"{row:34s}" + "".join(f"{1000 * OUT[m][row]:12.1f}" for m in MODELS))
for row in ("stop_lost_sign_reversed", "stop_kept_sign_reversed"):
    print(f"{row:34s}" + "".join(f"{OUT[m][row]:12.2f}" for m in MODELS))
print("(raw score units x 1e-3; sign-reversal rows are fractions)")
