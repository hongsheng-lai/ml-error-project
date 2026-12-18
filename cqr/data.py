"""Build the CQR table from a benchmark's calls and one model's predictions.

One row = one (focal variant, nuisance-shifted call). The target is the score the model gives under that shift;
the baseline score (offset 0, + strand, left-aligned) is a feature, so the interval answers: "given the score I
see at the default input, where could the score land under a shift that should not matter?"

Benchmark 01 shifts (data/calls.tsv `condition`): window offsets, reverse complement, right-aligned indels.
"""

from __future__ import annotations
import os
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B01 = os.path.join(REPO, "benchmarks", "01_indel_phase_brca1")

# Named prediction files for benchmark 01 (call_id, score). Any other path can be passed directly.
PREDICTIONS = {
    "alphagenome1_local": os.path.join(B01, "alphagenome1_local", "predictions_rna.tsv"),
    "alphagenome1_api": os.path.join(B01, "alphagenome1_api", "results", "predictions_rna_api.tsv"),
    "alphagenome2_api": os.path.join(B01, "alphagenome2_api", "output", "predictions_rna_alphagenome2.tsv"),
    "alphagenome1_local_raw": os.path.join(B01, "alphagenome1_local", "raw_scores_alphagenome1_local.tsv"),
    "alphagenome1_api_raw": os.path.join(B01, "alphagenome1_api", "results", "raw_scores_alphagenome1_api.tsv"),
    "alphagenome2_api_raw": os.path.join(B01, "alphagenome2_api", "output", "raw_scores_alphagenome2_api.tsv"),
}

# Consequences kept as their own feature level; the rest are pooled into "other".
CONSEQ = ["frameshift_variant", "nonsense", "intron_variant", "missense_variant", "splice_donor_variant",
          "splice_acceptor_variant"]


def variant_group(ref: str, alt: str) -> str:
    """Mondrian group: the variant type the guarantee is made for."""
    d = len(alt) - len(ref)
    if d == 0:   # SNV or MNV: no length change, so no downstream shift of the sequence
        return "substitution"
    return "frameshift" if d % 3 else "inframe_indel"


def shift_features(C: pd.DataFrame) -> pd.DataFrame:
    """Numeric description of each call's nuisance shift (no model output involved)."""
    off = C["shift"].astype(int)
    return pd.DataFrame({
        "offset_mod128": (off % 128).to_numpy(),            # phase on AlphaGenome's 128-bp grid
        "offset_large": (off >= 1000).astype(int).to_numpy(),  # far off-centre window
        "is_rc": (C["strand"] == "-").astype(int).to_numpy(),
        "is_right_aligned": C["condition"].str.startswith("right").astype(int).to_numpy(),
    }, index=C.index)


def shift_family(cond: str) -> str:
    if cond == "rc":
        return "reverse_complement"
    if cond.startswith("right"):
        return "indel_alignment"
    return "large_offset" if cond == "offset100000" else "window_offset"


def load_benchmark01(pred: str) -> pd.DataFrame:
    path = PREDICTIONS.get(pred, pred)
    P = pd.read_csv(path, sep="\t").set_index("call_id")["score"]
    C = pd.read_csv(os.path.join(B01, "data", "calls.tsv"), sep="\t")
    V = pd.read_csv(os.path.join(B01, "data", "variants.tsv"), sep="\t").set_index("var_idx")
    C = C[C.call_id.isin(P.index)].copy()
    C["score"] = P.reindex(C.call_id).to_numpy()

    base = C[C.condition == "offset0"].set_index("var_idx")["score"]
    S = C[C.condition != "offset0"].copy()
    S = S[S.var_idx.isin(base.index)]
    S["s0"] = base.reindex(S.var_idx).to_numpy()
    S["y"] = S["score"]
    S = S.join(shift_features(S))
    S["shift_family"] = S["condition"].map(shift_family)

    v = V.reindex(S.var_idx)
    S["pos"] = v["pos"].to_numpy()
    S["len_change"] = v["len_change"].to_numpy()
    S["abs_len_change"] = v["abs_len_change"].to_numpy()
    S["frame"] = (v["len_change"] % 3).to_numpy()
    S["consequence"] = np.where(v["consequence"].isin(CONSEQ), v["consequence"], "other")
    S["group"] = [variant_group(r, a) for r, a in zip(v["ref"], v["alt"])]
    S["label"] = v["label"].to_numpy()                       # ClinVar: used ONLY for the threshold, never a feature
    S = S.dropna(subset=["y", "s0"]).reset_index(drop=True)
    return S


NUM_FEATURES = ["s0", "len_change", "abs_len_change", "frame", "offset_mod128", "offset_large", "is_rc",
                "is_right_aligned"]
CAT_FEATURES = ["consequence"]


def design(S: pd.DataFrame) -> pd.DataFrame:
    X = S[NUM_FEATURES].astype(float).copy()
    for c in CAT_FEATURES:
        for lvl in CONSEQ + ["other"]:
            X[f"{c}={lvl}"] = (S[c] == lvl).astype(float)
    return X


# ---- variant mode (v1): one row per variant over a FIXED shift panel (including baseline offset0) -----------
# Every variant: window phase (+1, +37, +64, +128) and strand. Indels whose description is ambiguous (left- and
# right-aligned forms differ) also carry the right-aligned forms; for the others there is nothing to realign.
PANEL = ["offset1", "offset37", "offset64", "offset128", "rc"]
PANEL_INDEL = ["right_plus", "right_rc"]
VAR_FEATURES = ["s0", "abs_s0", "len_change", "abs_len_change", "is_frameshift", "is_right_alignable"]


def variant_table(S: pd.DataFrame) -> pd.DataFrame:
    """Collapse the call table to one row per variant: residualized envelope (dmin, dmax) including offset0."""
    P = S[S.condition.isin(PANEL + PANEL_INDEL)]
    have = P.groupby("var_idx").condition.agg(set)
    full = have.index[[set(PANEL) <= c for c in have]]          # every variant must have the core panel
    P = P[P.var_idx.isin(full)]
    first = P.groupby("var_idx").first()
    V = first[["pos", "s0", "len_change", "abs_len_change", "consequence", "group", "label"]].copy()
    V["abs_s0"] = V["s0"].abs()
    V["is_frameshift"] = (V["len_change"] % 3 != 0).astype(float)
    V["is_right_alignable"] = have.reindex(V.index).map(lambda c: float("right_plus" in c))
    g = P.groupby("var_idx").y
    # Include baseline offset0 (s0) in the per-variant envelope so s0 is always inside [ymin, ymax]
    V["ymin"] = np.minimum(V["s0"], g.min())
    V["ymax"] = np.maximum(V["s0"], g.max())
    V["dmin"] = V["ymin"] - V["s0"]                             # <= 0
    V["dmax"] = V["ymax"] - V["s0"]                             # >= 0
    V["n_shifts"] = g.size()
    V["shifts"] = P.groupby("var_idx").condition.agg(lambda c: ",".join(sorted(c)))
    return V.reset_index()


def design_variant(V: pd.DataFrame) -> pd.DataFrame:
    X = V[VAR_FEATURES].astype(float).copy()
    for lvl in CONSEQ + ["other"]:
        X[f"consequence={lvl}"] = (V["consequence"] == lvl).astype(float)
    return X
