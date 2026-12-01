"""Export the indel length-change x window-offset benchmark from the AlphaGenome BRCA1 experiment.

Run inside the experiment directory (the one holding results/, next_run/, tier1_run/, data/, run/ag_data.py):
  PYTHONPATH=run python <this file> --out <benchmark dir>

Takes every GRCh38-context call of the three runs whose family is baseline / shift / rc / repr (1 Mb window; the
focal variant is the only edit), plus the float32 control calls, and writes
  data/variants.tsv                       focal variants (Pathogenic, Benign SNV, Benign indel) with |length change|
  data/calls.tsv                          one row = one model input: (variant, representation, window offset, strand)
  alphagenome1_local/fp32_control_calls.tsv      the same kind of rows, re-scored with float32 compute (precision floor control)
  data/reference/grch38_chr17_41.5-44.7M.fa.gz
  alphagenome1_local/summary.tsv.gz              per call: one score per scorer and the change vs the same variant's baseline
  alphagenome1_local/rna_seq_brca1_tracks.npz    per call: raw RNA-seq BRCA1 scores for all RNA-seq tracks
  alphagenome1_local/predictions_rna.tsv         per call: the scalar used by evaluate.py (RNA-seq BRCA1, MAD units)
  alphagenome1_local/scorer_floor.tsv            per scorer: the +128 bp floor used for change / floor
Scores and changes are computed exactly as in run/ag_data.py (per-track MAD over the 1,589 core Pathogenic baselines).
"""
import argparse, gzip, os, shutil
import numpy as np, pandas as pd
import ag_data as A

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
args = ap.parse_args()
OUT = args.out
for d in ("data/reference", "alphagenome1_local"):
    os.makedirs(f"{OUT}/{d}", exist_ok=True)
FAMS = ["baseline", "shift", "rc", "repr"]
SCS = [s for s in A.SCORERS if len(A.SC[s])]

# ---------------- calls: the three bfloat16 runs + the float32 control run
runs = [("run1", A.M1, A.raw1, A._c1, "bfloat16"), ("run2", A.M2, A.raw2, A._c2, "bfloat16"), ("run3", A.M3, A.raw3, A._cols(A.F3), "bfloat16"),
        ("run3_fp32", A.M32, A.raw32, A._cols(A.F32), "float32")]
blocks = []
for name, M, raw, cols, dt in runs:
    M = M.copy()
    if "strand" not in M: M["strand"] = "+"
    m = M.family.isin(FAMS).to_numpy() & (M.context == "grch38").to_numpy() & (M.seq_len.astype(int) == 1 << 20).to_numpy()
    rows = np.where(m)[0]
    R = np.asarray(raw[rows][:, cols], np.float32)
    C = M.iloc[rows][["call_id", "var_idx", "family", "condition", "pos", "ref", "alt", "var_type", "seq_len", "shift", "win_start", "strand"]].copy()
    C["dtype"], C["run"] = dt, name
    blocks.append((C.reset_index(drop=True), R))
C = pd.concat([b[0] for b in blocks], ignore_index=True)
R = np.concatenate([b[1] for b in blocks])
for c in ("call_id", "var_idx", "pos", "seq_len", "shift", "win_start"):
    C[c] = C[c].astype(int)
C["win_end"] = C.win_start + C.seq_len
C["condition"] = np.where(C.family == "baseline", "offset0", C.condition.str.replace("tau", "offset", regex=False))
assert C.call_id.is_unique and not C.duplicated(["var_idx", "family", "condition", "dtype"]).any()

# ---------------- variants
V = C[C.family != "repr"].drop_duplicates("var_idx")[["var_idx", "pos", "ref", "alt", "var_type"]].sort_values("var_idx")
P = pd.read_csv(f"{A.ROOT}/data/processed/variants/brca1_pathogenic.tsv", sep="\t").set_index("var_idx")
BI = pd.read_csv(f"{A.ROOT}/data/processed/variants/benign_indels.tsv", sep="\t").set_index("var_idx")
V["clinvar_id"] = [int(A._meta.clinvar_id[v]) for v in V.var_idx]
V["label"] = np.where(V.var_idx >= 100000, "Benign", "Pathogenic")
V["clnsig"] = [BI.clnsig[v] if v >= 200000 else ("Benign" if v >= 100000 else "Pathogenic") for v in V.var_idx]
V["category"] = [A.category(v) for v in V.var_idx]
V["consequence"] = [A.consequence(v) or "" for v in V.var_idx]
V["len_change"] = V.alt.str.len() - V.ref.str.len()
V["abs_len_change"] = V.len_change.abs()
V["is_indel"] = V.var_type != "SNV"
V["set"] = np.where(V.var_idx >= 200000, "benign_indel_253", np.where(V.var_idx >= 100000, "benign_snv_150", "pathogenic_core_1589"))
assert set(C.var_idx) <= set(V.var_idx)
V.to_csv(f"{OUT}/data/variants.tsv", sep="\t", index=False)

# ---------------- per-call AlphaGenome summaries
S = pd.DataFrame({"call_id": C.call_id})
for s in SCS:
    S[f"score_{s}"] = A.score(R, s)
base = {}
for dt in ("bfloat16", "float32"):
    b = C[(C.family == "baseline") & (C.dtype == dt)]
    base.update({(v, dt): i for v, i in zip(b.var_idx, b.index)})
bi = np.array([base.get((v, d), -1) for v, d in zip(C.var_idx, C.dtype)])
assert (bi >= 0).all(), "every call needs a same-dtype baseline of its variant"
for s in SCS:
    S[f"change_{s}"] = A.change(R[bi], R, A.SC[s])
S["change_all"] = A.change(R[bi], R)
S["rna_brca1_raw_mean"] = np.nanmean(R[:, A.RNA], 1)
S.round(6).to_csv(f"{OUT}/alphagenome1_local/summary.tsv.gz", sep="\t", index=False, compression="gzip")

feat = A.FEAT.iloc[A.RNA][["scorer", "gene", "track"]]
np.savez_compressed(f"{OUT}/alphagenome1_local/rna_seq_brca1_tracks.npz", call_id=C.call_id.to_numpy(), raw=R[:, A.RNA],
                    track=feat.track.to_numpy().astype(str), mad=A.MAD[A.RNA].astype(np.float32))
C = C.drop(columns=["var_type"])
C[C.dtype == "bfloat16"].drop(columns=["dtype"]).to_csv(f"{OUT}/data/calls.tsv", sep="\t", index=False)   # the benchmark inputs
C[C.dtype == "float32"].to_csv(f"{OUT}/alphagenome1_local/fp32_control_calls.tsv", sep="\t", index=False)     # AlphaGenome-only precision control
S[["call_id", "score_RNA_SEQ"]].rename(columns={"score_RNA_SEQ": "score"}).round(6).to_csv(f"{OUT}/alphagenome1_local/predictions_rna.tsv", sep="\t", index=False)

# floor: median change at +128 bp over the 1,589 core Pathogenic variants (bfloat16), as in run/tier1_analysis.py
R0P, R128P = A.get("baseline", "L1048576", A.V_ALL)[0], A.get("shift", "tau128", A.V_ALL)[0]
pd.DataFrame({"scorer": SCS, "n_tracks": [len(A.SC[s]) for s in SCS],
              "floor_change_offset128": [float(np.nanmedian(A.change(R0P, R128P, A.SC[s]))) for s in SCS]}).round(6) \
    .to_csv(f"{OUT}/alphagenome1_local/scorer_floor.tsv", sep="\t", index=False)

with open(f"{A.ROOT}/data/processed/ref/grch38_chr17_41.5-44.7M.fa", "rb") as fi, gzip.open(f"{OUT}/data/reference/grch38_chr17_41.5-44.7M.fa.gz", "wb") as fo:
    shutil.copyfileobj(fi, fo)
print(C.groupby(["family", "dtype"]).size().to_string())
print(V.groupby(["set", "category"]).size().to_string())
print(f"{len(C)} calls, {len(V)} variants -> {OUT}")
