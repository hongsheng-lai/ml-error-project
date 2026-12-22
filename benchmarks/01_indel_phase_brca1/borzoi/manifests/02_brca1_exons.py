"""BRCA1 exon set for the logSED readout -> data/brca1_exons.tsv (0-based half-open, merged).

Source: GENCODE v46 (the same annotation feather the AlphaGenome runs used). We use the MANE Select transcript's exons,
one fixed set for every call, and check that every exon lies inside Borzoi's 196,608-bp output window for every call
in both manifests (including the deletion-stitched frame w+D).
Usage: python prep/02_brca1_exons.py <gencode.v46.annotation.gtf.gz.feather>
"""
import os, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = pd.read_feather(sys.argv[1])
b = G[(G.gene_name == "BRCA1") & (G.Feature == "exon")] if "Feature" in G.columns else G[(G.gene_name == "BRCA1") & (G.feature == "exon")]
tagcol = "tag" if "tag" in b.columns else None
mane = b[b[tagcol].astype(str).str.contains("MANE_Select")] if tagcol else b.iloc[0:0]
print("BRCA1 exon rows", len(b), "transcripts", b.transcript_id.nunique(), "MANE rows", len(mane),
      "MANE tx", mane.transcript_id.unique())
startc = "Start" if "Start" in b.columns else "start"; endc = "End" if "End" in b.columns else "end"
print("union span", b[startc].min(), b[endc].max(), "MANE span", mane[startc].min(), mane[endc].max())
E = mane[[startc, endc]].sort_values(startc).to_numpy()
# feather from alphagenome: check coordinate convention on the first exon later against the GTF if needed
merged = []
for s, e in E:
    if merged and s <= merged[-1][1]:
        merged[-1][1] = max(merged[-1][1], e)
    else:
        merged.append([int(s), int(e)])
out = pd.DataFrame(merged, columns=["start0", "end0"])
out.to_csv(f"{ROOT}/data/brca1_exons.tsv", sep="\t", index=False)
print(f"{len(out)} merged MANE exons, {int((out.end0 - out.start0).sum())} bp, span {out.start0.min()}-{out.end0.max()}")

W, NB, BIN = 524_288, 6144, 32
CROP = (W - NB * BIN) // 2
lo, hi = out.start0.min(), out.end0.max()
for m in ("manifest_core.tsv", "manifest_reps.tsv"):
    M = pd.read_csv(f"{ROOT}/data/{m}", sep="\t")
    f_lo = M.win_start + CROP; f_hi = M.win_start + CROP + NB * BIN
    Dl = (-(M.alt.str.len() - M.ref.str.len())).clip(lower=0) * M.stitch
    ok = (f_lo <= lo) & (hi <= f_hi) & (f_lo + Dl <= lo) & (hi <= f_hi + Dl)
    print(m, "all exons inside output window for every call:", bool(ok.all()),
          "min margin left", int((lo - f_lo - Dl).min()), "right", int((f_hi - hi).min()))
    assert ok.all()
