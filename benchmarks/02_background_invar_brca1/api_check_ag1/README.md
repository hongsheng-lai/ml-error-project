# API-only check of the composite-variant workaround (AlphaGenome 1)

The local-weights arm of benchmark 02 (`../alphagenome1_local/`) was never run (no weights on the cluster), so there is
no AlphaGenome 1 result to reproduce. This folder instead tests the workaround used by `../alphagenome2_api/run.py`,

    s(F|B) = score_variant(B+F) - score_variant(B)       (B, B+F sent as one length-preserving composite)

against what the local arm computes (edit B into the context, score F), using only the AlphaGenome 1 API.

| script | what it tests | how |
|---|---|---|
| `check_representation.py` | the server treats a composite as a plain sequence substitution | the same edited sequence described two ways (plain composite vs padded with unchanged flanking bases) must score bit-identically |
| `check_composite.py` | composite scores = local-arm scores | the local arm is emulated with `predict_sequence` on ctx+B and ctx+B+F, using the scorer's own gene-mask LFC (`log(mean+1e-3)` over the union of BRCA1 exons, GENCODE v46, from `alphagenome_research`) |

Tracks: the 5 BRCA1-strand RNA-seq tracks of breast epithelium (UBERON:0008367), mammary epithelial cell
(CL:0002327) and luminal epithelial cell (CL:0002326); differences in units of benchmark 01's per-track MAD.
Needs `models/alphagenome2/reference/gencode.v46.annotation.gtf.gz.feather` (gitignored; from
`https://storage.googleapis.com/alphagenome/reference/gencode/hg38/`).

## Result (2026-11-22, 36 pairs, 6 per tier)

* **Representation: exact.** 24/24 descriptions bit-identical, composite spans up to 100 kb.
* **Emulation: agrees to the numerical floor, not bit-exactly.** The API returns 1-bp predictions in bfloat16 and
  `predict_sequence` runs a different computation path from `score_variant`, so even a plain SNV (check A, no
  composite involved) differs by a median 0.03 MAD (scalar; p90 0.12). Composites are no worse than plain SNVs
  (multi-SNV backgrounds: median 0.058 MAD per track; single-SNV backgrounds: 0.090).
* **eps** (scalar): median |Δ| 0.076 MAD, Pearson 0.93, Spearman 0.83, sign agreement 81%, against a median
  |eps| of 0.19 MAD in this sample.

The workaround is as faithful as the API can show; the remaining disagreement is the path-to-path numerical floor
(a single edit changes the rounded output at ~20% of positions, even 200 kb away), which local GPU runs also have.
That floor is of the same order as τ = 0.1, so small eps values in the N tiers should be read with it in mind.
