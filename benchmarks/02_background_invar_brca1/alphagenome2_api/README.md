# Benchmark 02 × AlphaGenome 2 (complete)

Background invariance vs epistasis, scored with AlphaGenome 2 through the hosted API. Shared setup:
`../../../models/alphagenome2/`.

## How a background is written through the API

`score_variant` always scores ALT against the reference genome. Focal and background variants are all SNVs, so a
background B, or B+F, is sent as **one length-preserving composite variant** spanning the leftmost to the
rightmost edited base (≤ 135 kb). The RNA-seq score is a difference g(ALT) − g(REF), so in the focal's window

    s(F | B) = f(B+F) − f(B) = score(B+F) − score(B)        (exact)

which is the quantity the local-weights AlphaGenome arm gets by editing B into the context.

| call kind | API requests | gives |
|---|---|---|
| `focal_alone` (1,497) | score(F) | s(F\|0) |
| `focal_with_bg` (13,174) | score(B+F), score(B) | s(F\|B) |
| `bg_alone` (3,264) | score(B), window centred on B | model-null definition of the background |
| replicate (150) | score(F) again, cache bypassed | determinism of the hosted model |

About 31,300 requests (~3–4 h at 6 workers).

## Pre-registered score

Same as benchmark 01's AlphaGenome 2 arm (`models/alphagenome2/conditions/conditions_panel.tsv`): condition
UBERON:0008367 (breast epithelium), RNA_SEQ scorer, BRCA1, all 5 tracks, each divided by its MAD over the
Pathogenic-core `focal_alone` calls, then averaged. The analysis is `../scripts/03_analyze.py` unchanged
(pre-registered in its docstring), with `--model alphagenome2` using the RNA labels (`expect_rna`) like AlphaGenome 1.

## Run

```bash
conda activate alphagenome2
python run.py --limit 60 --workers 3     # pilot
sbatch step01_score.sh                   # full run + make_scores.py + 03_analyze.py
```
