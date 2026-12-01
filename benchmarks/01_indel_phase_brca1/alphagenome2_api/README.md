# Benchmark 01 × AlphaGenome 2 (complete)

Re-runs benchmark 01 (indel length change × window offset, strand, representation) with AlphaGenome 2 via the
hosted API, using the shared setup in `../../../models/alphagenome2/`. Same 19,541 calls as AlphaGenome 1
(`../data/calls.tsv`), so scores are paired by `call_id`.

## Pre-registered score

Frozen 2026-11-22 in `models/alphagenome2/conditions/conditions_panel.tsv`, before any call was scored:
condition UBERON:0008367 (breast epithelium), `GeneMaskLFCScorer(RNA_SEQ, DIFF_MEAN)`, gene BRCA1, all 5 tracks,
each divided by its MAD over the core pathogenic baseline calls, then averaged. Note this is 5 tracks, while
AlphaGenome 1's score averages all 371 BRCA1 RNA-seq tracks.

## Files

| file | purpose |
|---|---|
| `run.py` | scores each call of `../data/calls.tsv` with `models/alphagenome2/client.py` (windows built as in `../alphagenome1_api/ag_api.py`) |
| `make_scores.py` | raw tracks → `output/predictions_rna_alphagenome2.tsv` (MAD units) and `output/normalisation.json` |
| `step01_score.sh` | Slurm job on the `shared` partition (CPU only; the work runs on the API) |
| `output/raw_tracks_alphagenome2.tsv` | per call, the 5 raw track scores |
| `output/metrics_alphagenome2.json` | `../evaluate.py` on the predictions |
| `output/provenance.json` | client version, model version, date, condition, tracks; 19,541/19,541 scored |

## Results (vs offset 0, Spearman ρ)

| | +1 | +64 | +128 | +129 | reverse strand |
|---|---|---|---|---|---|
| 1-bp frameshift (n = 428) | −0.41 | 0.78 | 0.998 | −0.46 | 0.15 |
| AlphaGenome 1, local weights | −0.65 | 0.98 | 0.997 | −0.64 | 0.66 |

Left- vs right-aligned indels: ρ 0.013 (AlphaGenome 1: 0.044). The 128-bp period persists; strand agreement is
worse than AlphaGenome 1.

## Run

```bash
conda activate alphagenome2
sbatch step01_score.sh      # run.py + make_scores.py + ../evaluate.py; cached, resumable
```
