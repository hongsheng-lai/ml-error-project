# Benchmark 02 × AlphaGenome 1 through the hosted API

The local-weights arm (`../alphagenome1_local/`) needs `google/alphagenome-all-folds`, which the cluster does not have.
This arm scores the same calls through the AlphaGenome 1 API with the composite-variant method of
`../alphagenome2_api/` (validated in `../api_check_ag1/`): s(F|B) = score(B+F) − score(B), windows identical to
`../alphagenome1_local/output/manifest.tsv` (asserted).

Score: the pre-registered AlphaGenome 1 definition (`../alphagenome1_local/score_rna.py`): mean over all 371 BRCA1
RNA_SEQ tracks of raw / per-track MAD, MAD over the core `focal_alone` calls. Note this differs from the
AlphaGenome 2 arm (5 breast-epithelium tracks).

```bash
sbatch step01_score.sh          # run.py -> make_scores.py -> ../scripts/03_analyze.py --model alphagenome
```
Outputs: `output/raw_tracks_alphagenome1_api.parquet`, `output/scores_alphagenome1_api.tsv`,
`output/normalisation.json` (incl. replicate check), `../results/metrics_alphagenome1_api.json`.
Cache: `models/alphagenome1/cache/` (BRCA1 row only; gitignored).
