# Benchmark 02 × AlphaGenome 1 (Hosted API)

Scores all **17,935 Benchmark 02 calls** (+ 150 determinism replicates) through the hosted AlphaGenome 1 API (`models/alphagenome1/client.py`) using the length-preserving composite-variant identity $s(F \mid B) = \text{score}(B + F) - \text{score}(B)$ in a 1,048,576-bp window centered on `pos` (`+` strand).

Records all **371 raw BRCA1 RNA-seq tracks** (`GeneMaskLFCScorer`) into `output/raw_tracks_alphagenome1_api.parquet` (gitignored, 41 MB; API responses cached in `models/alphagenome1/cache/`). Downstream metrics are computed in raw unnormalized units by `../evaluate_raw.py`.

## Run

```bash
conda activate alphagenome2
sbatch step01_score.sh                            # runs run.py
python ../evaluate_raw.py --model alphagenome1_api
```

## Outputs (`output/`)

- `raw_tracks_alphagenome1_api.parquet` (gitignored) — 18,085 rows × 371 raw RNA-seq tracks
- `raw_scores_alphagenome1_api.tsv` — unnormalized mean across 371 tracks per `call_id`
- `per_pair_rel_change_alphagenome1_api.tsv` — per-pair `s0`, `score`, and `rel_change_pct` (13,174 pairs)
- `tier_metrics_raw_alphagenome1_api.tsv` & `metrics_raw_alphagenome1_api.json` — six-tier summary metrics
- `provenance.json` & `errors.tsv`
