# Benchmark 02 × AlphaGenome 2 (Hosted API)

Scores all **17,935 Benchmark 02 calls** (+ 150 determinism replicates) through the hosted AlphaGenome 2 API (`models/alphagenome2/client.py`) using the composite-variant identity:

$$s(F \mid B) = f(B + F) - f(B) = \text{score}(B + F) - \text{score}(B)$$

| Call kind | Count | API requests | Quantity |
|---|---:|---|---|
| `focal_alone` | 1,497 | `score(F)` | $s(F \mid 0)$ |
| `focal_with_bg` | 13,174 | `score(B+F)`, `score(B)` | $s(F \mid B)$ |
| `bg_alone` | 3,264 | `score(B)` centered on $B$ | background standalone effect |
| `replicate` | 150 | `score(F)` uncached | API determinism check |

Track panel: `UBERON:0008367` (breast epithelium), `RNA_SEQ` scorer, `BRCA1`, all **5 tracks** (`models/alphagenome2/conditions/conditions_panel.tsv`). Downstream metrics are computed directly in raw unnormalized units by `../evaluate_raw.py` (no MAD normalization).

## Run

```bash
conda activate alphagenome2
sbatch step01_score.sh                            # runs run.py (~31,300 requests, cached & resumable)
python ../evaluate_raw.py --model alphagenome2_api
```

## Outputs (`output/`)

- `raw_tracks_alphagenome2.tsv` — 18,085 rows × 5 raw `UBERON:0008367` RNA-seq tracks
- `raw_scores_alphagenome2_api.tsv` — unnormalized mean across the 5 tracks per `call_id`
- `per_pair_rel_change_alphagenome2_api.tsv` — per-pair `s0`, `score`, and `rel_change_pct` (13,174 pairs)
- `tier_metrics_raw_alphagenome2_api.tsv` & `metrics_raw_alphagenome2_api.json` — six-tier summary metrics
- `provenance.json` & `errors.tsv`
