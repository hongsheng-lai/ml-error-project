# Benchmark 01 × AlphaGenome 1 (Hosted API)

Scores all **19,541 calls** of Benchmark 01 (`../data/calls.tsv`) through the hosted AlphaGenome 1 API (`alphagenome.models.v1`), recording every individual **371 BRCA1 RNA-seq track** (`GeneMaskLFCScorer`) so all downstream metrics are fully reproducible without MAD normalization.

## Run

```bash
conda activate alphagenome2                       # ALPHAGENOME_API_KEY in <repo>/.env or ~/.env
python run_raw_tracks.py                          # scores all 19,541 calls -> results/raw_tracks_alphagenome1_api.tsv
python ../evaluate_raw.py --model alphagenome1_api
```

## Outputs (`results/`)

| File | Contents |
|---|---|
| `raw_tracks_alphagenome1_api.tsv` | 19,541 calls × 371 unnormalized BRCA1 RNA-seq track scores |
| `raw_scores_alphagenome1_api.tsv` | Unnormalized mean across all 371 tracks per `call_id` |
| `per_call_rel_change_alphagenome1_api.tsv` | Per-call baseline $s_0$, shifted score $y$, and relative change (%) |
| `subgroup_metrics_raw_alphagenome1_api.tsv` | Per-subgroup × condition × shift-family median/IQR relative change (%) and Spearman $\rho$ |
| `metrics_raw_alphagenome1_api.json` | Full structured summary JSON |
| `provenance_raw_tracks.json` | Client/model version, scorer, and run metadata |
| `errors_raw_tracks.tsv` | Failed call log (0 errors on full run) |

Note: `Interval.shift()` defaults to `use_strand=True`, so `run_raw_tracks.py` resizes and shifts on the strandless interval and applies `strand` last, matching `win_start`/`win_end` in `../data/calls.tsv`.
