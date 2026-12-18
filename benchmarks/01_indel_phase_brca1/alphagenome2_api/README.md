# Benchmark 01 × AlphaGenome 2 (Hosted API)

Scores all **19,541 calls** of Benchmark 01 (`../data/calls.tsv`) through the hosted AlphaGenome 2 API (`models/alphagenome2/client.py`), paired by `call_id` with `../alphagenome1_api/`.

## Track Panel & Score

Frozen in `models/alphagenome2/conditions/conditions_panel.tsv`: condition `UBERON:0008367` (breast epithelium), `GeneMaskLFCScorer(RNA_SEQ, DIFF_MEAN)`, gene `BRCA1`, all **5 tracks**. Downstream evaluation (`../evaluate_raw.py`) averages the 5 tracks directly in raw units (no MAD normalization).

## Run

```bash
conda activate alphagenome2
sbatch step01_score.sh                            # runs run.py (cached, resumable)
python ../evaluate_raw.py --model alphagenome2_api
```

## Outputs (`output/`)

| File | Contents |
|---|---|
| `raw_tracks_alphagenome2.tsv` | 19,541 calls × 5 raw `UBERON:0008367` RNA-seq track scores |
| `raw_scores_alphagenome2_api.tsv` | Unnormalized mean across the 5 tracks per `call_id` |
| `per_call_rel_change_alphagenome2_api.tsv` | Per-call baseline $s_0$, shifted score $y$, and relative change (%) |
| `subgroup_metrics_raw_alphagenome2_api.tsv` | Per-subgroup × condition × shift-family median/IQR relative change (%) and Spearman $\rho$ |
| `metrics_raw_alphagenome2_api.json` | Full structured summary JSON |
| `provenance.json` / `errors.tsv` | Client/model version, condition panel, and error log (19,541/19,541 scored) |
