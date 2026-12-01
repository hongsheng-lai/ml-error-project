# AlphaGenome 2: shared setup

Model setup used by every benchmark's `alphagenome2_api/` arm (`benchmarks/01_indel_phase_brca1/alphagenome2_api/`,
`benchmarks/02_background_invar_brca1/alphagenome2_api/`). AlphaGenome 2 (client 2.0.0, released 2026-11-11) is
**API-only**: no weights are public, so every score comes from the hosted service.

## Setup

```bash
module load conda
conda env create -f environment/alphagenome2.yml         # once (repo root)
conda activate alphagenome2
python models/alphagenome2/check_key.py                   # confirms the key works (never prints it)
```

The key is read from `ALPHAGENOME_API_KEY` in `<repo>/.env`, then `~/.env`. Both are gitignored. Confirmed on
2026-11-22: the same key used for AlphaGenome 1 works for AlphaGenome 2.

## Files

| file | purpose |
|---|---|
| `check_key.py` | one metadata call plus one BRCA1 variant score |
| `client.py` | shared access: key loading, `get_client()`, `score_variant_cached(...)` (on-disk cache + retries), `provenance()` |
| `conditions/conditions_all.tsv` | all 2,799 reference conditions: name, ID, biosample type, RNA-seq and splice-site data quality |
| `conditions/conditions_snapshot.tsv` | raw `supported_conditions()` output, every output type |
| `conditions/snapshot_info.json` | retrieval date, client version, counts |
| `cache/` | pickled API responses keyed by request hash (gitignored; delete to force re-scoring) |

## What differs from AlphaGenome 1

- **Every call needs a condition.** `score_variant` refuses to run without either a reference condition (one
  of the 2,799 in `conditions/`) or `cell_conditioning` (your own raw single-cell UMI counts, up to 256 cells).
- **Data quality is labelled per condition and output type**: `observed`, `imputed_supported` or
  `imputed_exploratory`. Only 306 conditions have observed RNA-seq.
- **The v1 API moved** to `alphagenome.models.v1` in client 2.x. All AlphaGenome 1 scripts in this repo import from
  there, so the one `alphagenome2` env (`environment/alphagenome2.yml`) runs AlphaGenome 1 (API and open weights) too.

## Before scoring any benchmark (pre-registration)

Freeze the condition panel and the scalar score in `conditions/conditions_panel.tsv` (not yet written) before
any benchmark call is scored, following the fixed-analysis rule of benchmarks 01 and 02. Each benchmark output
records `provenance()` (client version, model version, date), because the hosted model can change without
notice.
