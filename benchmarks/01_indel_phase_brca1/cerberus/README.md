# Benchmark 01 — Cerberus arm

Cerberus scored on the same 1,992 ClinVar *BRCA1* variants and the same input-representation shifts
as the other arms. The scorer lives in [`models/cerberus`](../../../models/cerberus); this directory
holds the manifest builders and the analysis.

Cerberus is the arm that turns the grid-period claim into a test rather than an observation: it
pools to 32 bp where AlphaGenome 1/2 and Borzoi pool to 128 bp, so its instability must recover at
a different window offset, and it does.

| File | Role |
|---|---|
| `manifests/01_manifest.py` | core and replicate manifests at W = 786,432 |
| `manifests/03_manifest_gap.py` | the benchmark-01 conditions this arm's original run did not cover, taken verbatim from `../data/calls.tsv` with only the window start recomputed at W = 786,432, plus `offset0_arch`, the baseline re-scored on the same stack |
| `analysis.py` | the window-phase period test on the 56-variant panel (128 offsets, both fold models), writing `results/phase.json` and `results/scores.tsv.gz` |

## Reproduce

```bash
mkdir -p data results logs && cd <this arm's working directory>
cp ../../../models/reference/{brca1_exons.tsv,grch38_chr17_41.5-44.7M.fa.gz} data/
cp ../../../models/cerberus/run_cerberus.py run/
python manifests/01_manifest.py
python manifests/03_manifest_gap.py . 786432
python run/run_cerberus.py --check                         # CPU: build every call, assert alignment
salz gpu submit --sbatch "--array=0-3 --time=3:00:00" ../../../models/cerberus/arch_run.sh \
    data/manifest_gap.tsv results/gap
python ../../../models/collect_logsed_scores.py --mode gap --results results/gap \
    --manifest data/manifest_gap.tsv --model cerberus --out results/gap_cerberus.tsv
python analysis.py
```

`../../../models/cerberus/verify_arch.sh` checks that a rebuilt environment reproduces the original
scores; conditions scored on the rebuilt stack are only ever compared with `offset0_arch`.
