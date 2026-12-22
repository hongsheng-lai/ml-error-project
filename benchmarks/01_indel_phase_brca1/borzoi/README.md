# Benchmark 01 — Borzoi arm

Borzoi scored on the same 1,992 ClinVar *BRCA1* variants and the same input-representation shifts as
the AlphaGenome arms. The scorer itself lives in [`models/borzoi`](../../../models/borzoi); this
directory holds the manifest builders and the analysis.

| File | Role |
|---|---|
| `manifests/01_manifest.py` | core manifest (all window offsets, W = 524,288) and the replicate manifest |
| `manifests/02_brca1_exons.py` | MANE *BRCA1* exons from GENCODE v46; asserts every exon sits inside the predicted region for every call |
| `manifests/03_manifest_rc.py` | reverse-strand panel |
| `manifests/03_manifest_gap.py` | the benchmark-01 conditions this arm's original run did not cover, taken verbatim (same `var_idx`, `pos`, `ref`, `alt`, `strand`) from `../data/calls.tsv`, with only the window start recomputed at this model's W, plus `offset0_arch`, the baseline re-scored on the same stack |
| `analysis.py`, `checks.py` | the numbers (window-phase profile, the 2-adic period test, averaging panels) and the input-alignment checks |

## Reproduce

```bash
mkdir -p data results logs run && cd <this arm's working directory>
cp ../../../models/reference/{brca1_exons.tsv,grch38_chr17_41.5-44.7M.fa.gz} data/
cp ../../../models/borzoi/{run_borzoi.py,borzoi_targets_human.txt} .
python manifests/01_manifest.py
python manifests/02_brca1_exons.py <gencode.v46.annotation.gtf.gz.feather>
python manifests/03_manifest_rc.py
python manifests/03_manifest_gap.py . 524288
python run_borzoi.py --check                               # CPU: build every call, assert alignment
sbatch --array=0-7 ../../../models/borzoi/borzoi.sbatch --nshards 8
python ../../../models/collect_logsed_scores.py --mode gap --results results/gap \
    --manifest data/manifest_gap.tsv --model borzoi --out results/gap_borzoi.tsv
python analysis.py && python checks.py
```

`03_manifest_gap.py` takes the working directory and the model's input window W as its two
arguments. Weights come from `johahi/borzoi-replicate-{0..3}`; the launchers' cluster paths are
site-specific and must be adapted.
