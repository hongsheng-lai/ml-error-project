# Benchmark 02 — Borzoi arm

Borzoi scored on all 13,174 focal–background pairs of this benchmark. The scorer lives in
[`models/borzoi`](../../../models/borzoi).

| File | Role |
|---|---|
| `manifests/02_manifest_bg.py` | builds `manifest_bg.tsv` straight from this benchmark's own `../data/calls.tsv`, **keeping its `call_id`**, so the benchmark's analyses run on the result unchanged |
| `clean_bg_alone.py` | drops the background-alone calls from a results tree so they can be re-scored at the gene-centred window (see below) |
| `output/scores_borzoi.tsv` | the arm's result: one raw score per call, `call_id, score`, the mean logSED over Borzoi's *BRCA1* RNA tracks |

## Window placement

A focal call is centred on its focal variant, so a pair and its baseline share one window and the
change is a difference at a fixed window. A *background-alone* call cannot use that rule: the
backgrounds reach 130 kb outside *BRCA1*, and Borzoi predicts only the middle 196,608 bp of its
input, so a window centred on a distant background would leave part of the gene outside the
predicted region. Those calls are centred on the gene instead, which is what s(B alone) is read over
anyway; the few whose own variant then falls outside the predicted region are dropped, and they feed
only the secondary "is this background inert for the model" filter, never a reported comparison.
`clean_bg_alone.py` exists because the first run used the old rule.

## Reproduce

```bash
mkdir -p data results logs run && cd <this arm's working directory>
cp ../../../models/reference/{brca1_exons.tsv,grch38_chr17_41.5-44.7M.fa.gz} data/
cp ../../../models/borzoi/{run_borzoi.py,borzoi_targets_human.txt} .
python manifests/02_manifest_bg.py . 524288           # <working dir> <input window W>
sbatch --array=0-7 ../../../models/borzoi/borzoi.sbatch --nshards 8 \
    --manifest data/manifest_bg.tsv --out results/bg
python ../../../models/collect_logsed_scores.py --mode scores --results results/bg \
    --out output/scores_borzoi.tsv
```

The score table is then read by [`course_report/analysis_bg_raw.py`](../../../course_report).
