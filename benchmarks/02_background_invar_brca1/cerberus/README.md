# Benchmark 02 — Cerberus arm

Cerberus scored on all 13,174 focal–background pairs of this benchmark. The scorer lives in
[`models/cerberus`](../../../models/cerberus).

| File | Role |
|---|---|
| `manifests/02_manifest_bg.py` | builds `manifest_bg.tsv` straight from this benchmark's own `../data/calls.tsv`, **keeping its `call_id`**, so the benchmark's analyses run on the result unchanged |
| `clean_bg_alone.py` | drops the background-alone calls from a results tree so they can be re-scored at the gene-centred window (see below) |
| `output/scores_cerberus.tsv` | the arm's result: one raw score per call, `call_id, score`, the mean logSED over Cerberus's *BRCA1* RNA tracks |

## Window placement

A focal call is centred on its focal variant, so a pair and its baseline share one window and the
change is a difference at a fixed window. A *background-alone* call cannot use that rule: the
backgrounds reach 130 kb outside *BRCA1*, so a window centred on a distant background pushes part of
the gene towards the edge of the input. Those calls are centred on the gene instead, which is what
s(B alone) is read over anyway, and the same rule is applied to both local arms so that the two are
built identically. Cerberus predicts all 24,576 bins of its 786,432 bp window, so unlike the Borzoi
arm no background-alone call has to be dropped for falling outside a predicted region.
`clean_bg_alone.py` exists because the first run used the old rule.

## Reproduce

```bash
mkdir -p data results logs run && cd <this arm's working directory>
cp ../../../models/reference/{brca1_exons.tsv,grch38_chr17_41.5-44.7M.fa.gz} data/
cp ../../../models/cerberus/{run_cerberus.py,cerberus_targets_human.txt} .
python manifests/02_manifest_bg.py . 786432           # <working dir> <input window W>
salz gpu submit --sbatch "--array=0-3 --time=3:00:00" ../../../models/cerberus/arch_run.sh \
    data/manifest_bg.tsv results/bg
python ../../../models/collect_logsed_scores.py --mode scores --results results/bg \
    --out output/scores_cerberus.tsv
```

The score table is then read by [`course_report/analysis_bg_raw.py`](../../../course_report).
