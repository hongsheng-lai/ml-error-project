# ml-error-project

Benchmarks for **errors of genomic sequence-to-function models that come from how the input is presented, not from
biology**. Examples are the window offset, the strand, the window length and how a variant is written. Each benchmark
contains the inputs (any model can be run on them), reference predictions from a published model, an evaluation
script, and the scripts that generated everything.

| # | benchmark | question | reference model |
|---|---|---|---|
| 01 | [`indel_phase_brca1`](benchmarks/01_indel_phase_brca1) | Does a variant's predicted effect depend on the window offset, and does that depend on the indel's length change? 1,992 ClinVar BRCA1 variants, 19,541 inputs | AlphaGenome (all folds) |

Quick start:
```bash
cd benchmarks/01_indel_phase_brca1
pip install numpy pandas
python evaluate.py --pred alphagenome/predictions_rna.tsv --normalize none   # AlphaGenome reference numbers
python benchmark_inputs.py --length 131072 --head 3                          # REF/ALT inputs for your model
```

## Pilot study

[`pilot_study/`](pilot_study) is a separate, self-contained study, not a benchmark: 12 BRCA1 variants
scored two ways — AlphaGenome's splicing quantile (`splice_max_q`) and DeepMind's AVI score
(`avi_phred`) — and tested against their ClinVar classification. The variant panel, class coding,
primary score and test direction were fixed in advance and are not revised. This is to verify that a sequence-to-function model can at least recover meaningful variant effect classes.

- [`pilot_study/README.md`](pilot_study) — the write-up with figures, and how to regenerate `results/`
