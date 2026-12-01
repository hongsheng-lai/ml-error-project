# ml-error-project

Benchmarks for **errors of genomic sequence-to-function models that come from how the input is presented, not from
biology**. Examples are the window offset, the strand, how a variant is written and which unrelated variants sit
nearby. Each benchmark contains the inputs (any model can be run on them), per-model scores, an evaluation script,
and the scripts that generated everything. Reported models: AlphaGenome 1, AlphaGenome 2 and (planned) Borzoi.

**Note on GPN-Star:** code for GPN-Star is included (`gpn_star/` folders), but GPN-Star is not part of these benchmarks, because its model structure is drastically different (an alignment-based model that reads a few hundred base pairs, not a sequence-to-function model).

| # | benchmark | question | models |
|---|---|---|---|
| 01 | [`indel_phase_brca1`](benchmarks/01_indel_phase_brca1) | Does a variant's predicted effect depend on the window offset, strand or indel alignment, and does that depend on the indel's length change? 1,992 ClinVar BRCA1 variants, 19,541 inputs | AlphaGenome 1 and 2 |
| 02 | [`background_invar_brca1`](benchmarks/02_background_invar_brca1) | Does a variant's predicted effect move when benign variants are written into its background? 1,497 focal variants, 13,174 pairs | AlphaGenome 1 and 2 |

[`cqr/`](cqr) puts conformalized quantile regression intervals on benchmark 01 scores: a calibrated 90% range for a
variant's score under a given context shift.

Environments: `conda env create -f environment/alphagenome2.yml` (all AlphaGenome arms and CQR) and
`environment/gpnstar.yml` (the `gpn_star/` folders).
The AlphaGenome API key is read from `ALPHAGENOME_API_KEY` in `.env`.

Quick start:
```bash
cd benchmarks/01_indel_phase_brca1
python evaluate.py --pred alphagenome1_local/predictions_rna.tsv --normalize none   # AlphaGenome reference numbers
python benchmark_inputs.py --length 131072 --head 3                                # REF/ALT inputs for your model
```

## Pilot study

[`pilot_study/`](pilot_study) is a separate, self-contained study, not a benchmark: 12 BRCA1 variants
scored two ways — AlphaGenome's splicing quantile (`splice_max_q`) and DeepMind's AVI score
(`avi_phred`) — and tested against their ClinVar classification. The variant panel, class coding,
primary score and test direction were fixed in advance and are not revised. This is to verify that a sequence-to-function model can at least recover meaningful variant effect classes.

- [`pilot_study/README.md`](pilot_study) — the write-up, and how to regenerate `results/`
