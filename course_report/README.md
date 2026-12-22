# Course report: background shifts in raw units, against the +128 bp floor

Analysis behind the background-shift table (Benchmark II) of the course report *Are
Sequence-to-Function Models Robust under Context Shifts for Variant Effect Predictions?*, which
evaluates four frontier S2F models — AlphaGenome 1, AlphaGenome 2, Borzoi and Cerberus — on ClinVar
*BRCA1* variants.

It reduces the 13,174 focal–background pairs of
[Benchmark 02](../benchmarks/02_background_invar_brca1) to **one quantity per control**, the median
absolute change `|s(F|B) - s(F|0)|` in each model's raw score units, and compares it with **one reference**, the
median `|D(+128 bp) - D(0)|` of [Benchmark 01](../benchmarks/01_indel_phase_brca1): the movement a
biologically neutral, grid-aligned window shift already produces in the same model.

The `+128` bp shift is one full pooling period for the three 128-bp models and four full periods for
the 32-bp Cerberus, so the pooling alignment repeats in all four and the architecture itself
predicts the score should not move. A background that moves the score no more than that is
indistinguishable from nothing happening. Everything — negative controls, positive controls and the
floor — is therefore on one scale, in raw units, with no MAD normalisation, no threshold and no
signal-free calibration arm.

## Distance ladder

Negative and positive controls are matched in distance, so that only the biology differs:

| Band | Pairs | Negative control (cannot interact) | Positive control (must interact) |
|---|---|---|---|
| same codon, 1–2 bp | P1 | `aa_unchanged`: synonymous partner, the genetic code forbids a protein change | `aa_changed`, `stop_lost`, `stop_gained` |
| near, 3–245 bp | N1 `b1`–`b3`, N3 `dose10`, N2 haplotypes | one or ten benign SNVs, a real 1000 Genomes haplotype | P2 `second_stop_near` (≤ 36 bp) |
| far, ~135 kb | N1 `b7` | one benign SNV | P2 `second_stop_far` (≥ 256 bp) |

## Run

```bash
python course_report/analysis_bg_raw.py     # -> results/bg_raw_units.json
```

Needs only `numpy` and `pandas`; every input is in this repository.

## Inputs

| Path | What it is |
|---|---|
| `../benchmarks/02_background_invar_brca1/data/{calls,pairs,focal}.tsv` | the frozen benchmark-02 dataset |
| `../benchmarks/02_background_invar_brca1/alphagenome1_api/output/raw_scores_alphagenome1_api.tsv` | AlphaGenome 1, raw gene-mask LFC averaged over 371 *BRCA1* RNA-seq tracks |
| `../benchmarks/02_background_invar_brca1/alphagenome2_api/output/raw_scores_alphagenome2_api.tsv` | AlphaGenome 2, raw, 5 breast-epithelium tracks |
| `../benchmarks/02_background_invar_brca1/borzoi/output/scores_borzoi.tsv` | Borzoi, one raw scalar per benchmark-02 call |
| `../benchmarks/02_background_invar_brca1/cerberus/output/scores_cerberus.tsv` | Cerberus, same |
| `data/floor_offset128_raw.tsv` | benchmark-01 offset 0 and +128 bp raw scores, per variant and model |

**Borzoi and Cerberus** are scored as the mean logSED over their *BRCA1* RNA tracks on the 32-bp bins
spanning the 23 exons of the MANE Select transcript, with the same composite-variant identity
s(F|B) = score(B+F) − score(B) the hosted AlphaGenome arms use. Those arms are local rather than
hosted: the scorers are in [`models/borzoi`](../models/borzoi) and
[`models/cerberus`](../models/cerberus), their manifests and results under each benchmark's own
`borzoi/` and `cerberus/` directory, and `models/collect_logsed_scores.py` reduces the per-shard
outputs to one scalar per call.

**`data/floor_offset128_raw.tsv`** gives, for each of the 1,992 benchmark-01 *BRCA1* variants and
each model, the raw score at the default window (`s_offset0`) and at the `+128` bp window
(`s_offset128`), with `var_class` marking Pathogenic SNVs, Benign SNVs, indels and MNVs. The floor
is the median |s_offset128 − s_offset0| over Pathogenic SNVs, the class every focal variant of
benchmark 02 belongs to: **1.1 / 0.9 / 2.5 / 1.6 ×10⁻³** for AlphaGenome 1 / AlphaGenome 2 / Borzoi /
Cerberus. Cerberus's `+128` bp condition was scored on a rebuilt environment (`stack = arch`), so it
is read against that environment's own re-score of offset 0 and never across the two software
stacks; the other three are `stack = original`.

## Result

Median absolute change in raw score units ×10⁻³:

```
                                             AG1  AG2   BZ   CB
+128 bp floor                                1.1  0.9  2.5  1.6
benign SNV, same codon, synonymous (1-2 bp)  3.6  2.3  3.0  2.7   <- cannot interact
benign SNV near (3-245 bp)                   1.3  1.1  2.0  1.9
benign SNV far (~135 kb)                     0.9  0.8  1.6  1.5
1000 Genomes haplotype                       1.1  0.9  1.8  1.7
ten benign SNVs within 255 bp                2.0  1.7  2.4  2.6
same codon, protein changed / stop lost      2.9  2.2  2.7  3.2   <- must interact
second stop in cis, near / far           1.6/1.0 1.2/0.9 2.2/1.8 2.2/1.7
stop removed / stop kept, sign reversal  .73/.62 .72/.57 .67/.68 .73/.61
```

At a matched 1–2 bp distance, a partner the genetic code *forbids* from mattering moves the score as
much as one it *forces* to matter, or more: 3.6 / 2.3 / 3.0 / 2.7 against 2.9 / 2.2 / 2.7 / 3.2.
What lifts the score above the floor at 1–2 bp is proximity, not the code. The response decays with
distance and is back at the floor by ~135 kb. The second stop in cis is the one control whose near
form stays above the floor while its own far counterpart falls to it, and removing the focal stop
reverses the sign of the score more often than the stop-kept control in three of the four models.
