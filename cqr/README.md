# Conformalized quantile regression (CQR) for S2F variant scores

**Goal.** Ship each S2F variant score with a prediction interval: the range the score could take under context
shifts that should not matter (window offset, reverse complement, indel alignment), with guaranteed coverage
(default 90%), and flag predictions whose pathogenic/benign side could flip under such a shift.

```bash
conda activate alphagenome2            # sklearn, pandas
python run.py --pred alphagenome1_local            # AlphaGenome 1, local weights (benchmark 01)
python run.py --pred alphagenome1_api        # AlphaGenome 1, hosted API replay
python run.py --pred alphagenome2_api           # once benchmarks/01_indel_phase_brca1/alphagenome2_api has finished
python run.py --pred path/to/predictions.tsv --alpha 0.05 --block-bp 5000 --seeds 20
python run.py --pred alphagenome1_local --mode variant   # one interval per variant (see below)
```

## Workflow

1. **Table** (`data.py`). One row per (variant, shifted call) from benchmark 01: 1,992 ClinVar BRCA1 variants ×
   their shifted calls (17,549 rows). Target `y` = the shifted score. Features: the baseline score `s0`
   (offset 0, + strand, left-aligned), variant features (length change, frame, consequence) and shift features
   (offset mod 128, large offset, reverse strand, right-aligned). The ClinVar label is never a feature.
2. **Split** (`cqr.block_split`). Whole 2-kb genomic blocks go to train / calibration / test (60/20/20), so test
   variants are not close neighbours of training variants. Repeated over 10 random block assignments.
3. **Quantile regression** (`cqr.fit_quantiles`). Gradient-boosted quantile regression for the 5% and 95%
   quantiles of `y` on train.
4. **Mondrian calibration** (`cqr.mondrian_offsets`). On calibration, conformity score
   E = max(q_lo − y, y − q_hi); per variant group (substitution = SNV/MNV, frameshift, in-frame indel), Q_g = the
   ⌈(n+1)(1−α)⌉-th smallest E.
5. **Intervals.** [q_lo − Q_g, q_hi + Q_g] for each test call.
6. **Evaluation.** Coverage and median width per group and per shift family, against a constant-width baseline
   (s0 ± a per-group conformal quantile of |y − s0|).
7. **Unstable flag.** A threshold t on `s0` is fitted to the training variants' ClinVar labels (Youden's J). A
   test call is unstable if its interval contains t; this is compared with the real flips (y and s0 on opposite
   sides of t).

Outputs in `output/<pred>/`: `metrics.json` (mean and sd over splits), `per_seed.tsv`,
`intervals_test_seed0.tsv` (every test call with its interval and flags). Scores are in the benchmark's MAD units.

## First results (AlphaGenome 1, local weights; α = 0.1; 10 splits)

| | CQR coverage | CQR median width | constant-width coverage | constant-width width |
|---|---|---|---|---|
| all | 0.894 (sd 0.034) | 1.14 | 0.873 | 1.82 |
| substitution | 0.893 | 0.42 | 0.861 | 0.42 |
| frameshift | 0.901 | 3.72 | 0.900 | 5.62 |
| in-frame indel | 0.916 | 5.29 | 0.918 | 7.02 |

* Coverage is at target in every group; CQR is about 35% narrower than a constant width for indels because it
  learns which shifts are harmless (e.g. offsets that are multiples of 128).
* Indel intervals are ~9× wider than SNV intervals: the indel/phase failure of benchmark 01, now as a number.
* Unstable flag: 55% of test calls are flagged; 17% really flip and 98.5% of those are flagged (precision 0.31).
  The high flag rate is mostly because AlphaGenome's BRCA1 RNA score separates ClinVar classes weakly
  (train AUROC 0.62), so many variants sit near the threshold. The hosted-API replay gives the same picture.

## Variant mode (`--mode variant`): one interval per variant

The default mode gives one interval per (variant, shift). `--mode variant` gives the interval you would ship with a
score: one per variant, which must contain the scores of **all** shifts in a fixed panel at once (90%):

* panel: window offsets +1, +37, +64, +128 and reverse strand (every variant); plus right-aligned on + and −
  strand for the 691 indels whose description is ambiguous (for the others there is nothing to realign);
* quantile models of the per-variant minimum and maximum shifted score, from variant features only;
* calibration units are variants (exchangeable), E_v = max(q_lo − min y, max y − q_hi), Mondrian per group; a
  group with < 30 calibration variants is pooled with its parent (in-frame indels with frameshifts → "indel").

AlphaGenome 1, local weights, 10 splits (outputs in `output/<pred>/variant/`):

| | coverage (all shifts inside) | median width | constant-width cov / width | unstable | really flips |
|---|---|---|---|---|---|
| all (1,992) | 0.878 | 3.48 | 0.842 / 3.74 | 0.745 | 0.503 |
| substitution (925) | 0.884 | 0.59 | 0.849 / 0.72 | 0.510 | 0.142 |
| frameshift (1,012) | 0.887 | 6.07 | 0.853 / 8.99 | 1.000 | 0.885 |
| in-frame indel (55) | 0.810 | 6.99 | 0.802 / 9.12 | 1.000 | 0.765 |

Real flips (some panel shift crosses the threshold) flagged: 99.5%, precision 0.67. Every frameshift is flagged,
and 88.5% of them really do flip under at least one panel shift: for AlphaGenome 1, a frameshift's
pathogenic/benign side is essentially never robust to window phase and strand. In-frame indels are under-covered
(0.81, sd 0.14; ~11 test variants per split): the pooled guarantee holds for indels as a whole, not for this
small subgroup.

## Caveats

* Shift mode: calls of one variant are correlated, so coverage is guaranteed for an exchangeable *call*, not
  jointly for all shifts of a variant (variant mode fixes this). The sd across splits reflects the small number of 2-kb blocks in one gene.
* In-frame indels are a small group (528 calls), so their calibration quantile is noisy.
* Benchmark 02 (background shifts) is not included yet; `data.py` would need a `load_benchmark02`.
