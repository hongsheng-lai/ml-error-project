# BRCA1 × AlphaGenome: pilot results

**Run date:** 19 October 2026 · **Client:** `alphagenome` 0.10.0 · **Model:** hosted server default · **Window:** 1,048,576 bp (2^20)

---

## Reproducing this report

### Environment

```bash
conda create -n AlphaGenome python=3.11 -y && conda activate AlphaGenome
pip install alphagenome pandas numpy scipy matplotlib python-dotenv pyarrow pyfaidx
```

Put the API key in `~/.env`, outside this repository:

```
ALPHAGENOME_API_KEY=...
```

It is read with python-dotenv and is never printed, logged or written to any output.

Step 1 checks every REF allele against hg38 using the UCSC REST API. To use a local FASTA instead,
set `HG38_FASTA=/path/to/hg38.fa` and it will be read with pyfaidx.

### Run, in order

```bash
conda activate AlphaGenome
python src/qc_ref_check.py        # step 1 — REF check against hg38, hard stop on mismatch
python src/score_alphagenome.py   # step 2 — Experiment 1
python src/score_avi.py           # step 3 — Experiment 2
python src/stats.py               # step 4 — all tests (~25 min; permutations dominate)
python src/plot.py                # step 5 — figures
```

The scripts take no arguments and resolve every path from their own location, so they run from any
working directory. Each step reads the previous step's output from `results/`, so the order matters.

### Determinism

Seeds are fixed in `src/common.py` — Spearman permutations 0 (200,000 draws), Jonckheere–Terpstra 1
(50,000), bootstrap 2 (10,000) — so `results/` is fully regenerable. The hosted model is itself
deterministic: scoring was run twice in separate sessions and all 449,295 track scores were
bit-identical (section 2).

### Fixed analysis

The variant panel, the ClinVar class coding, the primary score and the one-sided test direction were
fixed in advance and are not revised after seeing results. Anything unexpected is reported rather
than corrected; see section 6 for where the code had to depart from the plans.

### Files

| File | Content |
|---|---|
| `data/variants.csv` | The 12-variant panel |
| `results/qc_ref_check.csv` | REF-vs-hg38 check, one row per variant |
| `results/alphagenome_scores_long.parquet` | Experiment 1, every track score unfiltered (449,295 rows) |
| `results/variant_scores.csv` | Experiment 1, one row per variant |
| `results/avi_scores.csv` | Experiment 2, one row per variant incl. all 18 `fi_*` features |
| `results/stats.csv` | All tests, both experiments, all sensitivity runs |
| `results/comparison.csv` | Cross-experiment agreement and mean feature importance by class |
| `results/run_info.json` | Date, client and model version, window length, scorer list |
| `results/fig1–3` | Figures, `.pdf` and `.png` |

---

## Summary

Twelve BRCA1 variants were scored two ways and each score tested against ClinVar class. Both experiments give the same answer: **the scores rise with ClinVar class (one-sided permutation p ≈ 0.016) and separate pathogenic from benign perfectly (AUROC = 1.00)** on the ten-variant primary set.

| | Experiment 1 — `splice_max_q` | Experiment 2 — `avi_phred` |
|---|---|---|
| Spearman ρ (95% CI) | 0.70 (0.64 – 0.83) | 0.70 (0.64 – 0.82) |
| Permutation p, one-sided | **0.0158** | **0.0157** |
| Kendall τ-b (p) | 0.479 (0.036) | 0.479 (0.036) |
| Jonckheere–Terpstra p | 0.0436 | 0.0457 |
| AUROC (95% CI) | **1.00** (1.00 – 1.00) | **1.00** (1.00 – 1.00) |
| Mann–Whitney p | 0.0040 | 0.0040 |
| n | 10 | 10 |

ΔAUROC (AVI − splice) = 0.00, bootstrap CI [0.00, 0.00]. Agreement between the two scores: Spearman ρ = 0.89 (p = 0.0005).

Three caveats carry the weight of this report, and each is developed below: the quantile scale is **saturated**, ρ is **held down by within-side ordering** rather than by any benign/pathogenic confusion, and AVI's result on this panel comes from **AlphaGenome's own splicing feature**, not from AlphaMissense.

---

## 1. Design

The panel is 12 BRCA1 variants: 10 for the primary test (5 pathogenic-side, 5 benign-side), one frameshift kept as a labelled blind-spot control, and one VUS. ClinVar class is treated as an ordinal axis, coded Benign 0 → Likely benign 1 → Likely pathogenic 2 → Pathogenic 3. The VUS sits outside that scale and is excluded from every test; the frameshift is excluded from the primary set and reported as a sensitivity run.

The primary set has **n = 10**, distributed 3 Benign / 2 Likely benign / 1 Likely pathogenic / 4 Pathogenic. The analysis — panel, coding, primary score, and the one-sided direction (scores should *rise* with class) — was fixed in advance of scoring and was not changed afterwards.

Two scores were tested, each pre-specified:

- **Experiment 1, `splice_max_q`:** the largest splicing effect AlphaGenome predicts for BRCA1 — max |quantile score| over `SPLICE_SITES`, `SPLICE_SITE_USAGE` and `SPLICE_JUNCTIONS`, restricted to `gene_name == "BRCA1"`.
- **Experiment 2, `avi_phred`:** DeepMind's AlphaGenome Variant Impact score on a PHRED-scaled genome-wide rank. AVI combines 10 AlphaGenome modality features with AlphaMissense, three VEP loss-of-function flags and two conservation scores, so it is **not** a pure AlphaGenome readout.

The primary test for both is a one-sided Spearman ρ with a Monte Carlo permutation p (200,000 permutations, fixed seed). Kendall τ-b, Jonckheere–Terpstra, Mann–Whitney with AUROC, and within-class bootstrap CIs are supporting.

## 2. Quality control

Every REF allele was confirmed against hg38 at its 1-based position via the UCSC REST API. **All 12 matched** (`results/qc_ref_check.csv`). This is the check that catches alleles copied from c. notation without complementing — BRCA1 is on the minus strand, so every genomic allele here is the complement of the coding-notation allele.

Two further controls passed:

- **Sanity check.** v01 (`c.212+1G>A`, a canonical splice donor) was scored alone first. Its BRCA1 splice outputs came back at |quantile| ≈ 1.0, confirming the strand and alleles.
- **Repeatability.** The full 12-variant scoring was run twice in separate sessions. All 449,295 track scores were **bit-identical**, confirming the hosted model is deterministic and no model version change intervened.

## 3. Experiment 1 — AlphaGenome's splicing score

![Figure 1: AlphaGenome splicing score vs ClinVar class](results/fig1_alphagenome_vs_clinvar.png)

**Figure 1. (A)** One point per variant, ClinVar class on x. Filled circles are splice-region variants, open squares other consequences, the open triangle the frameshift blind-spot control, grey the VUS. Short bars mark class medians. **(B)** Max |quantile score| for BRCA1 in each of the four relevant outputs, rows sorted by class then score.

The ordering is what the design hoped for: every pathogenic-side variant outranks every benign-side variant, giving AUROC = 1.00 and Mann–Whitney p = 0.0040 — the smallest p attainable with 5 versus 5 at this design (1/252). The primary test gives ρ = 0.70, permutation p = 0.0158.

### The quantile scale is saturated

Panel A plots `ag_rank` rather than `splice_max_q` directly, and the reason matters for how every number here should be read. **Every variant in the panel — benign included — has `splice_max_q` ≥ 0.98:**

| Variant | Class | `splice_max_q` | max abs raw |
|---|---|---|---|
| v04 `c.5194-12G>A` | Pathogenic | 1.000000 | 7.12 |
| v05 `c.4986+5G>C` | Likely pathogenic | 1.000000 | 6.62 |
| v02 `c.135-1G>T` | Pathogenic | 0.999999 | 5.52 |
| v03 `c.213-12A>G` | Pathogenic | 0.999994 | 3.66 |
| v01 `c.212+1G>A` | Pathogenic | 0.999988 | 2.98 |
| v12 `c.4096+3A>G` | VUS | 0.9999835 | 2.62 |
| v11 `c.2612C>T` | Benign | 0.998971 | 0.42 |
| v10 `c.5075-53C>T` | Benign | 0.998455 | 0.38 |
| v06 `c.5266dup` | Pathogenic (frameshift) | 0.997759 | 0.18 |
| v07 `c.5274A>G` | Likely benign | 0.997255 | 0.20 |
| v09 `c.4308T>C` | Benign | 0.991366 | 0.09 |
| v08 `c.5332+15G>C` | Likely benign | 0.983691 | 0.05 |

Taking a maximum over several hundred tracks lands in the extreme tail of the common-variant background by construction, so a quantile near 1 is the expected result for *any* variant, not evidence of a splicing effect. The useful signal survives only in the fifth decimal place.

Two consequences. First, the rank-based tests are unaffected — rank order is preserved, and the pre-registered `ag_rank` sensitivity run reproduces the `splice_max_q` row *exactly* (ρ = 0.6992, p = 0.0158), as it must for a monotone transform. Second, the absolute quantile value should not be read as an effect size, and Panel A is plotted on ranks so the ordering is visible at all.

The raw scale, by contrast, separates cleanly and needs no special pleading: **pathogenic splice variants 2.98 – 7.12, everything else 0.045 – 0.42** — a 7-fold gap between the weakest pathogenic and the strongest benign, with no overlap.

![Figure 3: raw-scale heatmap](results/fig3_raw_scale_heatmap.png)

**Figure 3 (supplementary).** The same per-output breakdown as Figure 1B, on the raw score scale. `SPLICE_JUNCTIONS` carries essentially the whole signal, and the benign/pathogenic gap is obvious where the quantile version is flat.

### Why ρ = 0.70 and not higher

ρ = 0.70 sits well below the **0.9535** that a perfectly class-ordered score would achieve given this panel's tie structure. That gap is worth reading carefully, because it is not a benign/pathogenic failure. There are 8 discordant class pairs out of 35 untied pairs, and **every one of them falls within one side of the benign/pathogenic boundary**:

- 5 pairs on the benign side — the Likely benign variants `c.5332+15G>C` and `c.5274A>G` score *below* Benign variants, where the ordinal coding expects the reverse.
- 3 pairs on the pathogenic side — the single Likely pathogenic variant `c.4986+5G>C` outscores three of the four Pathogenic variants.

**Zero discordant pairs cross the benign/pathogenic boundary.** That is exactly why AUROC is 1.00 while ρ is 0.70: AUROC only compares across the boundary, and across the boundary the ordering is perfect. The ρ penalty is entirely a within-side effect, and at one variant per intermediate class it is barely interpretable — the LP/P distinction in ClinVar reflects *confidence* that a variant is damaging, not how much splicing it disrupts, so there is no reason AlphaGenome should order within a side at all.

### The blind-spot control behaved as predicted

The frameshift `c.5266dup` is Pathogenic but has no splice-level effect to detect: it scored 0.18 on the raw scale and ranks 4th of 12, sitting inside the benign cluster between `c.5332+15G>C` (0.05) and `c.5274A>G` (0.20). This is the documented protein-level blind spot, not a model failure. Adding it back to the test degrades the result as expected: ρ falls to 0.57 (p = 0.035) and AUROC to 0.93.

### Sensitivity runs

| Score | Set | n | ρ | p | AUROC |
|---|---|---|---|---|---|
| `splice_max_q` | primary | 10 | 0.699 | 0.0158 | 1.00 |
| `splice_max_q` | + frameshift | 11 | 0.570 | 0.0354 | 0.93 |
| `ag_rank` | primary | 10 | 0.699 | 0.0158 | 1.00 |
| `expr_max_lfc` | primary | 10 | 0.598 | 0.0374 | 0.92 |
| `any_max_q` | primary | 10 | 0.763 | 0.0078 | 1.00 |

The conclusion does not hinge on the choice of collapse rule. Expression log-fold-change is weaker, as expected for variants that disrupt splicing without changing transcript abundance much. `any_max_q` — max over every track and every gene in the window — scores *highest* of all (ρ = 0.76, p = 0.0078), which is itself a caution: at this saturation level a "does anything move" score is picking up the same extreme-tail behaviour, and its apparent advantage should not be over-read.

## 4. Experiment 2 — the AVI score

![Figure 2: AVI vs ClinVar](results/fig2_avi_vs_clinvar.png)

**Figure 2. (C)** AVI PHRED by ClinVar class, coloured by the feature that contributed most. Dashed lines mark AVI 10 (top 10% of SNVs genome-wide) and AVI 20 (top 1%). **(D)** The two experiments against each other.

AVI reproduces Experiment 1's headline numbers almost exactly: ρ = 0.70, p = 0.0157, AUROC = 1.00. The five pathogenic-side variants land at PHRED 24.8 – 33.2 (top ~0.3% of SNVs genome-wide), the benign-side at 3.0 – 20.1.

### One variant did not score

**v06 `c.5266dup` has no AVI score.** The Atlas client rejects it outright: `ValueError: Reference or alternate bases length > 1 not yet supported` — the released AVI table covers SNVs, and indel support is absent rather than merely sparse. Experiment 2 therefore ran on **11 SNVs**, 10 of them in the primary set. Because the frameshift is the only variant excluded from the primary set for other reasons, the "frameshift added back" sensitivity run is identical to the primary run for this experiment.

This is a genuine loss. The plan anticipated that if AVI *did* score the frameshift it should rank high through the loss-of-function flag, which would have been the single clearest demonstration of what AVI adds over a pure sequence model. That demonstration is unavailable here.

### What actually drove AVI

| Variant | Class | AVI PHRED | Top contributor |
|---|---|---|---|
| v02 `c.135-1G>T` | Pathogenic | 33.2 | `MERGED_SPLICING` |
| v05 `c.4986+5G>C` | Likely pathogenic | 32.9 | `MERGED_SPLICING` |
| v01 `c.212+1G>A` | Pathogenic | 28.0 | `MERGED_SPLICING` |
| v04 `c.5194-12G>A` | Pathogenic | 26.3 | `MERGED_SPLICING` |
| v12 `c.4096+3A>G` | VUS | 25.4 | `MERGED_SPLICING` |
| v03 `c.213-12A>G` | Pathogenic | 24.8 | `MERGED_SPLICING` |
| v11 `c.2612C>T` | Benign | 20.1 | `CACTUS_241_WAY` |
| v10 `c.5075-53C>T` | Benign | 14.1 | `PHASTCONS_470_WAY` |
| v07 `c.5274A>G` | Likely benign | 7.2 | `CACTUS_241_WAY` |
| v09 `c.4308T>C` | Benign | 3.8 | `MAX_ABS_DNASE` |
| v08 `c.5332+15G>C` | Likely benign | 3.0 | `MAX_ABS_DNASE` |
| v06 `c.5266dup` | Pathogenic | — | not scored |

**All five pathogenic-side variants are driven by `MERGED_SPLICING`** — AlphaGenome's own splicing feature. Mean SHAP contributions by class make the point sharper:

| Class code | mean `fi_MERGED_SPLICING` | mean `fi_ALPHAMISSENSE` |
|---|---|---|
| 0 — Benign | 0.041 | 0.011 |
| 1 — Likely benign | 0.016 | 0.000 |
| 2 — Likely pathogenic | 0.969 | 0.000 |
| 3 — Pathogenic | 0.852 | 0.000 |

AlphaMissense contributes **nothing** to any pathogenic-side variant. This is the plan's "both track ClinVar, AVI driven by splicing" outcome: on this panel AVI adds no information over Experiment 1, and its agreement with ClinVar is AlphaGenome's splicing signal arriving by a second route. ΔAUROC = 0.00 with a CI of [0.00, 0.00] — both scores separate perfectly, so there is nothing to choose between them here.

Two predictions from the plan were checked and both came out as anticipated, if by an unexpected mechanism:

- **The benign missense `c.2612C>T` does rank above the benign intronic variants** (PHRED 20.1, at the top-1% line). But its top contributor is `CACTUS_241_WAY` conservation, not AlphaMissense — this is a well-conserved position carrying a common benign polymorphism, and AVI's conservation features cannot tell those apart.
- **The benign intronic `c.5075-53C>T` is also inflated** (PHRED 14.1) by `PHASTCONS_470_WAY`, again conservation rather than any predicted molecular effect.

Both are the circularity the plan warned about: AVI was trained against gnomAD allele frequency and uses conservation, and ClinVar benign calls rest on overlapping evidence. The two highest-scoring benign variants are both conservation-driven, which is the signature of that overlap rather than of a modelling error.

### Agreement between the experiments

The two scores rank the primary set near-identically (Spearman ρ = 0.89, p = 0.0005), and on the benign side the order is *exactly* the same: `c.5332+15G>C` < `c.4308T>C` < `c.5274A>G` < `c.5075-53C>T` < `c.2612C>T`. That identity is why both experiments return the same ρ, τ-b and AUROC to four decimal places. Panel D shows the two tracking each other closely with no variant far off the trend.

## 5. What this pilot does and does not show

At n = 10 only a strong effect can reach significance, and this one did: both primary tests clear p < 0.05, and both achieve the best separation the design allows. The direction fixed in advance — scores rise with ClinVar class — is the direction observed.

What the pilot does **not** establish:

- **The bootstrap CIs are wide and the JT p-values sit just under 0.05** (0.0436 and 0.0457). A single variant moving could cross that line.
- **AUROC = 1.00 does not mean the score is perfect.** It means 5 × 5 = 25 pairwise comparisons all came out the right way, which is the ceiling this panel can report. The CI is [1.00, 1.00] only because within-class resampling cannot produce a misordering from a perfectly separated sample — it should not be read as certainty.
- **The panel was built to favour splicing.** It leans on splice-region pathogenic variants, which is what AlphaGenome is built to detect. The one variant testing the protein-level blind spot (the frameshift) failed as predicted in Experiment 1 and could not be scored at all in Experiment 2. These results say nothing about missense or protein-truncating variants generally.
- **Experiment 2 is partly circular** for the reasons set out above, and should be read as a ceiling rather than a clean test.

The natural next steps, unchanged from the plan: all 2+ star BRCA1 variants split by consequence; the Findlay et al. saturation genome editing data as a continuous ground truth; and SpliceAI / Pangolin baselines, since AlphaGenome's value is clearest as a gain over those rather than as a raw correlation.

---

## 6. Deviations from the plans

Everything below is a deviation from the written plans, recorded so the result can be audited. None of them changed the panel, the class coding, the primary score, or the one-sided direction.

**API quirks in `alphagenome` 0.10.0**

1. **`get_recommended_scorers()` silently returns an empty list.** It compares the organism argument against raw proto integers, so passing `dna_client.Organism.HOMO_SAPIENS` — the enum member its own type hint names — matches nothing and yields `[]` with no error. The fix is `Organism.HOMO_SAPIENS.value`. The pipeline filters `RECOMMENDED_VARIANT_SCORERS` directly, keeping 12 scorers after dropping the `ACTIVE` variants.
2. **`tidy_scores()` returns unserialisable objects.** `variant_id` holds the `genome.Variant` object itself (unhashable, so it breaks `groupby`) and `scored_interval` holds an `Interval`; both break the parquet write. Both are stringified. The plan's own `df["variant_id"] = v.variant_id` happens to fix the first.
3. **The plan's scoring loop reuses `df` as a loop variable**, shadowing the panel frame; renamed to `tidy`.

**AVI**

4. **The client returns no PHRED field.** `AVI_SCORE` provides a raw score in `X` and a tail quantile in `layers["quantiles"]`; there is no `avi_phred` on the wire. It is derived here as `-10·log10(1 − q)`, which reproduces the documented thresholds (v01: q = 0.99842 → PHRED 28.0, i.e. top ~0.16%). Capped at 72 because float32 quantiles cannot resolve `1 − q` below ~6×10⁻⁸.
5. **No Atlas page URL exists anywhere in the installed package.** The plan asks that AVI values be reported with each variant's Atlas link. Rather than invent a URL pattern, `avi_scores.csv` records a `variant_str` column (e.g. `chr17:43106455:C>T`) as the key from which links can be built once the pattern is known.

**Figures**

6. **Panel A plots `ag_rank` rather than `splice_max_q`.** The stats plan licenses this "if several pathogenic variants hit the quantile ceiling"; here all 12 variants did. Panel B's colour scale spans the observed range (0.47 – 1.00) instead of 0 – 1, which would have rendered uniformly flat, and cell values are printed so the fifth-decimal differences are legible. Panel D uses the same rank form on its x-axis for the same reason. No statistical test was affected by any of these — all tests run on `splice_max_q` as pre-registered.
7. **Figure 3 was added**, showing the per-output breakdown on the raw scale. It is not in the plans; it exists because the quantile-scale version of Figure 1B is uninformative under saturation.
