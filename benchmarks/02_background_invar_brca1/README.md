# Benchmark 02: Background Invariance vs. Epistasis (BRCA1)

A variant's predicted effect should remain invariant when unrelated benign variants sit in its genetic background, and should shift when a background variant mechanistically interacts with it. This benchmark evaluates **1,497 focal BRCA1 SNVs** across **13,174 focal–background pairs** (17,935 calls + 150 determinism replicates) organized into **6 tiers**:

| Tier | Role | Structure | Pairs |
|---|---|---|---:|
| **N1** | Null control | Single benign background SNV across 7 distance bands (`b1`–`b7`, 2 bp–135 kb) | 6,066 |
| **N2** | Null control | Common phased 1000 Genomes BRCA1 haplotypes (`hap1`–`hap3`) | 2,718 |
| **N3** | Null control | Multi-variant benign dose (`dose1`, `dose3`, `dose10`) within 255 bp | 2,575 |
| **P1** | Positive control | Same-codon cis-MNV (`stop_lost`, `stop_kept`, `aa_changed`, `aa_unchanged`, `stop_gained`) | 625 |
| **P2** | Positive control | Second premature stop codon (`second_stop_near`, `second_stop_far`) | 1,084 |
| **L1** | Descriptive | ClinVar-observed adjacent clinical MNVs split into symmetric `(focal, bg)` pairs | 106 |

**Models:** Hosted **AlphaGenome 1 API** (`alphagenome1_api/`, 371 BRCA1 RNA-seq tracks) and **AlphaGenome 2 API** (`alphagenome2_api/`, 5 breast-epithelium tracks). Because the hosted APIs score ALT against GRCh38, length-preserving SNV backgrounds are sent as composite variants using the exact identity $s(F \mid B) = \text{score}(B + F) - \text{score}(B)$. All metrics are computed in unnormalized raw score units by `evaluate_raw.py` (no MAD normalization). Two further arms are local rather than hosted: **Borzoi** (`borzoi/`, W = 524,288 bp, `johahi/borzoi-replicate-{0..3}`) and **Cerberus** (`cerberus/`, W = 786,432 bp, pooling to 32 bp instead of 128 bp), both scored as the mean logSED over their *BRCA1* RNA tracks on the MANE Select exon bins; their scorers live in [`models/`](../../models) and each arm directory holds the manifest builders, the analysis and the resulting per-call scores.

## Directory Layout

- `data/` — `focal.tsv`, `backgrounds.tsv`, `pairs.tsv`, `calls.tsv`, `processed/clinvar_brca1.tsv`, `inputs/` (and gitignored `raw/` ClinVar + 1000G downloads), `floor_offset128_raw.tsv` (benchmark-01 offset 0 and `+128 bp` raw scores per variant and model)
- `scripts/` — `01_survey_clinvar.py`, `02_build_dataset.py`
- `results/` — dataset build metadata (`clinvar_survey.json`, `dataset_summary.json`)
- `evaluate_raw.py` — MAD-free evaluator writing `raw_scores_*`, `per_pair_rel_change_*`, `tier_metrics_raw_*`, and `metrics_raw_*.json`
- `analysis_bg_raw.py` — the four-model background-shift readout against the `+128 bp` floor (below), writing `results/bg_raw_units.json`
- `alphagenome1_api/` & `alphagenome2_api/` — `run.py`, `step01_score.sh`, `output/` (raw tracks + raw metrics), `figures/` (gitignored)
- `borzoi/` & `cerberus/` — the local arms: `manifests/02_manifest_bg.py`, `clean_bg_alone.py`, `output/scores_<model>.tsv` (one raw score per call); scorers in [`models/`](../../models)
- `bp_tracks_6pairs/` — full 1-Mb window base-pair RNA-seq coverage tracks cropped to the BRCA1 MANE span (`chr17:43044294–43125364`, 81,070 bp) for 6 representative pairs (one per tier: `p01948`, `p08805`, `p08202`, `p11379`, `p12080`, `p13078`)

## Reproduce

```bash
conda activate alphagenome2                       # environment/alphagenome2.yml; API key in <repo>/.env

# 1. Build dataset (requires data/raw/ ClinVar 2026-10-04 + phased 1000G chr17 BRCA1 VCF)
python scripts/01_survey_clinvar.py
python scripts/02_build_dataset.py

# 2. Score raw tracks via hosted APIs (Slurm, cached & resumable)
cd alphagenome1_api && sbatch step01_score.sh && cd ..
cd alphagenome2_api && sbatch step01_score.sh && cd ..

# 3. Compute MAD-free raw metrics across all 6 tiers (13,174 pairs)
python evaluate_raw.py --model alphagenome1_api
python evaluate_raw.py --model alphagenome2_api

# 4. Fetch 1-Mb base-pair coverage tracks for the 6 representative pairs
cd bp_tracks_6pairs && python fetch_bp_tracks.py && cd ..

# 5. Local arms: build the manifest from this benchmark's own calls, score on GPU, reduce to
#    one raw score per call (see borzoi/README.md, cerberus/README.md for the directory contract)
cd borzoi && python manifests/02_manifest_bg.py . 524288
sbatch --array=0-7 ../../../models/borzoi/borzoi.sbatch --nshards 8 \
    --manifest data/manifest_bg.tsv --out results/bg
python ../../../models/collect_logsed_scores.py --mode scores --results results/bg \
    --out output/scores_borzoi.tsv && cd ..

# 6. Four-model background-shift readout against the +128 bp floor
python analysis_bg_raw.py
```

## Background shifts against the +128 bp floor (`analysis_bg_raw.py`)

`analysis_bg_raw.py` reduces the 13,174 pairs to **one quantity per control**, the median absolute
change `|s(F|B) - s(F|0)|` in each model's raw score units, and compares it with **one reference**,
the median `|D(+128 bp) - D(0)|` of [Benchmark 01](../01_indel_phase_brca1): the movement a
biologically neutral, grid-aligned window shift already produces in the same model. `+128` bp is one
full pooling period for the three 128-bp models and four full periods for the 32-bp Cerberus, so the
pooling alignment repeats in all four and the architecture itself predicts the score should not
move. A background that moves the score no more than that is indistinguishable from nothing
happening. No MAD normalisation, no threshold, no signal-free calibration arm.

Negative and positive controls are read in matched distance bands, so that only the biology differs:

| Band | Negative control (cannot interact) | Positive control (must interact) |
|---|---|---|
| same codon, 1–2 bp | `P1 aa_unchanged`: synonymous partner, the code forbids a protein change | `P1 aa_changed`, `stop_lost`, `stop_gained` |
| near, 3–245 bp | `N1 b1`–`b3`, `N3 dose10`, `N2` haplotypes | `P2 second_stop_near` (≤ 36 bp) |
| far, ~135 kb | `N1 b7` | `P2 second_stop_far` (≥ 256 bp) |

Result (`results/bg_raw_units.json`), median absolute change in raw score units ×10⁻³:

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
much as one it *forces* to matter, or more. What lifts the score above the floor at 1–2 bp is
proximity, not the code. The response decays with distance and is back at the floor by ~135 kb. The
second stop in cis is the one control whose near form stays above the floor while its own far
counterpart falls to it, and removing the focal stop reverses the sign of the score more often than
the stop-kept control in three of the four models.

The floor table `data/floor_offset128_raw.tsv` records, per variant and model, the raw score at the
default window and at `+128` bp, with a `stack` column: Cerberus's `+128 bp` was scored on the
rebuilt environment and is therefore paired with that environment's own re-score of offset 0, never
with a baseline from the other software stack.
