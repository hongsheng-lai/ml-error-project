# Borzoi scorer (BRCA1)

Local (non-API) arm used by Benchmark 01 and Benchmark 02. Weights
`johahi/borzoi-replicate-{0..3}` through `borzoi-pytorch`; input window W = 524,288 bp, of which
Borzoi predicts the middle 196,608 bp as 6,144 bins of 32 bp.

| File | Role |
|---|---|
| `run_borzoi.py` | the scorer: builds each call's REF/ALT windows, stitches indels, reverse-complements on request, and writes `shard_*/part_*.npz` with one logSED per RNA track |
| `borzoi.sbatch`, `arch_run.sh` | Slurm launchers (Rockfish and ARCH respectively); **cluster-specific paths, adapt before use** |
| `build_arch.sh` | builds the GPU environment the launchers expect |
| `borzoi_targets_human.txt` | the Borzoi target table, for selecting RNA tracks |

## Score

One manifest row = one call = REF vs ALT at window start `win_start`, read out over the bins
overlapping the 23 exons of the MANE Select *BRCA1* transcript, per RNA-seq track:

    logSED_t = log2(sum_bins alt_t + 1) - log2(sum_bins ref_t + 1)

with predictions untransformed exactly as `baskerville.dataset.untransform_preds_borzoi` (scale,
soft-clip, ^(4/3), rescale) and bfloat16 autocast, as the AlphaGenome runs use. Each sequence is its
own batch-1 forward pass, so a prediction never depends on what it was batched with. The reported
scalar is the raw mean over tracks, produced by `../collect_logsed_scores.py`.

**Indel stitching** (`stitch=1`), as baskerville's `snps.py --indel_stitch`: the longer allele is
predicted a second time with its window moved by |d| bp, d = len(alt) − len(ref), which puts every
base downstream of the variant at the same window position, and so the same pooling-grid phase, as
in the other allele. Bins left of the variant bin come from the first prediction, bins from the
variant bin onward from the second. Unlike baskerville, which pads the shifted input with N, the
moved window is filled from the genome, as AlphaGenome's stitching does.

## Directory contract

The scorer and the manifest builders expect to run from a working directory holding `data/` and
`results/`:

```bash
mkdir -p run data results logs
cp ../../models/reference/{brca1_exons.tsv,grch38_chr17_41.5-44.7M.fa.gz} data/
cp ../../models/borzoi/borzoi_targets_human.txt data/
cp ../../models/borzoi/run_borzoi.py run/
python run/run_borzoi.py --check          # CPU only: builds every call and asserts REF/stitch alignment
```

`--check` needs no GPU and no weights, and is the cheapest way to verify a manifest.
