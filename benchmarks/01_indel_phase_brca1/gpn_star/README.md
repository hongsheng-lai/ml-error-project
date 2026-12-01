# GPN-Star arm: context-shift robustness on the BRCA1 panel

**Note:** this code is included for completeness, but GPN-Star is not part of this benchmark, because its model structure is drastically different from the sequence-to-function models benchmarked here.

Scores the parent benchmark's variants with **GPN-Star** (Ye, Benegas et al.,
*Nature* 2026, `10.1038/s41586-026-11005-5`) under the same context shifts the
AlphaGenome arm uses, so the two models can be read side by side.

Read this file before running anything: one of the three axes **cannot be tested
on this model at all**, and the supported CLI **silently destroys** a second one.

---

## 1. How GPN-Star scoring works

GPN-Star is a masked language model over a **whole-genome alignment** (WGA), not
over the human sequence alone. One variant score is one forward pass:

```
window of the alignment     (L, n_species) tokens, column 0 = human ("target")
   human base at the variant position is MASKED
        |
        v
      logits at that position   ->  LLR = log P(ALT) - log P(REF)
```

A negative LLR means the alternate allele is less likely than the reference, i.e.
the site looks evolutionarily constrained. There is no REF/ALT pair of forward
passes as in AlphaGenome — one pass yields both alleles' likelihoods, because the
model is predicting the masked base.

Three human checkpoints, one per evolutionary timescale:

| checkpoint | alignment | species | paper's shorthand |
|---|---|---|---|
| `songlab/gpn-star-hg38-v100-200m` | `multiz100way` | 100 vertebrates | GPN-Star (V) |
| `songlab/gpn-star-hg38-m447-200m` | `hg38_cactus447way` | 447 mammals | GPN-Star (M) |
| `songlab/gpn-star-hg38-p243-200m` | 243-way primate | 243 primates | GPN-Star (P) |

The alignment must match the checkpoint's assembly, species set, **species order**
and timescale. Mixing them produces numbers without raising an error.

---

## 2. What is testable, and what is not

### Axis 3 (left- vs right-aligned indel): **NOT TESTABLE**

All 691 representation pairs in the parent benchmark are indels — 425 deletions
and 266 insertions. GPN-Star's VEP interface accepts **biallelic SNVs only**, and
this is intrinsic, not a software limit: the model represents sequence as a fixed
alignment with one token per reference column, so an insertion or deletion has no
representation. The paper states it directly:

> "the reliance on a fixed alignment format makes the model less suitable for
> analysing indels and structural variants"

This is worth reporting rather than hiding. A model that cannot represent an indel
cannot exhibit the left/right-alignment bug — but it also cannot be used for the
clinical task in which that bug matters. Note the same constraint applies to
`gpn ss vep` and `gpn msa vep`, so no member of the GPN family can take this axis.

### Eligible variant set

| | n |
|---|---|
| benchmark variants | 1,992 |
| **eligible (SNV)** | **906** |
| dropped: DEL | 705 |
| dropped: INS | 357 |
| dropped: MNV | 17 |
| dropped: MNV/INDEL | 7 |

Eligible by category: Nonsense 542, Benign SNV 150, Splice 113, Missense 72,
Other SNV 29. The parent benchmark's headline classes (Frameshift indel 693,
Benign indel 253, Other indel 140) are **entirely absent** — so this arm measures
robustness on the control classes only. In the AlphaGenome arm those are the
classes that were *already* near-invariant (pathogenic SNV: ρ 0.964 under strand,
0.962 at offset +1). Keep that in mind when comparing: a flat GPN-Star result is
not evidence of superior robustness unless the AlphaGenome numbers are restricted
to the same 906 SNVs.

### Axis 2 (reverse strand): testable, but **not through the CLI**

`gpn star vep` reports, per the docs, "the raw, uncalibrated alternate-minus-
reference log-likelihood ratio **averaged over forward and reverse-complement
sequence orientations**." In `gpn/star/inference.py`:

```python
return (llr_fwd + llr_rev) / 2
```

The published score is therefore reverse-complement-symmetric **by construction**.
Running the CLI on a forward and a reverse window would return ρ = 1.000 and
measure nothing. `gpn_star_scorer.py` exists to bypass that averaging and return a
single-orientation LLR; `strand="avg"` recovers the CLI's value, and
`analyze.py` asserts that it does.

### Axis 1 (window offset): testable, with a changed meaning

The CLI centres the window on the variant and exposes no offset:

```python
pos = positions - 1
start = pos - window_size // 2
end   = pos + window_size // 2
```

`gpn_star_scorer.window()` reimplements this with a `shift` argument. But the
**scale is completely different** from AlphaGenome:

| | AlphaGenome | GPN-Star |
|---|---|---|
| window | 1,048,576 bp | even, ≤ 1,536 (`max_position_embeddings`) |
| resolution | 128-bp down-sampled grid | one token per alignment column |
| position encoding | convolutional / U-Net | rotary (relative), RoFormer-based |
| offset +100,000 | valid | **impossible** |

Two consequences:

1. The benchmark's `+100000` offset is dropped — it exceeds any GPN-Star window by
   two orders of magnitude. `|shift|` must stay below `window_size // 2` or the
   variant leaves the window entirely.
2. An offset here is a much larger *fractional* perturbation. At `window_size=512`,
   a +128 shift discards a quarter of the context, whereas for AlphaGenome +128 was
   0.01% of the window and a whole period of the down-sampling grid.

**A prediction worth stating in advance.** AlphaGenome's phase effect comes from a
128-bp down-sampling grid: moving the variant between grid cells changes which
pooled bin it lands in, which is why the damage followed the 2-adic valuation of τ.
GPN-Star has **no down-sampling** — it is a RoFormer with rotary position
embeddings and one token per column, so it is translation-equivariant in its
position encoding. The mechanism that produces AlphaGenome's parity signature is
architecturally absent. The honest expectation is therefore that axis 1 shows a
smooth decay with |τ| (as context is traded away) and **no parity or
power-of-two structure**. If a parity signature does appear, that is a genuine
finding and not a replication.

Note also: `time_enc="fire_1"` in the config is **not** a sequence position
encoding — `FIRETimeBias` is applied to phylogenetic distance. The sequence axis
uses rotary embeddings (`rotary_value`, `RoFormerSinusoidalPositionalEmbedding`).

---

## 3. Setup

### Environment (manual, once, on a login node)

The env is always built by hand from `<repo>/environment/gpnstar.yml`; no job script creates it.

```bash
module load conda
conda env create -f ../../../environment/gpnstar.yml   # creates env `gpnstar`
conda activate gpnstar
python -c "import torch, transformers, gpn; from gpn.star.data import GenomeMSA; print(torch.__version__, transformers.__version__)"
```

Pins: python 3.13, `gpn[inference]==0.9.0`, `transformers==5.15.0`, `torch==2.9.1+cu126`,
`huggingface-hub>=1.5` (for `hf`), `pigz`, `matplotlib` (figures). To rebuild: `conda env remove -n gpnstar` and create again.
The step scripts activate `gpnstar` themselves (name set in `config.sh`).

### The alignment is the expensive part

Inference needs a local Zarr store; the CLI deliberately never downloads it. The
public vertebrate alignment is ~**42 GB compressed** and more once extracted:

```bash
hf download songlab/multiz100way-pigz 99.zarr.tar.gz \
  --repo-type dataset \
  --revision 6a9d42a35e7debbba845979dea6064f14d5cb3f9 \
  --local-dir .

echo '4dad7da04db9c804032c0c4c7bbefea58f694fc911e962d28c8df87f356ce4ad  99.zarr.tar.gz' \
  | sha256sum --check
unpigz --stdout 99.zarr.tar.gz | tar -xf -
```

Arrange it under the layout the package expects — the numeric directory name is
the **total** species count including human, and it is significant even when
`all.zarr` is a symlink:

```
/data/multiz100way/
└── 100/
    └── all.zarr/      <- the extracted 99.zarr
```

The scripts here take `--msa-path /data/multiz100way/100/all.zarr` (the store
itself, which is what `GenomeMSA` wants). The `gpn` CLI instead takes the parent
`/data/multiz100way`.

### Chromosome naming

The published archive uses bare names (`17`), our variant table uses `chr17`. The
docs warn explicitly against silently adding or stripping the prefix, so
`GPNStarScorer.resolve_chrom()` resolves it against the store's own keys once and
raises with the available names if neither form matches.

### A cheap shortcut for validating the pipeline

`songlab/gpn-star-scores` publishes precomputed genome-wide scores for all human
SNVs. Those are the **default-window, orientation-averaged** values, so they
should match this arm's `cli_avg` condition. Comparing a handful is a good check
that the window, masking and tokenization are right before you commit to a full
run.

---

## 4. Workflow

Each step is a Slurm batch script in this directory, numbered in execution order. Submit them by hand,
**from this directory** (they read `config.sh` and write `logs/` relative to it):

```bash
cd benchmarks/01_indel_phase_brca1/gpn_star
mkdir -p logs                                          # Slurm will not create it

sbatch step01_download_msa.sh                          # shared: 42 GB -> /fastscratch/myscratch/$USER/gpn_star/multiz100way/100/all.zarr
sbatch step02_check_setup.sh                           # gpu: 5-forward-pass preflight (after step01)
sbatch --time=01:00:00 step03_run_shifts.sh --limit 200   # gpu: rate trial
sbatch step03_run_shifts.sh                            # gpu: full run, resumes after the trial
sbatch step04_analyze.sh                               # shared: -> metrics_gpn_star.json
```

Panel reproducibility was verified once on JHPCE (2026-11-01, job 36824173): `build_panel.py` output is
byte-identical to the shipped TSVs, so that check is no longer a step. To queue a step behind another, add `--dependency=afterok:<jobid>`. Never queue two step03 jobs at once:
both append to `output/scores_gpn_star_512bp.tsv`. Logs: `logs/<job-name>_<jobid>.out|.err`. Step 3 defaults to job name
`gpn_step03_512bp`; the 128-bp command below overrides it with `gpn_step03_128bp`.

| step | wraps | partition | output |
|---|---|---|---|
| `step01_download_msa.sh` | `hf download`, `sha256sum`, `unpigz \| tar` | shared | `all.zarr` in fastscratch |
| `step02_check_setup.sh` | `check_setup.py` | gpu | `setup OK` |
| `step03_run_shifts.sh` | `run_shifts.py` | gpu | `output/scores_gpn_star_512bp.tsv`, `output/errors_gpn_star_512bp.tsv` |
| `step04_analyze.sh` | `analyze.py` | shared | `metrics_gpn_star.json` |

Shared paths and settings (scratch root, store path, model id, archive revision and checksum) live in
`config.sh`. Override any of them by exporting the variable before `sbatch`.

| file | role |
|---|---|
| `config.sh` | settings sourced by every step script |
| `gpn_star_scorer.py` | one forward pass with `shift` and `strand` exposed |
| `build_panel.py` | variants.tsv → eligible SNV panel + call manifest |
| `check_setup.py` | preflight; also asserts `avg == mean(fwd, rev)` |
| `run_shifts.py` | executes the manifest, resumable, NaN-on-error |
| `analyze.py` | offset/strand agreement per category, MAD-normalized |

---

## 5. Window size and checkpoint used

**Window size.** The original run uses 512 bp. The paper's Supplementary Methods
(printed pp. 8–9) specify 128 bp for the human vertebrate model and 256 bp for
human mammal/primate models; inference uses the training context length.
[Supplementary Information](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41586-026-11005-5/MediaObjects/41586_2026_11005_MOESM1_ESM.pdf).

The separate 128-bp experiment preserves the original 512-bp files. It uses the
same 906-variant panel, with offsets +1, +4, +16, +28, +37, +51, baseline, reverse
strand, and orientation average (8,154 calls). Larger offsets are excluded by
`build_panel.py` to keep the variant inside the window.

```bash
python build_panel.py --window-size 128 --out data/calls_gpn_star_128bp.tsv --panel-out /tmp/panel_gpn_star_128bp.tsv
cmp data/panel_gpn_star.tsv /tmp/panel_gpn_star_128bp.tsv
sbatch --job-name=gpn_step03_128bp step03_run_shifts.sh --calls data/calls_gpn_star_128bp.tsv --out output/scores_gpn_star_128bp.tsv --errors output/errors_gpn_star_128bp.tsv
```

Keep the calls and scores paired when analyzing this run:

```bash
sbatch step04_analyze.sh --calls data/calls_gpn_star_128bp.tsv --scores output/scores_gpn_star_128bp.tsv --json metrics_gpn_star_128bp.json
```

Call IDs restart in each manifest, so each window size must use its own score file.

**Which checkpoint.** `v100` is the one with a documented, checksummed public
alignment, so it is the cheapest to run. If you want the paper's best
pathogenicity numbers that is GPN-Star (M), which needs the 447-way mammalian
alignment instead.

---

## 6. Comparability caveat, stated once

This arm and the AlphaGenome arm do **not** measure the same thing:

- different variant sets (906 SNVs vs 1,992 including 1,086 indels)
- different window scales (≤1,536 bp vs 1,048,576 bp)
- different score semantics (masked-LM likelihood ratio vs REF/ALT contrast of a
  predicted assay track)
- GPN-Star inference is deterministic fp32, so there is no GPU-noise floor to
  subtract — unlike the AlphaGenome arm, where 0.085 was the RNA-seq floor and
  "no change" meant "change ≈ floor"

A fair head-to-head is: restrict the AlphaGenome results to the same 906 SNVs, and
compare *relative* degradation under each shift rather than raw ρ. `analyze.py`
MAD-normalizes to make that comparison meaningful.
