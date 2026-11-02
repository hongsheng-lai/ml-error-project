# Benchmark 01: indel length change × window offset (BRCA1)

Where the input window starts should not change a variant's predicted effect. For AlphaGenome it does, but only for
indels. If you move the 1 Mb window by 1 bp, the predicted BRCA1 expression effect of a 1-bp frameshift becomes
**anti-correlated** with the prediction at offset 0 (Spearman −0.65). Move it by 64 or 128 bp and the prediction is
unchanged (0.98, 1.00). How much the prediction changes depends on the indel's length change and the window offset,
and Benign indels behave the same way as Pathogenic ones. Our explanation: an indel shifts all the sequence after it,
so REF and ALT fall on different phases of the model's 128-bp down-sampling grid.

This benchmark gives the inputs needed to test any sequence-to-function model for this error, our AlphaGenome
predictions as a reference, and the scripts that generated both.

![length change x offset](figures/len_phase.png)

## What is in the benchmark

**Focal variants** (`data/variants.tsv`, 1,992). All come from ClinVar GRCh38 release 2026-10-04 and lie in BRCA1.

| set | n | content |
|---|---|---|
| `pathogenic_core_1589` | 1,589 | `CLNSIG == Pathogenic` exactly: 756 SNVs, 559 deletions, 267 insertions, 7 complex. 693 are frameshifts. REF and ALT ≤ 50 bp |
| `benign_indel_253` | 253 | Benign / Likely benign / B/LB indels and MNVs (146 DEL, 90 INS, 17 MNV). These are the negative control for the indel effect |
| `benign_snv_150` | 150 | Benign SNVs in BRCA1. These are the negative control for the SNV floor |

Key columns: `pos ref alt` (VCF form, 1-based, left-aligned), `len_change = len(alt) − len(ref)`, `abs_len_change`,
`category` (Frameshift indel, Other indel, Benign indel, Splice / Missense / Nonsense / Other SNV, Benign SNV), `label`.

**Calls** (`data/calls.tsv`, 19,541 rows). One row is one model input. The focal variant is the only change to
GRCh38. Each row sets one nuisance factor:

| `condition` | what changes | n |
|---|---|---|
| `offset0` | nothing; window centred on the variant (AlphaGenome default) | 1,992 |
| `offset1`, `offset37`, `offset64`, `offset128` | window moved right by τ bp: odd, odd, half a 128-bp bin, one full bin | 1,992 each |
| `offset4`, `offset16`, `offset129` | powers of 2 and the 128-bp period (+129 should equal +1) | 1,004 each |
| `offset28`, `offset51`, `offset75`, `offset97` | random phases (subset) | 364 each |
| `offset100000` | large off-centre move | 1,739 |
| `rc` | same window as `offset0`, reverse strand | 1,992 |
| `right_plus`, `right_rc` | the same indel written **right-aligned** (identical sequence; only the anchor moves), + and − strand | 691 each |

Each window is `start = (s0 + e0 + 1)//2 − L//2 + shift`, with `[s0, e0)` the 0-based REF span. This is AlphaGenome's
`variant.reference_interval.resize(L).shift(shift)`. `win_start`/`win_end` hold the values for L = 1,048,576.
Because the window is centred on the variant's coordinate, a right-aligned indel `k` bp away gets a window moved by
`k` bp. That is why the representation test belongs to the same phase problem.

**Reference genome**: `data/reference/grch38_chr17_41.5-44.7M.fa.gz` (GRCh38 chr17:41,500,000–44,700,000, 3.2 Mb,
no N). It covers every window up to 1 Mb.

## How to benchmark a model

```bash
pip install numpy pandas
python benchmark_inputs.py --length 131072 --head 3        # REF/ALT sequences for any window length
```
```python
from benchmark_inputs import iter_inputs
with open("my_model.tsv", "w") as out:
    out.write("call_id\tscore\n")
    for x in iter_inputs(length=131072):   # x["ref_seq"], x["alt_seq"]: L bp each, reverse-complemented when strand == "-"
        out.write(f'{x["call_id"]}\t{my_model_effect(x["ref_seq"], x["alt_seq"])}\n')
```
```bash
python evaluate.py --pred my_model.tsv --json my_model_metrics.json
```
`score` should be one signed number per call, for example a predicted log-fold change in BRCA1 expression. You can
leave calls out. `evaluate.py` divides scores by their offset-0 MAD (`--normalize none` turns this off) and reports:

1. **Offset agreement**: Spearman and sign agreement of offset τ vs offset 0, for each variant class.
2. **Length change × offset**: median |score(τ) − score(0)| by |length change| (0, 1, 2, 3, 4, 5+).
3. **Periodicity**: Spearman of +1 vs +129.
4. **Strand**: offset 0 vs reverse complement.
5. **Representation**: left- vs right-aligned indel. The `same_window_check` compares the right-aligned form with the
   left-aligned form at offset +k, so both use the same window and only the indel handling can differ.

An invariant model scores Spearman 1 and |change| 0. Use SNVs and length-0 MNVs as the controls: if they move, the
model is sensitive to the offset itself, not to indels.

`benchmark_inputs.py` builds ALT one simple way. It applies the edit at the same window start, cuts insertions at the
right end and fills deletions from the genome, so both sequences are L bp. If your model has its own variant API
(as AlphaGenome does), use that and keep the same windows.

## AlphaGenome reference results (`alphagenome/`)

Model: released AlphaGenome `all_folds` (JAX, `alphagenome_research` @ `8112c2b`), official `score_variant` with
the 19 recommended scorers, indel stitching, bfloat16, 1 Mb windows. Compute: ~72 A100 GPU-hours on JHU Rockfish
across three runs.

| file | content |
|---|---|
| `predictions_rna.tsv` | the scalar `evaluate.py` uses: RNA-seq BRCA1 effect, mean over 371 tracks of raw / per-track MAD |
| `summary.tsv.gz` | per call and for each of the 12 scorers: `score_<S>` (mean \|z\|; signed for RNA-seq) and `change_<S>` (median over tracks of \|Δ\|/MAD vs the same variant's `offset0` call); `change_all`; `rna_brca1_raw_mean` |
| `rna_seq_brca1_tracks.npz` | raw RNA-seq BRCA1 score per call × 371 tracks (`call_id`, `raw`, `track`, `mad`) |
| `scorer_floor.tsv` | numerical floor per scorer: median change at +128 bp, a whole period of the grid. `change / floor` = 1 means no more than noise |
| `fp32_control_calls.tsv` | 90 variants × {0, +1, +128} re-scored in float32 (their scores are also in `summary.tsv.gz`) |
| `reference_metrics.json` | `python evaluate.py --pred alphagenome/predictions_rna.tsv --normalize none` |

Headline numbers (RNA-seq, all reproduced by `evaluate.py`):

| | +1 | +4 | +16 | +37 | +64 | +128 | +129 |
|---|---|---|---|---|---|---|---|
| Spearman, 1-bp frameshift (n=428) | **−0.65** | 0.34 | 0.97 | −0.36 | 0.98 | 1.00 | −0.64 |
| Spearman, 1-bp Benign indel (n=114) | **−0.67** | 0.42 | 0.95 | −0.49 | 0.99 | 1.00 | −0.67 |
| Spearman, Pathogenic SNV (n=756) | 0.98 | 0.99 | 0.99 | 0.97 | 0.98 | 0.98 | 0.99 |

- The prediction is exactly 128-periodic: +1 vs +129 gives ρ = 0.998.
- 1-bp indels change about 15× more at odd offsets than at +64. MNVs, which have no length change, stay at the floor
  (see the figure above).
- Left- vs right-aligned forms of the same 691 indels give ρ = 0.04. With the window fixed (left form at +k), it is
  0.999, so the gap is the window phase and not indel stitching.
- Reverse strand gives ρ ≈ 0.55–0.75 for indels. This is **not** explained by representation and is still open.
- Benign SNVs show ρ ≈ 0.7 at every offset, including +128, because their effects are near zero and the ranks are set
  by bfloat16 rounding. Read SNV changes against `scorer_floor.tsv`, or use the float32 controls (the floor drops 3–6×
  in float32; the indel effect does not).

<p float="left"><img src="figures/parity.png" width="48%"/> <img src="figures/repr.png" width="45%"/></p>

Known gaps: 11 calls have no splice / polyA outputs (NaN in those columns). The full ~9.4k-track output for every call
(~530 MB) is not in git.

## How the data were generated (`scripts/`)

The pipeline is the one we ran. Every path is relative to `scripts/` (scripts use `ROOT = scripts/`).

| step | script | what it does |
|---|---|---|
| 1 | `prep/01_download.sh` | ClinVar GRCh38 VCF, UCSC hg38 chr17, the 3.2 Mb context, AlphaGenome's GENCODE v46 / PolyADB / calibration files (so compute nodes run offline). `TOOLS_BIN` = dir with `samtools` |
| 2 | `prep/02_clinvar_select.py` | Pathogenic BRCA1 focal set, Benign SNV pool; REF checked against GRCh38 |
| 2b | `prep/02b_clinvar_chr17_subset.sh` | chr17:40–46 Mb ClinVar slice read by steps 8–9 (byte-identical to ours) |
| 3–4 | `prep/03_hprc_align.sh`, `prep/04_hprc_project.py` | HPRC haplotype scaffolds (`HPRC_ASM_DIR`). Not used by this benchmark's calls, but steps 8–9 read their outputs |
| 5–7 | `prep/05_build_manifest.py`, `06_validate.py`, `07_split_core_future.py` | run 1 manifest: baseline, +1/+37/+64/+128/+100 kb (and other families); 1,589-variant core split |
| 8 | `prep/08_run2_manifest.py` | run 2: Benign SNV focal set (150), offsets +4/+16/+129, random phases 28/51/75/97, reverse strand |
| 9 | `prep/09_tier1_manifest.py` | run 3: Benign indel focal set (253), its offsets / strand, right-aligned representation (`right_align`, checked to give the identical sequence), float32 controls |
| — | `export/build_benchmark.py` | builds this folder from the three runs' merged outputs (GRCh38-context, 1 Mb, baseline/shift/rc/repr calls only) |

Seeds are fixed in each script (20261008, 20261015, 20261018).

## Inference scripts (`scripts/run/`)

| script | role |
|---|---|
| `env_setup.sh` | conda env: Python 3.11, `jax[cuda12]`, `alphagenome_research` pinned to `8112c2b`, and gated weights `google/alphagenome-all-folds` from Hugging Face (request access first) |
| `run_alphagenome.py` | the scorer. One manifest row = one `score_variant` call; only the FASTA extractor is swapped. It asserts that the window equals the manifest's and that the focal REF is in the context. Resumable shards of 100 calls. `AG_COMPUTE_DTYPE=float32` gives the float32 control |
| `contexts.py` | edited-context helper used by the runner |
| `alphagenome.sbatch`, `submit.sh` | Slurm: smoke job, then an N-shard GPU array (defaults are JHU Rockfish's partition/account; override `PARTITION`, `ACCOUNT`, `QOS`) |
| `merge_results.py` | shards → `raw.npy` / `quantile.npy` / `features.tsv` / `calls.tsv` |
| `estimate_from_smoke.py` | GPU-hour estimate from the smoke job |
| `benchmark_to_manifest.py` | turns `data/calls.tsv` into the runner's manifest. Checked to match our original run manifests on all 19,541 (+270 float32) calls |
| `ag_data.py`, `tier1_analysis.py` | our original analysis (needs the full arrays) |

Re-score the benchmark with AlphaGenome (one A100 does about 900 calls per hour at 1 Mb; 19,541 calls ≈ 21 GPU-hours):
```bash
cd scripts
bash prep/01_download.sh                         # annotation + calibration files -> data/annotation (needs samtools)
bash run/env_setup.sh                            # env + weights
python run/benchmark_to_manifest.py              # -> data/processed/manifest/benchmark_calls.tsv
python run/run_alphagenome.py --manifest data/processed/manifest/benchmark_calls.tsv --out results_benchmark --shard 0 --nshards 1
python run/merge_results.py --results results_benchmark --manifest data/processed/manifest/benchmark_calls.tsv
```
GPU runs are not bit-identical across jobs. A repeat of the same call in another job differs by a median 0.05 MAD
(0.4× the +128 floor); within one job, repeats are bit-identical.

## Additional arms

Self-contained directories that reuse this benchmark's inputs without changing anything above.

| arm | what it varies | status |
|---|---|---|
| [`repro_api/`](repro_api) | **access path.** Replays `data/calls.tsv` through the hosted AlphaGenome API instead of local `all-folds` weights. Keeps the original `call_id`s, so `evaluate.py` runs on its output unchanged | all 3 axes reproducible; hosted model is a different checkpoint, so expect per-call differences ≈ the RNA_SEQ floor and ρ deltas of 0.03–0.06 |

## Citation / contact

Hong-Sheng Lai, Salzberg lab, Johns Hopkins University. Part of the AlphaGenome context-robustness study
(October 2026). Variant data: ClinVar (NCBI). Reference: GRCh38 (UCSC hg38).
