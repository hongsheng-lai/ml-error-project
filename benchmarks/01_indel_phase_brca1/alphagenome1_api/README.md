# Hosted-API replay of benchmark 01

The shipped reference predictions in [`../alphagenome1_local/`](../alphagenome) came from **local
weights** — `google/alphagenome-all-folds` on a GPU, driven by
[`../scripts/run/run_alphagenome.py`](../scripts/run/run_alphagenome.py) with a
`ContextExtractor` monkey-patched over the model's FASTA reader. This arm reproduces them
through the **public AlphaGenome API** instead.

Two facts make it straightforward, both verified by `check_setup.py`:

1. Every shipped call is fully described by `(pos, ref, alt, seq_len, shift, strand)` — the
   same arguments the hosted `score_variant(interval, variant, scorers)` takes. So
   [`../data/calls.tsv`](../data/calls.tsv) **is** the manifest; this arm adds no new one.
2. The replay therefore keeps the original `call_id`s, so its output is schema-identical to
   `../alphagenome1_local/predictions_rna.tsv` and the project's **own evaluator runs on it
   unchanged**.

That second point is the whole design. No Spearman, parity or `same_window_check` is
reimplemented here, so the two result columns cannot diverge for any reason except the model.

---

## Quick start

```bash
pip install alphagenome pandas numpy python-dotenv        # key in ~/.env, see below
python check_setup.py            # ~26 calls: determinism, windows, agreement
python run_api.py --limit 300    # pilot, to measure the rate
python run_api.py                # full 19,541 calls, ~60 min at 6 workers, resumable
python compare.py                # hosted vs shipped, per call and per metric
```

`compare.py` also runs the project's evaluator for you:

```bash
python ../evaluate.py --pred results/predictions_rna_api.tsv --normalize none
```

The API key goes in `~/.env`, outside the repository:

```
ALPHAGENOME_API_KEY=...
```

It is read with python-dotenv and never printed or written to any output.

---

## The score

Identical to the shipped scalar:

```
score = mean over the 371 BRCA1 RNA-seq tracks of (raw gene LFC / per-track MAD)
```

The per-track MADs are **read from** `../alphagenome1_local/rna_seq_brca1_tracks.npz` rather than
recomputed, so both arms sit on exactly the same scale and any difference is attributable to
the model rather than the normalisation.

## What to expect, and what counts as success

The hosted service is **not** the `alphagenome-all-folds` checkpoint, so the two arms do not
agree call-for-call. Read the comparison at two levels:

| level | question | expectation |
|---|---|---|
| **per call** | same number for the same input? | **No** — differs by about the RNA_SEQ floor (0.085) |
| **per metric** | same invariance failures? | **Yes** — this is what the benchmark claims |

### Measured result of the full replay

All 19,541 calls, 0 errors, 0 NaN (58 min wall clock, 8 workers, ~5.5 calls/s).

Per call, the two arms differ by about the floor — as expected of a different checkpoint:

| subset | n | Pearson | Spearman | median \|Δ\| | ÷ floor |
|---|---|---|---|---|---|
| all | 19,541 | +0.9951 | +0.9847 | 0.0906 | 1.1× |
| baseline | 1,992 | +0.9940 | +0.9828 | 0.0920 | 1.1× |
| shift | 14,175 | +0.9954 | +0.9834 | 0.0898 | 1.1× |
| rc | 1,992 | +0.9954 | +0.9867 | 0.0840 | 1.0× |
| repr | 1,382 | +0.9926 | +0.9909 | 0.1121 | 1.3× |

Per metric, the invariance failures replicate. Over the **267 shared scalar metrics**:

| | |
|---|---|
| median \|Δ\| | **0.014** |
| \|Δ\| ≤ 0.05 | 219/267 |
| \|Δ\| ≤ 0.10 | 251/267 |
| \|Δ\| ≤ 0.20 | **267/267** (no metric moves further) |
| sign agreement | **267/267** |
| negative offset-agreement cells (the parity signature) | 13/13 also negative on the hosted model |

Headline cells:

| | local (all-folds) | hosted | Δ |
|---|---|---|---|
| ρ(0, +1), frameshift 1 bp | −0.647 | −0.567 | +0.080 |
| ρ(0, +37), benign 1 bp | −0.486 | −0.340 | +0.146 |
| ρ(fwd, rc), frameshift 1 bp | +0.663 | +0.611 | −0.052 |
| ρ(fwd, rc), pathogenic SNV | +0.964 | +0.958 | −0.006 |
| ρ(left@0, right), k=1 | −0.249 | −0.190 | +0.059 |
| ρ(left@+k, right), k=1 | +0.999 | +1.000 | +0.001 |
| parity, odd k | −0.208 | −0.141 | +0.067 |
| parity, even k | +0.415 | +0.324 | −0.091 |

The largest single disagreement is `same_window_check/k=4/left@0_vs_right`, +0.165 → −0.008
(Δ −0.173) — a cell whose local value is already near zero, i.e. both arms say *no agreement*
and differ only in which side of zero the noise lands on.

So a ρ delta of 0.03–0.15 on these cells is a **successful** replication, not a failure. Do not
read it as disagreement about the benchmark's conclusions. `compare.py` prints the delta column
for exactly this reason.

The hosted model is deterministic — a repeated call returns a bit-identical score — so unlike
the GPU reference there is no run-to-run noise mixed into the residuals.

---

## What cannot be replayed

Three context families were run for the paper but excluded from the shipped export at
[`../scripts/export/build_benchmark.py:37`](../scripts/export/build_benchmark.py), and none is
reachable from the hosted API:

| excluded | why |
|---|---|
| `context="hprc:<hap>"` | needs `ContextExtractor` to replace the reference sequence |
| `context="benign"` | same |
| `context="edit"` | same |
| float32 control | needs the `jmp` precision-policy swap inside the model |

The hosted server reads its own reference, so there is no hook for a substituted sequence.
Usefully, that boundary coincides exactly with the export filter: **"replay `calls.tsv`" and
"everything the hosted API can do" are the same set.**

Also out of scope here: the 12-scorer `../alphagenome1_local/summary.tsv.gz`. `run_api.py --scorer`
accepts any gene-based recommended scorer, so it is an extension rather than a rewrite, but it
costs 12× the calls and the headline result is RNA-seq.

---

## The `use_strand` trap

`Interval.shift()` and `.resize()` both default to `use_strand=True`, so on a minus-strand
interval a positive shift moves the window the **other** way:

```python
base.shift(1)                       # chr17:42521286-43569862:.   +1
rc.shift(1)                         # chr17:42521284-43569860:-   -1  <- reversed
rc.shift(1, use_strand=False)       # chr17:42521286-43569862:-
```

`ag_api.build_interval()` resizes and shifts on the **strandless** interval and applies the
strand **last**, which is the order `run_alphagenome.py` used — so the published benchmark is
unaffected. `check_setup.py` step 3 then asserts the rebuilt window against the manifest's own
`win_start`/`win_end` for every family and both strands (2,000 sampled calls, 0 mismatches), so
any drift here fails loudly instead of producing plausible wrong numbers.

---

## Files

| file | role |
|---|---|
| `ag_api.py` | client (thread-local), window construction, the RNA scalar |
| `check_setup.py` | preflight: determinism, window reconstruction, spot agreement |
| `run_api.py` | replays `../data/calls.tsv`; resumable, NaN-on-error, `--workers` |
| `compare.py` | per-call agreement + metric diff via the project's `evaluate.py` |
| `run_tracks.py` | re-scores the representation subset keeping all 371 tracks |
| `results/predictions_rna_api.tsv` | `call_id`, `score` — the shipped schema |
| `results/metrics_api.json` | `evaluate.py` output for the API scores |
| `results/tracks_api.npz` | `call_id` + 371-track matrix for the representation subset |
| `results/errors_api.tsv` | any failed calls, with the exception text |

One gotcha if you extend this: `calls.tsv` has a column named `shift`, and `C.shift` resolves
to `DataFrame.shift`, the **method**. A boolean mask built from it matches nothing and raises
no error. Use `C["shift"]`.
