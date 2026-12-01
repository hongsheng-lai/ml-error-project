# Benchmark 01: indel length change × window offset (BRCA1)

Where the input window starts, which strand is read, and whether an indel is written left- or right-aligned should
not change a variant's predicted effect. This benchmark tests that on 1,992 ClinVar BRCA1 variants (1,589 Pathogenic,
253 Benign indels, 150 Benign SNVs; ClinVar GRCh38 release 2026-10-04), each scored under 19,541 inputs: the default
window, window offsets from +1 bp to +100 kb, the reverse strand, and the right-aligned form of every indel. A model
that is invariant to the input frame scores Spearman 1 against the default input everywhere. The inputs are
model-agnostic (`data/calls.tsv`, `data/variants.tsv`, `benchmark_inputs.py`) and `evaluate.py` scores any model's
predictions.

**Models:** AlphaGenome 1 (local `all-folds` weights in `alphagenome1_local/`, and the hosted API in
`alphagenome1_api/`) and AlphaGenome 2 (hosted API, `alphagenome2_api/`).

**Note on GPN-Star:** code for GPN-Star is included in `gpn_star/`, but GPN-Star is not part of this benchmark, because its model structure is drastically different (an alignment-based model that reads a few hundred base pairs, not a sequence-to-function model).

## Reproduce

```bash
conda activate alphagenome2                       # environment/alphagenome2.yml; API key in <repo>/.env

# AlphaGenome 1, reference predictions shipped with the benchmark
python evaluate.py --pred alphagenome1_local/predictions_rna.tsv --normalize none

# AlphaGenome 1 via the API (resumable)
cd alphagenome1_api && python run_api.py && python ../evaluate.py --pred results/predictions_rna_api.tsv --normalize none && cd ..

# AlphaGenome 2 via the API (Slurm; scores, normalises and evaluates)
cd alphagenome2_api && sbatch step01_score.sh && cd ..

# your own model: REF/ALT sequences per call, then evaluate a (call_id, score) table
python benchmark_inputs.py --length 131072 --head 3
python evaluate.py --pred my_model.tsv
```

The data were built by `scripts/prep/` and `scripts/export/build_benchmark.py`; the AlphaGenome 1 local-weights run
uses `scripts/run/` (`env_setup.sh`, then `submit.sh`).
