# AlphaGenome arm of benchmark 02 (ready, not run)

The hosted API cannot be used: `score_variant` always scores against the reference genome, so a background cannot be
written in. This arm therefore runs local weights through benchmark 01's own runner pieces (`run_ag.py` imports
`build_model`, `scorer_list`, `flatten`, `ContextExtractor` from `../../01_indel_phase_brca1/scripts/run/` and
`EditedContext` from its `contexts.py`), so model, scorers and sequence serving are identical to benchmark 01.

Checked offline (no model): all 18,085 windows lie inside the 3.2-Mb context FASTA, and in 500 sampled edit contexts
every background allele is written and the focal REF is intact.

## Prerequisites (weights and annotation do not exist on JHPCE yet)

1. The `alphagenome2` env (`<repo>/environment/alphagenome2.yml`: `alphagenome_research` + `jax[cuda12]`), the
   default of `step01_score.sh`; set `AG_ENV` to use another.
2. Weights `google/alphagenome-all-folds` (gated on Hugging Face: request access, then `hf download`). Set
   `AG_CHECKPOINT` to the folder.
3. The GENCODE v46 feathers and `calibration_scores.pb` (benchmark 01 `scripts/prep/01_download.sh`, last block). Set
   `AG_ANNOTATION` to the folder holding them.

## Run (from this directory)

```bash
python build_manifest.py                                      # output/manifest.tsv (18,085 calls), output/edits.json
sbatch --array=0 step01_score.sh --nshards 1 --limit 20       # smoke: read s/call in logs/, then size --time
sbatch --array=0-3 step01_score.sh --nshards 4                # full, resumable
python score_rna.py                                           # -> output/scores_alphagenome.tsv + replicate floor
python ../scripts/03_analyze.py --model alphagenome --scores output/scores_alphagenome.tsv
```

| call kind | n | purpose |
|---|---|---|
| `focal_alone` | 1,497 | baseline s(F\|0), same job as its pairs |
| `focal_with_bg` | 13,174 | s(F\|B), every tier, backgrounds up to 500 kb |
| `bg_alone` | 3,264 | defines model-null backgrounds |
| `replicate` | 150 | second copy of a baseline in the same shard: within-job GPU floor |
