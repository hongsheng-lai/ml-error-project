# Cerberus scorer (BRCA1)

Local (non-API) arm used by Benchmark 01 and Benchmark 02. Input window W = 786,432 bp, read out as
24,576 bins of 32 bp; Cerberus pools the sequence to 32-bp resolution before its Hydra
state-space blocks, against 128 bp for AlphaGenome 1/2 and Borzoi, which is what lets the grid
period be tested rather than merely observed.

| File | Role |
|---|---|
| `run_cerberus.py` | the scorer; same call model, stitching rule and logSED read-out as the Borzoi arm, at Cerberus's window and bin count |
| `cerberus.sbatch`, `arch_run.sh` | Slurm launchers (Rockfish and ARCH respectively); **cluster-specific paths, adapt before use** |
| `build_arch.sh`, `verify_arch.sh` | build the GPU environment and check a rebuilt one reproduces the original scores |

The scorer writes `shard_*/part_*.npz` with one logSED per RNA track; `../collect_logsed_scores.py`
reduces those to one raw score per call. The directory contract is the Borzoi arm's: a working
directory with `data/` (reference files from `../reference/`), `run/`, `results/` and `logs/`.

Because Cerberus's benchmark-01 `+128 bp` condition was scored on the rebuilt ARCH environment, it
is always read against that environment's own re-score of offset 0 (`offset0_arch`), never against
a baseline from the other software stack. `verify_arch.sh` is what establishes that the rebuilt
environment agrees with the original.
