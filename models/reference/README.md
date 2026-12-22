# Shared reference files for the local (non-API) arms

| File | What it is |
|---|---|
| `grch38_chr17_41.5-44.7M.fa.gz` | GRCh38 chr17:41,500,000–44,700,000, the 3.2 Mb context every BRCA1 window is cut from; the scorers index it with `CTX0 = 41_500_000` |
| `brca1_exons.tsv` | the 23 exons of the *BRCA1* MANE Select transcript (GENCODE v46), the bins the logSED read-out sums over |

`brca1_exons.tsv` is rebuilt by `../../benchmarks/01_indel_phase_brca1/borzoi/manifests/02_brca1_exons.py`,
which also asserts that every exon sits inside the predicted region for every call in a manifest.
Both files are identical for the Borzoi and Cerberus arms, so they are kept once here.
