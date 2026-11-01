"""Step 2 / Experiment 1: score the panel with AlphaGenome's recommended scorers.

Each variant is scored once in a 2^20 bp window centred on it. Every track's score
is kept in results/alphagenome_scores_long.parquet; the collapsed one-score-per-
variant table goes to results/variant_scores.csv.
"""

import datetime
import json
import os
import sys

import dotenv
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import RESULTS, load_variants

from alphagenome.data import genome
from alphagenome.models import dna_client, variant_scorers
import alphagenome

SEQ_LEN = 2**20
SPLICE = "SPLICE_SITES|SPLICE_SITE_USAGE|SPLICE_JUNCTIONS"


def build_scorers():
    """Recommended REF-vs-ALT scorers for human; ACTIVE scorers dropped.

    get_recommended_scorers() in alphagenome 0.10.0 compares against raw proto
    organism ints, so passing the Organism enum member returns an empty list.
    We filter RECOMMENDED_VARIANT_SCORERS directly with the int value.
    """
    org = dna_client.Organism.HOMO_SAPIENS.value
    supported = variant_scorers.SUPPORTED_ORGANISMS
    return {
        key: scorer
        for key, scorer in variant_scorers.RECOMMENDED_VARIANT_SCORERS.items()
        if "ACTIVE" not in key and org in supported[scorer.base_variant_scorer]
    }


def score_all(model, variants, scorers):
    rows = []
    for v in variants.itertuples():
        var = genome.Variant(chromosome=v.chrom, position=int(v.pos),
                             reference_bases=v.ref, alternate_bases=v.alt,
                             name=v.variant_id)
        interval = var.reference_interval.resize(SEQ_LEN)
        adatas = model.score_variant(interval=interval, variant=var,
                                     variant_scorers=list(scorers.values()))
        # The plan reuses `df` here as a loop variable; use `tidy` instead.
        tidy = variant_scorers.tidy_scores(adatas, match_gene_strand=True)
        # tidy_scores fills variant_id with the Variant object itself, which is
        # unhashable and not parquet-serialisable. Replace it with our string id.
        tidy["variant_str"] = str(var)
        tidy["variant_id"] = v.variant_id
        tidy["scored_interval"] = tidy["scored_interval"].astype(str)
        rows.append(tidy)
        print(f"  scored {v.variant_id} ({v.hgvs_c}): {len(tidy)} track rows")
    return pd.concat(rows, ignore_index=True)


def collapse(long, variants):
    l = long.assign(abs_q=long.quantile_score.abs(),
                    abs_raw=long.raw_score.abs(),
                    otype=long.output_type.astype(str))
    b = l[l.gene_name == "BRCA1"]
    sp = b[b.otype.str.contains(SPLICE)]

    summary = pd.DataFrame({
        "splice_max_q": sp.groupby("variant_id").abs_q.max(),
        "splice_max_raw": sp.groupby("variant_id").abs_raw.max(),
        "expr_max_lfc": b[b.otype.str.contains("RNA_SEQ")].groupby("variant_id").abs_raw.max(),
        "any_max_q": l.groupby("variant_id").abs_q.max(),
    }).reset_index().merge(variants, on="variant_id")

    # rank 1..N, N = most damaging; raw score breaks ties in the quantile score
    summary = summary.sort_values(["splice_max_q", "splice_max_raw"]).reset_index(drop=True)
    summary["ag_rank"] = range(1, len(summary) + 1)
    return summary.sort_values("variant_id").reset_index(drop=True)


def main():
    dotenv.load_dotenv(os.path.expanduser("~/.env"))
    key = os.environ.get("ALPHAGENOME_API_KEY")
    if not key:
        raise SystemExit("ALPHAGENOME_API_KEY not found in ~/.env")

    os.makedirs(RESULTS, exist_ok=True)
    variants = load_variants()
    model = dna_client.create(key)
    scorers = build_scorers()
    print(f"alphagenome {alphagenome.__version__}; {len(scorers)} scorers; "
          f"window {SEQ_LEN} bp")
    print("scorers:", ", ".join(scorers))

    long = score_all(model, variants, scorers)
    long_path = os.path.join(RESULTS, "alphagenome_scores_long.parquet")
    long.to_parquet(long_path, index=False)
    print(f"\nwrote {long_path}  shape={long.shape}")
    print("output types:", sorted(long.output_type.astype(str).unique()))

    summary = collapse(long, variants)
    out = os.path.join(RESULTS, "variant_scores.csv")
    summary.to_csv(out, index=False)
    print(f"wrote {out}")
    print(summary[["variant_id", "hgvs_c", "clinvar_class", "splice_max_q",
                   "expr_max_lfc", "any_max_q", "ag_rank"]].to_string(index=False))

    # dna_client.create() was called without model_version, so the hosted
    # default (the ensemble across folds) served every request.
    model_version = "server default (created with model_version=None)"
    run_info = {
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "alphagenome_version": alphagenome.__version__,
        "model_version": model_version,
        "model_version_options": [m.name for m in dna_client.ModelVersion],
        "sequence_length": SEQ_LEN,
        "scorers": list(scorers),
        "n_variants": int(len(variants)),
        "ref_check": "all 12 REF alleles match hg38 (UCSC REST API)",
    }
    with open(os.path.join(RESULTS, "run_info.json"), "w") as fh:
        json.dump(run_info, fh, indent=2)
    print("wrote results/run_info.json")


if __name__ == "__main__":
    main()
