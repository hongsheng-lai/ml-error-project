"""Step 3 / Experiment 2: score the panel with the AlphaGenome Atlas AVI score.

The installed client (alphagenome 0.10.0) returns AVI as an AnnData per scorer:
  AVI_SCORE                     -> X = raw score, layers["quantiles"] = tail quantile
  AVI_SCORE_FEATURE_IMPORTANCE  -> X = 18 feature contributions, names in .var
There is no PHRED field on the wire, so avi_phred is derived from the quantile with
the standard transform -10*log10(1 - q); that reproduces the documented thresholds
(10 = top 10%, 20 = top 1%, 30 = top 0.1%).
"""

import math
import os
import sys

import dotenv
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import RESULTS, load_variants

from alphagenome.atlas import atlas
from alphagenome.data import genome

SCORERS = ["AVI_SCORE", "AVI_SCORE_FEATURE_IMPORTANCE"]
# float32 quantiles cannot resolve 1 - q below ~6e-8; cap PHRED accordingly.
PHRED_CAP = 72.0


def to_phred(q):
    """PHRED-scaled genome-wide rank from the tail quantile."""
    q = float(q)
    if not np.isfinite(q):
        return np.nan
    tail = 1.0 - q
    if tail <= 0:
        return PHRED_CAP
    return min(-10.0 * math.log10(tail), PHRED_CAP)


def parse(res, variant_id):
    """Map one query_variant result onto the output columns."""
    row = {"variant_id": variant_id}

    avi = res["AVI_SCORE"]
    row["variant_str"] = str(avi.obs["variant"].iloc[0])
    row["avi_raw"] = float(np.asarray(avi.X).ravel()[0])
    quant = np.asarray(avi.layers["quantiles"], dtype=np.float64).ravel()[0]
    row["avi_quantile"] = float(quant)
    row["avi_phred"] = to_phred(quant)

    fi = res["AVI_SCORE_FEATURE_IMPORTANCE"]
    names = list(fi.var["name"])
    vals = np.asarray(fi.X, dtype=np.float64).ravel()
    for name, val in zip(names, vals):
        row[f"fi_{name}"] = float(val)
    row["top_modality"] = names[int(np.argmax(vals))] if len(vals) else None
    return row


def main():
    dotenv.load_dotenv(os.path.expanduser("~/.env"))
    key = os.environ.get("ALPHAGENOME_API_KEY")
    if not key:
        raise SystemExit("ALPHAGENOME_API_KEY not found in ~/.env")

    os.makedirs(RESULTS, exist_ok=True)
    variants = load_variants()
    client = atlas.create(key)

    rows, missing = [], []
    for v in variants.itertuples():
        var = genome.Variant(chromosome=v.chrom, position=int(v.pos),
                             reference_bases=v.ref, alternate_bases=v.alt,
                             name=v.variant_id)
        try:
            res = client.query_variant(var, requested_scorers=SCORERS)
            rows.append(parse(res, v.variant_id))
            r = rows[-1]
            print(f"  {v.variant_id} ({v.hgvs_c}): AVI phred={r['avi_phred']:.1f} "
                  f"raw={r['avi_raw']:.3f} q={r['avi_quantile']:.6f} "
                  f"top={r['top_modality']}")
        except Exception as exc:  # e.g. indel absent from the SNV table
            print(f"  {v.variant_id} ({v.hgvs_c}): no AVI score -- {type(exc).__name__}: {exc}")
            missing.append(v.variant_id)

    avi = pd.DataFrame(rows).merge(variants, on="variant_id", how="right")
    # keep a stable column order: ids, scores, then the fi_* block
    fi_cols = sorted(c for c in avi.columns if c.startswith("fi_"))
    lead = ["variant_id", "hgvs_c", "consequence", "clinvar_class", "variant_str",
            "avi_phred", "avi_raw", "avi_quantile", "top_modality"]
    avi = avi[lead + fi_cols]
    out = os.path.join(RESULTS, "avi_scores.csv")
    avi.to_csv(out, index=False)
    print(f"\nwrote {out}")
    print(avi[["variant_id", "hgvs_c", "clinvar_class", "avi_phred", "avi_raw",
               "top_modality"]].to_string(index=False))
    if missing:
        print(f"\nno AVI score for: {missing}")


if __name__ == "__main__":
    main()
