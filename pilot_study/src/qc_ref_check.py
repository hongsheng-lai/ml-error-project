"""Step 1: confirm every REF allele matches hg38 at its 1-based position.

Uses a local hg38 FASTA via pyfaidx when HG38_FASTA points at one, otherwise the
UCSC REST API. Any mismatch is a hard stop.
"""

import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import RESULTS, load_variants

UCSC = ("https://api.genome.ucsc.edu/getData/sequence"
        "?genome=hg38;chrom={chrom};start={start};end={end}")


def fetch_ucsc(chrom, start, end, retries=4):
    """start is 0-based, end exclusive."""
    url = UCSC.format(chrom=chrom, start=start, end=end)
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as fh:
                payload = json.load(fh)
            return payload["dna"].upper()
        except Exception as exc:  # transient network/5xx
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"UCSC request failed for {url}: {last}")


def main():
    variants = load_variants()
    fasta_path = os.environ.get("HG38_FASTA")
    fa = None
    if fasta_path and os.path.exists(fasta_path):
        import pyfaidx
        fa = pyfaidx.Fasta(fasta_path)
        source = f"local FASTA {fasta_path}"
    else:
        source = "UCSC REST API (hg38)"
    print(f"REF check source: {source}")

    rows, bad = [], []
    for v in variants.itertuples():
        start = int(v.pos) - 1
        end = start + len(v.ref)
        if fa is not None:
            obs = str(fa[v.chrom][start:end]).upper()
        else:
            obs = fetch_ucsc(v.chrom, start, end)
        ok = obs == v.ref.upper()
        rows.append({"variant_id": v.variant_id, "chrom": v.chrom, "pos": int(v.pos),
                     "ref_expected": v.ref, "ref_observed": obs, "match": bool(ok)})
        print(f"  {v.variant_id}  {v.chrom}:{v.pos}  expected {v.ref:<4} "
              f"observed {obs:<4} {'OK' if ok else 'MISMATCH'}")
        if not ok:
            bad.append(v.variant_id)

    os.makedirs(RESULTS, exist_ok=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "qc_ref_check.csv"), index=False)

    if bad:
        raise SystemExit(f"HARD STOP: REF mismatch for {bad}. "
                         "Alleles were probably copied without complementing.")
    print(f"\nAll {len(rows)} REF alleles match hg38. Source: {source}")


if __name__ == "__main__":
    main()
