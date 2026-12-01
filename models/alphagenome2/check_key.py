#!/usr/bin/env python3
"""Check that ALPHAGENOME_API_KEY works with the AlphaGenome 2 API. Never prints the key.

  conda activate alphagenome2
  python models/alphagenome2/check_key.py            # metadata call + one variant score
  python models/alphagenome2/check_key.py --no-score # metadata call only

Key lookup: <repo>/.env, then ~/.env (python-dotenv; an already-set environment variable wins).
Test variant: BRCA1 c.5559C>G p.Tyr1853Ter (chr17:43045711 G>C, hg38), from the benchmark panels.
"""
import argparse, os, sys
from dotenv import load_dotenv

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv(os.path.join(REPO, ".env"))
load_dotenv(os.path.expanduser("~/.env"))
KEY = os.environ.get("ALPHAGENOME_API_KEY", "").strip()


def safe(e: Exception) -> str:
    msg = f"{type(e).__name__}: {e}"
    return msg.replace(KEY, "<redacted>") if KEY else msg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--condition", default=None, help="reference condition id (default: first listed)")
    a = ap.parse_args()
    if not KEY:
        print("FAIL: ALPHAGENOME_API_KEY not found in environment, <repo>/.env or ~/.env")
        return 1
    print(f"key found ({len(KEY)} characters)")

    import alphagenome
    from alphagenome.data import genome
    from alphagenome.models.v2 import dna_client
    print(f"alphagenome client {getattr(alphagenome, '__version__', '?')}")

    try:
        model = dna_client.create(KEY)
        conds = model.supported_conditions()
        print(f"OK  metadata: {len(conds)} reference conditions available")
    except Exception as e:
        print(f"FAIL metadata call: {safe(e)}")
        return 2
    if a.no_score:
        return 0

    try:
        pos = 43045711
        half = dna_client.SEQUENCE_LENGTH_16KB // 2
        interval = genome.Interval("chr17", pos - half, pos + half)
        variant = genome.Variant("chr17", pos, "G", "C")
        cond = a.condition or str(conds.condition.iloc[0])
        out = model.score_variant(interval, variant, condition=cond)
        shapes = [getattr(x, "shape", None) for x in out]
        print(f"OK  score_variant (condition {cond}): {len(out)} score tables returned, shapes {shapes[:5]}")
    except Exception as e:
        print(f"FAIL score_variant: {safe(e)}")
        return 3
    print("AlphaGenome 2 API access confirmed with this key.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
