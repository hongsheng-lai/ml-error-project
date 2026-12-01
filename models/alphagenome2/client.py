"""Shared AlphaGenome 2 API access for all benchmarks.

    import sys; sys.path.insert(0, "<repo>/models/alphagenome2")
    from client import get_client, score_variant_cached

- Key: ALPHAGENOME_API_KEY from <repo>/.env, then ~/.env (python-dotenv). Never printed or logged.
- Cache: every response (list of AnnData) is pickled under models/alphagenome2/cache/ (gitignored), keyed by
  a hash of the full request, so re-runs and analysis changes never spend API quota twice.
- Retries: transient failures are retried with exponential backoff.
- Provenance: `provenance()` returns the fields every benchmark output should record (API-only model).
"""
from __future__ import annotations

import datetime, hashlib, json, os, pickle, threading, time

import anndata as ad
from dotenv import load_dotenv

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CACHE = os.path.join(HERE, "cache")
load_dotenv(os.path.join(REPO, ".env"))
load_dotenv(os.path.expanduser("~/.env"))


def _key() -> str:
    key = os.environ.get("ALPHAGENOME_API_KEY", "").strip()
    if not key:
        raise RuntimeError("ALPHAGENOME_API_KEY not found in environment, <repo>/.env or ~/.env")
    return key


_tl = threading.local()


def get_client():
    """One client per thread; the gRPC channel is not shared between worker threads."""
    if not hasattr(_tl, "client"):
        from alphagenome.models.v2 import dna_client
        _tl.client = dna_client.create(_key())
    return _tl.client


def provenance() -> dict:
    import alphagenome
    return dict(model="AlphaGenome 2", client_version=alphagenome.__version__,
                model_version="ALL_FOLDS (default)", date=datetime.date.today().isoformat())


def _request_id(**req) -> str:
    return hashlib.sha256(json.dumps(req, sort_keys=True, default=str).encode()).hexdigest()[:24]


def score_variant_cached(chrom: str, win_start: int, win_end: int, pos: int, ref: str, alt: str,
                         condition: str, scorers: tuple = (), strand: str = "+", tries: int = 5,
                         use_cache: bool = True) -> list[ad.AnnData]:
    """One `score_variant` call (1-based `pos`, interval [win_start, win_end) on `strand`), cached on disk.

    `scorers` are alphagenome.models.v2.variant_scorers objects; () means the API's recommended set.
    use_cache=False always queries the API and does not write the cache (determinism checks).
    """
    from alphagenome.data import genome
    rid = _request_id(chrom=chrom, win_start=win_start, win_end=win_end, pos=pos, ref=ref, alt=alt,
                      condition=condition, scorers=[repr(s) for s in scorers], strand=strand)
    path = os.path.join(CACHE, rid[:2], f"{rid}.pkl")
    if use_cache and os.path.exists(path):
        try:
            with open(path, "rb") as fh:
                return pickle.load(fh)
        except (EOFError, pickle.UnpicklingError):   # truncated entry: drop it and re-query
            os.remove(path)

    interval = genome.Interval(chrom, win_start, win_end, strand=strand)
    variant = genome.Variant(chrom, pos, ref, alt)
    for attempt in range(tries):
        try:
            out = get_client().score_variant(interval, variant, condition=condition,
                                             variant_scorers=list(scorers))
            break
        except Exception as e:                      # re-raise on last try, with the key redacted
            if attempt == tries - 1:
                msg = str(e).replace(_key(), "<redacted>")[:500]
                raise RuntimeError(f"score_variant failed after {tries} tries: {type(e).__name__}: {msg}") from None
            time.sleep(2 ** attempt)
    if not use_cache:
        return out
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}.{threading.get_ident()}"   # unique per thread
    with open(tmp, "wb") as fh:                     # write then rename: no half-written cache entries
        pickle.dump(out, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return out
