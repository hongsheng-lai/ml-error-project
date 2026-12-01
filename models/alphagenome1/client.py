"""Shared AlphaGenome 1 (hosted API) access, cached, for benchmarks run without local weights.

    import sys; sys.path.insert(0, "<repo>/models/alphagenome1")
    from client import gene_row_cached, provenance

- Key: ALPHAGENOME_API_KEY from <repo>/.env, then ~/.env (python-dotenv). Never printed or logged.
- Cache: AlphaGenome 1 returns every gene x 667 tracks per call, so only the requested gene's row is kept:
  models/alphagenome1/cache/<rid[:2]>/<rid>.pkl = (track names, values). Keyed by a hash of the full request.
- Track names are "<name>|<strand>"; for a gene, score_variant merges its own-strand track into strand '.'.
"""
from __future__ import annotations

import datetime, hashlib, json, os, pickle, threading, time

import numpy as np
from dotenv import load_dotenv

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CACHE = os.path.join(HERE, "cache")
load_dotenv(os.path.join(REPO, ".env"))
load_dotenv(os.path.expanduser("~/.env"))
_tl = threading.local()


def _key() -> str:
    key = os.environ.get("ALPHAGENOME_API_KEY", "").strip()
    if not key:
        raise RuntimeError("ALPHAGENOME_API_KEY not found in environment, <repo>/.env or ~/.env")
    return key


def get_client():
    if not hasattr(_tl, "client"):
        from alphagenome.models.v1 import dna_client
        _tl.client = dna_client.create(_key())
    return _tl.client


def provenance() -> dict:
    import alphagenome
    return dict(model="AlphaGenome 1 (hosted API)", client_version=alphagenome.__version__,
                model_version="default (all folds)", date=datetime.date.today().isoformat())


def gene_row_cached(chrom, win_start, win_end, pos, ref, alt, gene, scorer_name="RNA_SEQ", strand="+",
                    tries=5, use_cache=True):
    """score_variant(interval, variant, [RECOMMENDED[scorer_name]]) -> (track names, values of `gene`'s row)."""
    from alphagenome.data import genome
    from alphagenome.models.v1 import variant_scorers
    req = dict(chrom=chrom, win_start=win_start, win_end=win_end, pos=pos, ref=ref, alt=alt, gene=gene,
               scorer=scorer_name, strand=strand)
    rid = hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()[:24]
    path = os.path.join(CACHE, rid[:2], f"{rid}.pkl")
    if use_cache and os.path.exists(path):
        try:
            with open(path, "rb") as fh:
                return pickle.load(fh)
        except (EOFError, pickle.UnpicklingError):   # truncated entry: drop it and re-query
            os.remove(path)
    iv = genome.Interval(chrom, win_start, win_end, strand=strand)
    var = genome.Variant(chrom, pos, ref, alt)
    sc = [variant_scorers.RECOMMENDED_VARIANT_SCORERS[scorer_name]]
    for attempt in range(tries):
        try:
            a = get_client().score_variant(iv, var, sc)[0]
            break
        except Exception as e:                      # noqa: BLE001
            if attempt == tries - 1:
                msg = str(e).replace(_key(), "<redacted>")[:500]
                raise RuntimeError(f"score_variant failed after {tries} tries: {type(e).__name__}: {msg}") from None
            time.sleep(2 ** attempt)
    names = (a.var["name"].astype(str) + "|" + a.var["strand"].astype(str)).tolist()
    rows = np.where(a.obs["gene_name"].astype(str).to_numpy() == gene)[0]
    x = np.asarray(a.X, np.float32)[rows[0]] if len(rows) else np.full(len(names), np.nan, np.float32)
    out = (names, x)
    if use_cache:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.tmp{os.getpid()}.{threading.get_ident()}"   # unique per thread
        with open(tmp, "wb") as fh:
            pickle.dump(out, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    return out
