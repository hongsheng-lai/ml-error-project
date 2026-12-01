"""Score benchmark 01's own call manifest through the HOSTED AlphaGenome API.

The shipped reference predictions came from local weights (google/alphagenome-all-folds
on a GPU, via scripts/run/run_alphagenome.py). This module reproduces them through the
public API instead, which is possible because every shipped call is fully described by
(pos, ref, alt, seq_len, shift, strand) -- the same arguments the hosted
`score_variant(interval, variant, scorers)` takes.

THE SCORE
---------
Identical definition to the shipped `alphagenome1_local/predictions_rna.tsv`:

    score = mean over the 371 BRCA1 RNA-seq tracks of (raw gene LFC / per-track MAD)

The per-track MADs are READ FROM the shipped rna_seq_brca1_tracks.npz rather than
recomputed, so hosted and local numbers live on exactly the same scale and any
difference is the model, not the normalisation.

THE use_strand TRAP
-------------------
`Interval.shift()` and `.resize()` both default to `use_strand=True`, so on a
minus-strand interval a positive shift moves the window the OTHER way. The fix is to
resize and shift on a strandless interval and set the strand LAST -- which is what
run_alphagenome.py does, so the published benchmark is unaffected. `build_interval()`
below preserves that order and then asserts against the manifest's own win_start /
win_end, which catches any drift immediately.
"""
from __future__ import annotations

import os
import threading

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from alphagenome.data import genome
from alphagenome.models.v1 import dna_client, variant_scorers

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)

load_dotenv(os.path.expanduser("~/.env"))

# ---- the published per-track MADs and track order (the shared scale)
_z = np.load(f"{BENCH}/alphagenome1_local/rna_seq_brca1_tracks.npz", allow_pickle=True)
TRACKS: list[str] = list(_z["track"])
MAD: np.ndarray = _z["mad"].astype(np.float64)

GENE = "BRCA1"
_tl = threading.local()


def client() -> dna_client.DnaClient:
    """One client per thread; the gRPC channel is not shared between workers."""
    if not hasattr(_tl, "m"):
        key = os.environ.get("ALPHAGENOME_API_KEY")
        if not key:
            raise SystemExit("ALPHAGENOME_API_KEY not found in ~/.env")
        _tl.m = dna_client.create(key)
    return _tl.m


def scorer(name: str = "RNA_SEQ"):
    return [variant_scorers.RECOMMENDED_VARIANT_SCORERS[name]]


def build_interval(pos, ref, alt, seq_len, shift=0, strand="+", chrom="chr17"):
    """Reproduce run_alphagenome.py's window exactly.

    resize + shift happen on the STRANDLESS reference interval; strand is applied
    afterwards. Doing it in the other order silently reverses the shift direction.
    """
    var = genome.Variant(chromosome=chrom, position=int(pos),
                         reference_bases=ref, alternate_bases=alt)
    iv = var.reference_interval.resize(int(seq_len)).shift(int(shift))
    if strand == "-":
        iv = genome.Interval(iv.chromosome, iv.start, iv.end, strand="-")
    return var, iv


def raw_tracks(pos, ref, alt, seq_len, shift=0, strand="+", chrom="chr17",
               name="RNA_SEQ", win_start=None, win_end=None):
    """Per-track BRCA1 gene scores, reindexed to the published track order."""
    var, iv = build_interval(pos, ref, alt, seq_len, shift, strand, chrom)
    if win_start is not None and (iv.start != int(win_start) or iv.end != int(win_end)):
        raise ValueError(f"window {iv} != manifest [{win_start}, {win_end})")
    ad = client().score_variant(iv, var, scorer(name))[0]
    if "gene_name" not in ad.obs.columns:
        raise ValueError(f"scorer {name} is not gene-based; no {GENE} row to select")
    rows = np.where(ad.obs["gene_name"].astype(str).to_numpy() == GENE)[0]
    if not len(rows):
        return np.full(len(TRACKS), np.nan)
    key = (ad.var["name"].astype(str) + "|" + ad.var["strand"].astype(str)).to_numpy()
    x = np.asarray(ad.X, np.float64)[rows[0]]
    return pd.Series(x, index=key).reindex(TRACKS).to_numpy()


def score(pos, ref, alt, seq_len, shift=0, strand="+", chrom="chr17",
          name="RNA_SEQ", win_start=None, win_end=None) -> float:
    """The benchmark's scalar for one call."""
    x = raw_tracks(pos, ref, alt, seq_len, shift, strand, chrom, name, win_start, win_end)
    return float(np.nanmean(x / MAD))


def load_calls() -> pd.DataFrame:
    """The shipped manifest. NOTE: use C['shift'], never C.shift -- the latter is
    DataFrame.shift, the method, and silently matches nothing in a boolean mask."""
    return pd.read_csv(f"{BENCH}/data/calls.tsv", sep="\t")
