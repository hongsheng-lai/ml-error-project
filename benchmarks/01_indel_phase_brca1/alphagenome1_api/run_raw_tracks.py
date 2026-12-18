#!/usr/bin/env python3
"""Score all 19,541 benchmark 01 calls through the AlphaGenome 1 hosted API,
saving raw per-track BRCA1 gene LFCs as a TSV (one call per row, 371 track columns)
plus plain unnormalized mean raw scores (no MAD).

  conda activate alphagenome2
  python run_raw_tracks.py --limit 20         # smoke test
  python run_raw_tracks.py                    # full 19,541 calls (resumable via models/alphagenome1/cache/)

Outputs (under results/):
  raw_tracks_alphagenome1_api.tsv   call_id + 371 BRCA1 RNA-seq track columns (raw gene LFC)
  raw_scores_alphagenome1_api.tsv   call_id, score (= plain nanmean across the 371 raw tracks, no MAD)
  errors_raw_tracks.tsv             any failed call_ids
  provenance_raw_tracks.json        run metadata
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(BENCH))
sys.path.insert(0, os.path.join(REPO, "models", "alphagenome1"))
from client import gene_row_cached, provenance  # noqa: E402

from alphagenome.data import genome  # noqa: E402

GENE = "BRCA1"
OUT = os.path.join(HERE, "results")

# Published 371 BRCA1 RNA-seq track order (same order as alphagenome1_local/rna_seq_brca1_tracks.npz)
_z = np.load(os.path.join(BENCH, "alphagenome1_local", "rna_seq_brca1_tracks.npz"), allow_pickle=True)
TRACKS: list[str] = [str(t) for t in _z["track"]]


def verify_window(r) -> tuple[int, int]:
    """Build strandless shifted window and verify against calls.tsv win_start/win_end."""
    var = genome.Variant(chromosome="chr17", position=int(r.pos), reference_bases=r.ref, alternate_bases=r.alt)
    iv = var.reference_interval.resize(int(r.seq_len)).shift(int(r["shift"]))
    if iv.start != int(r.win_start) or iv.end != int(r.win_end):
        raise ValueError(f"call {r.call_id}: window {iv} != manifest [{r.win_start}, {r.win_end})")
    return iv.start, iv.end


def score_call(r) -> tuple[int, np.ndarray]:
    win_start, win_end = verify_window(r)
    names, vals = gene_row_cached(
        chrom="chr17",
        win_start=win_start,
        win_end=win_end,
        pos=int(r.pos),
        ref=r.ref,
        alt=r.alt,
        gene=GENE,
        scorer_name="RNA_SEQ",
        strand=r.strand,
    )
    x = pd.Series(np.asarray(vals, dtype=np.float32), index=names).reindex(TRACKS).to_numpy(dtype=np.float32)
    return int(r.call_id), x


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N calls (smoke test)")
    ap.add_argument("--out-tracks", default=os.path.join(OUT, "raw_tracks_alphagenome1_api.tsv"))
    ap.add_argument("--out-scores", default=os.path.join(OUT, "raw_scores_alphagenome1_api.tsv"))
    a = ap.parse_args()

    C = pd.read_csv(os.path.join(BENCH, "data", "calls.tsv"), sep="\t")
    if a.limit:
        C = C.head(a.limit).copy()
    os.makedirs(OUT, exist_ok=True)

    print(f"Scoring {len(C)} calls with {a.workers} workers (371 BRCA1 RNA-seq tracks)...", flush=True)
    t0 = time.time()
    done = 0
    fails: list[tuple[int, str]] = []
    rows: dict[int, np.ndarray] = {}

    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(score_call, r): int(r.call_id) for _, r in C.iterrows()}
        for f in as_completed(futs):
            cid = futs[f]
            try:
                _, x = f.result()
                rows[cid] = x
            except Exception as e:  # noqa: BLE001
                fails.append((cid, f"{type(e).__name__}: {e}"[:300]))
            done += 1
            if done % 500 == 0 or done == len(futs):
                elapsed = max(time.time() - t0, 1e-6)
                rate = done / elapsed
                eta = (len(futs) - done) / rate / 60.0
                print(f"  {done}/{len(futs)}  {rate:.2f} calls/s  ETA {eta:.1f} min  failed {len(fails)}", flush=True)

    cids = sorted(rows)
    mat = np.stack([rows[c] for c in cids]) if cids else np.empty((0, len(TRACKS)), dtype=np.float32)
    R = pd.DataFrame(mat, index=pd.Index(cids, name="call_id"), columns=TRACKS)
    R.to_csv(a.out_tracks, sep="\t", float_format="%.7g")

    scores = np.nanmean(mat.astype(np.float64), axis=1) if len(cids) else np.array([], dtype=np.float64)
    pd.DataFrame({"call_id": cids, "score": scores}).to_csv(a.out_scores, sep="\t", index=False, float_format="%.7g")

    tag = f"_limit{a.limit}" if a.limit else ""
    pd.DataFrame(fails, columns=["call_id", "error"]).to_csv(
        os.path.join(OUT, f"errors_raw_tracks{tag}.tsv"), sep="\t", index=False
    )
    with open(os.path.join(OUT, f"provenance_raw_tracks{tag}.json"), "w") as fh:
        json.dump(
            dict(
                provenance(),
                gene=GENE,
                scorer="RECOMMENDED_VARIANT_SCORERS['RNA_SEQ']",
                n_tracks=len(TRACKS),
                n_calls_manifest=len(C),
                n_scored=len(cids),
                n_failed=len(fails),
                elapsed_min=round((time.time() - t0) / 60.0, 2),
                tracks_tsv=os.path.relpath(a.out_tracks, HERE),
                scores_tsv=os.path.relpath(a.out_scores, HERE),
            ),
            fh,
            indent=1,
        )
    print(f"Done: wrote {len(cids)} calls ({len(fails)} failed) -> {a.out_tracks}", flush=True)


if __name__ == "__main__":
    main()
