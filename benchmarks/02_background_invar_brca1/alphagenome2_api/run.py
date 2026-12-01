#!/usr/bin/env python3
"""Score benchmark 02 with AlphaGenome 2 through the hosted API.

  conda activate alphagenome2
  python run.py --limit 60          # pilot: every tier, timing
  python run.py                     # all calls (resumable: responses are cached)
  python make_scores.py             # raw tracks -> scalar score per call
  python ../scripts/03_analyze.py --model alphagenome2 --scores output/scores_alphagenome2.tsv

WRITING A BACKGROUND THROUGH THE API
`score_variant` always scores ALT against the reference genome, so a background B cannot be written into the
context directly. Focal F and background SNVs are all substitutions, so B, and B+F, can each be sent as ONE
length-preserving composite variant: REF = reference from the leftmost to the rightmost edited base, ALT = the
same span with every edit applied (spans <= 135 kb). The RNA_SEQ score is a difference g(ALT) - g(REF) of the
same reference sequence, so, in the focal's window,

    s(F | B) = f(B+F) - f(B) = score(B+F) - score(B)            (exact identity)

which is what the local-weights AlphaGenome arm computes by editing B into the context and scoring F.

Calls (one row of ../data/calls.tsv each), 1,048,576-bp window centred on `pos`, + strand, as in the AlphaGenome
manifest:
  focal_alone    score(F)                        -> s(F | 0)
  focal_with_bg  score(B+F) - score(B)           -> s(F | B)   (two API requests)
  bg_alone       score(B), window centred on B   -> model-null definition of the background SNV
  replicate      150 focal_alone calls re-requested WITHOUT the cache (same sample as the AlphaGenome
                 manifest, call_id + 1,000,000): checks that the hosted model is deterministic.

Pre-registered score: condition UBERON:0008367 (breast epithelium), RNA_SEQ scorer, BRCA1 row, all 5 tracks
(models/alphagenome2/conditions/conditions_panel.tsv), the same as benchmark 01's AlphaGenome 2 arm.
"""
import argparse, gzip, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(ROOT))
sys.path.insert(0, os.path.join(REPO, "models", "alphagenome2"))
from client import score_variant_cached, provenance      # noqa: E402

from alphagenome.models.v2 import variant_scorers         # noqa: E402

CONDITION, GENE, L = "UBERON:0008367", "BRCA1", 1 << 20
SCORER = variant_scorers.RECOMMENDED_VARIANT_SCORERS["RNA_SEQ"]
OUT = os.path.join(HERE, "output")
FASTA = os.path.join(REPO, "benchmarks", "01_indel_phase_brca1", "data", "reference",
                     "grch38_chr17_41.5-44.7M.fa.gz")
CTX_START = 41_500_000                                     # 0-based start of the FASTA
SEQ = "".join(l.strip() for l in gzip.open(FASTA, "rt") if not l.startswith(">")).upper()


def parse_keys(keys: str):
    """'43045708:C>G;...' -> [(pos, ref, alt), ...]"""
    return [(int(k.split(":")[0]), k.split(":")[1].split(">")[0], k.split(">")[1]) for k in keys.split(";")]


def composite(edits):
    """SNV edits -> one length-preserving variant (pos, REF, ALT) on GRCh38."""
    lo, hi = min(p for p, _, _ in edits), max(p for p, _, _ in edits)
    ref = SEQ[lo - 1 - CTX_START: hi - CTX_START]
    alt = list(ref)
    for p, r, x in edits:
        if ref[p - lo] != r:
            raise ValueError(f"REF mismatch at {p}: genome {ref[p - lo]}, edit {r}")
        alt[p - lo] = x
    return lo, ref, "".join(alt)


def tracks(centre, edits, use_cache=True):
    lo, ref, alt = composite(edits)
    a = score_variant_cached("chr17", centre - L // 2, centre + L // 2, lo, ref, alt, CONDITION, (SCORER,),
                             use_cache=use_cache)[0]
    rows = np.where(a.obs["gene_name"].astype(str).to_numpy() == GENE)[0]
    names = a.var["name"].astype(str).tolist()
    return names, (np.asarray(a.X, np.float64)[rows[0]] if len(rows) else np.full(len(names), np.nan))


def score_call(r, replicate=False):
    F = [(int(r.pos), r.ref, r.alt)]
    if r.kind in ("focal_alone", "bg_alone"):
        names, x = tracks(int(r.pos), F, use_cache=not replicate)
    elif r.kind == "focal_with_bg":
        B = parse_keys(r.bg_keys)
        names, xbf = tracks(int(r.pos), B + F)
        _, xb = tracks(int(r.pos), B)
        x = xbf - xb
    else:
        raise ValueError(f"unknown kind {r.kind}")
    return int(r.call_id) + (1_000_000 if replicate else 0), names, x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="pilot: a stratified sample of N calls")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    C = pd.read_csv(os.path.join(ROOT, "data", "calls.tsv"), sep="\t", keep_default_na=False)
    man = pd.read_csv(os.path.join(ROOT, "alphagenome1_local", "output", "manifest.tsv"), sep="\t", usecols=["call_id"])
    rep_ids = set(man.call_id[man.call_id >= 1_000_000] - 1_000_000)
    if a.limit:   # cover every kind x tier in the pilot
        g = C.groupby(["kind", "tier"])
        k = max(1, a.limit // g.ngroups)
        C = C.loc[[i for _, d in g for i in d.sample(min(len(d), k), random_state=0).index]]
        rep_ids = set(list(rep_ids & set(C.call_id))[:5]) or set(C[C.kind == "focal_alone"].call_id[:3])
    jobs = [(r, False) for _, r in C.iterrows()] + [(r, True) for _, r in C[C.call_id.isin(rep_ids)].iterrows()]
    os.makedirs(OUT, exist_ok=True)

    t0, done, fails, rows, names = time.time(), 0, [], {}, None
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(score_call, r, rep): (int(r.call_id), rep) for r, rep in jobs}
        for f in as_completed(futs):
            try:
                cid, nm, x = f.result()
                names = names or nm
                if nm != names:
                    raise ValueError(f"call {cid}: track list differs from the first call")
                rows[cid] = x
            except Exception as e:
                fails.append((futs[f][0], futs[f][1], f"{type(e).__name__}: {e}"[:300]))
            done += 1
            if done % 500 == 0 or done == len(futs):
                rate = done / (time.time() - t0)
                print(f"{done}/{len(futs)} calls, {rate:.2f}/s, {len(fails)} failed, "
                      f"eta {(len(futs) - done) / rate / 60:.0f} min", flush=True)

    tag = f"_pilot{a.limit}" if a.limit else ""
    R = pd.DataFrame.from_dict(rows, orient="index", columns=names).rename_axis("call_id").sort_index()
    R.to_csv(os.path.join(OUT, f"raw_tracks_alphagenome2{tag}.tsv"), sep="\t")
    pd.DataFrame(fails, columns=["call_id", "replicate", "error"]).to_csv(
        os.path.join(OUT, f"errors{tag}.tsv"), sep="\t", index=False)
    json.dump(dict(provenance(), condition=CONDITION, gene=GENE, scorer=repr(SCORER), tracks=names,
                   method="composite variants: s(F|B) = score(B+F) - score(B) in the focal window",
                   n_calls=len(C), n_replicates=len(rep_ids), n_scored=len(R), n_failed=len(fails)),
              open(os.path.join(OUT, f"provenance{tag}.json"), "w"), indent=1)
    print(f"wrote {len(R)} rows ({len(fails)} failed) in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
