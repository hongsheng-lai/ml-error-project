#!/usr/bin/env python3
"""Score benchmark 01's call manifest with AlphaGenome 2 through the hosted API.

  conda activate alphagenome2
  python run.py --limit 30          # pilot: windows, strands, timing
  python run.py                     # all 19,541 calls (resumable: responses are cached)
  python make_scores.py             # raw tracks -> scalar score per call

Same calls as the AlphaGenome 1 replay (../data/calls.tsv), so every call_id pairs with its AlphaGenome 1 score.
Pre-registered score (models/alphagenome2/conditions/conditions_panel.tsv, frozen 2026-11-22):
  condition UBERON:0008367 (breast epithelium), recommended RNA_SEQ scorer (GeneMaskLFCScorer, DIFF_MEAN),
  BRCA1 row, all 5 RNA-seq tracks. make_scores.py divides each track by its MAD over the baseline calls of the
  1,589 core Pathogenic variants and averages the tracks, as for AlphaGenome 1 (scripts/run/ag_data.py).

Windows are built exactly as in ../alphagenome1_api/ag_api.py: resize and shift on the strandless interval, set the
strand last (the use_strand trap), then assert against the manifest's win_start / win_end.
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(BENCH))
sys.path.insert(0, os.path.join(REPO, "models", "alphagenome2"))
from client import score_variant_cached, provenance      # noqa: E402

from alphagenome.data import genome                      # noqa: E402
from alphagenome.models.v2 import variant_scorers         # noqa: E402

CONDITION = "UBERON:0008367"
GENE = "BRCA1"
SCORER = variant_scorers.RECOMMENDED_VARIANT_SCORERS["RNA_SEQ"]
OUT = os.path.join(HERE, "output")


def window(r):
    var = genome.Variant(chromosome="chr17", position=int(r.pos), reference_bases=r.ref, alternate_bases=r.alt)
    iv = var.reference_interval.resize(int(r.seq_len)).shift(int(r["shift"]))
    if iv.start != int(r.win_start) or iv.end != int(r.win_end):
        raise ValueError(f"call {r.call_id}: window {iv} != manifest [{r.win_start}, {r.win_end})")
    return iv


def score_call(r):
    iv = window(r)
    a = score_variant_cached("chr17", iv.start, iv.end, int(r.pos), r.ref, r.alt, CONDITION, (SCORER,),
                             strand=r.strand)[0]
    rows = np.where(a.obs["gene_name"].astype(str).to_numpy() == GENE)[0]
    names = a.var["name"].astype(str).tolist()
    x = np.asarray(a.X, np.float64)[rows[0]] if len(rows) else np.full(len(names), np.nan)
    return int(r.call_id), names, x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="pilot: a stratified sample of N calls")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    C = pd.read_csv(os.path.join(BENCH, "data", "calls.tsv"), sep="\t")
    if a.limit:   # cover every family and both strands in the pilot
        k = max(1, a.limit // C.groupby(["family", "strand"]).ngroups)
        idx = [i for _, g in C.groupby(["family", "strand"]) for i in g.sample(min(len(g), k), random_state=0).index]
        C = C.loc[idx].head(a.limit)
    os.makedirs(OUT, exist_ok=True)

    t0, done, fails, rows, names = time.time(), 0, [], {}, None
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(score_call, r): r.call_id for _, r in C.iterrows()}
        for f in as_completed(futs):
            try:
                cid, nm, x = f.result()
                names = names or nm
                if nm != names:
                    raise ValueError(f"call {cid}: track list differs from the first call")
                rows[cid] = x
            except Exception as e:
                fails.append((futs[f], f"{type(e).__name__}: {e}"[:300]))
            done += 1
            if done % 500 == 0 or done == len(futs):
                rate = done / (time.time() - t0)
                print(f"{done}/{len(futs)} calls, {rate:.2f}/s, {len(fails)} failed, "
                      f"eta {(len(futs) - done) / rate / 60:.0f} min", flush=True)

    tag = f"_pilot{a.limit}" if a.limit else ""
    R = pd.DataFrame.from_dict(rows, orient="index", columns=names).rename_axis("call_id").sort_index()
    R.to_csv(os.path.join(OUT, f"raw_tracks_alphagenome2{tag}.tsv"), sep="\t")
    pd.DataFrame(fails, columns=["call_id", "error"]).to_csv(os.path.join(OUT, f"errors{tag}.tsv"), sep="\t",
                                                             index=False)
    json.dump(dict(provenance(), condition=CONDITION, gene=GENE, scorer=repr(SCORER), tracks=names,
                   n_calls=len(C), n_scored=len(R), n_failed=len(fails),
                   n_missing_gene=int(R.isna().all(axis=1).sum())),
              open(os.path.join(OUT, f"provenance{tag}.json"), "w"), indent=1)
    print(f"wrote {len(R)} calls ({len(fails)} failed) in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
