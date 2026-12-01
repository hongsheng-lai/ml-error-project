#!/usr/bin/env python3
"""Score benchmark 02 with AlphaGenome 1 through the hosted API (no local weights needed).

  conda activate alphagenome2        # the 2.x client also serves AlphaGenome 1 (alphagenome.models.v1)
  python run.py --limit 30           # pilot
  python run.py                      # all calls (resumable: responses cached in models/alphagenome1/cache/)
  python make_scores.py
  python ../scripts/03_analyze.py --model alphagenome --scores alphagenome1_api/output/scores_alphagenome1_api.tsv \
         --out results/metrics_alphagenome1_api.json

Same composite-variant method as ../alphagenome2_api/run.py (validated in ../api_check_ag1/):
  focal_alone    score(F)                        -> s(F | 0)
  focal_with_bg  score(B+F) - score(B)           -> s(F | B)
  bg_alone       score(B), window centred on B
  replicate      the 150 manifest replicates, re-requested without the cache (call_id + 1,000,000)
1,048,576-bp window centred on pos, + strand: identical to ../alphagenome1_local/output/manifest.tsv (asserted).
Score: the pre-registered AlphaGenome 1 definition of ../alphagenome1_local/score_rna.py (make_scores.py): all BRCA1
RNA_SEQ tracks (recommended GeneMaskLFCScorer, every tissue), per-track MAD over the core focal_alone calls.
"""
import argparse, gzip, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(ROOT))
sys.path.insert(0, os.path.join(REPO, "models", "alphagenome1"))
from client import gene_row_cached, provenance          # noqa: E402

GENE, L = "BRCA1", 1 << 20
OUT = os.path.join(HERE, "output")
FASTA = os.path.join(REPO, "benchmarks", "01_indel_phase_brca1", "data", "reference",
                     "grch38_chr17_41.5-44.7M.fa.gz")
CTX_START = 41_500_000                                   # 0-based start of the FASTA
SEQ = "".join(l.strip() for l in gzip.open(FASTA, "rt") if not l.startswith(">")).upper()


def parse_keys(keys: str):
    """'43045708:C>G;...' -> [(pos, ref, alt), ...]  (as ../alphagenome2_api/run.py)"""
    return [(int(k.split(":")[0]), k.split(":")[1].split(">")[0], k.split(">")[1]) for k in keys.split(";")]


def composite(edits):
    """SNV edits -> one length-preserving variant (pos, REF, ALT) on GRCh38  (as ../alphagenome2_api/run.py)."""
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
    return gene_row_cached("chr17", centre - L // 2, centre + L // 2, lo, ref, alt, GENE, use_cache=use_cache)


def score_call(r, replicate=False):
    F = [(int(r.pos), r.ref, r.alt)]
    if r.kind in ("focal_alone", "bg_alone"):
        names, x = tracks(int(r.pos), F, use_cache=not replicate)
    elif r.kind == "focal_with_bg":
        B = parse_keys(r.bg_keys)
        names, xbf = tracks(int(r.pos), B + F)
        nb, xb = tracks(int(r.pos), B)
        assert nb == names
        x = xbf.astype(np.float64) - xb
    else:
        raise ValueError(f"unknown kind {r.kind}")
    return int(r.call_id) + (1_000_000 if replicate else 0), names, np.asarray(x, np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    C = pd.read_csv(os.path.join(ROOT, "data", "calls.tsv"), sep="\t", keep_default_na=False)
    man = pd.read_csv(os.path.join(ROOT, "alphagenome1_local", "output", "manifest.tsv"), sep="\t",
                      usecols=["call_id", "pos", "win_start"])
    m0 = man[man.call_id < 1_000_000].set_index("call_id")
    chk = C.set_index("call_id").join(m0, rsuffix="_m", how="inner")
    assert (chk.win_start == chk.pos - L // 2).all(), "window differs from the AlphaGenome manifest"
    rep_ids = set(man.call_id[man.call_id >= 1_000_000] - 1_000_000)
    if a.limit:
        g = C.groupby(["kind", "tier"])
        k = max(1, a.limit // g.ngroups)
        C = C.loc[[i for _, d in g for i in d.sample(min(len(d), k), random_state=0).index]]
        rep_ids = set(C[C.kind == "focal_alone"].call_id[:3])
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
            except Exception as e:      # noqa: BLE001
                fails.append((futs[f][0], futs[f][1], f"{type(e).__name__}: {e}"[:300]))
            done += 1
            if done % 500 == 0 or done == len(futs):
                rate = done / (time.time() - t0)
                print(f"{done}/{len(futs)} calls, {rate:.2f}/s, {len(fails)} failed, "
                      f"eta {(len(futs) - done) / rate / 60:.0f} min", flush=True)

    tag = f"_pilot{a.limit}" if a.limit else ""
    R = pd.DataFrame.from_dict(rows, orient="index", columns=names).rename_axis("call_id").sort_index()
    R = R.loc[:, R.notna().any()]                  # drop opposite-strand tracks (NaN for BRCA1)
    R.to_parquet(os.path.join(OUT, f"raw_tracks_alphagenome1_api{tag}.parquet"))
    pd.DataFrame(fails, columns=["call_id", "replicate", "error"]).to_csv(
        os.path.join(OUT, f"errors{tag}.tsv"), sep="\t", index=False)
    json.dump(dict(provenance(), gene=GENE, scorer="RECOMMENDED_VARIANT_SCORERS['RNA_SEQ'] (GeneMaskLFCScorer)",
                   n_tracks=R.shape[1], method="composite variants: s(F|B) = score(B+F) - score(B)",
                   n_calls=len(C), n_replicates=len(rep_ids), n_scored=len(R), n_failed=len(fails)),
              open(os.path.join(OUT, f"provenance{tag}.json"), "w"), indent=1)
    print(f"wrote {len(R)} rows x {R.shape[1]} tracks ({len(fails)} failed) in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
