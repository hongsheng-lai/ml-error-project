#!/usr/bin/env python3
"""Does the composite-variant workaround reproduce what local weights would compute? (AlphaGenome 1, API only)

The local-weights arm (../alphagenome1_local/run_ag.py) edits background B into the 1 Mb context and scores focal F:
    s_loc(F|B) = LFC over the BRCA1 exon mask of  pred(ctx+B+F)  vs  pred(ctx+B)
The API workaround (../alphagenome2_api/run.py) cannot edit the context, so it sends composites:
    s_api(F|B) = score_variant(B+F) - score_variant(B)

No AlphaGenome 1 weights are available, so the local arm is EMULATED through the API: predict_sequence() takes any
sequence, so we build ctx+B and ctx+B+F ourselves and compute the gene-mask LFC with the scorer's own formula
(alphagenome_research .../variant_scoring/gene_mask.py):
    LFC = log(mean_mask(ALT) + 1e-3) - log(mean_mask(REF) + 1e-3)
    mask = union of exons of every BRCA1 transcript whose TSS lies in the window (GENCODE v46, the model's GTF)

Three checks, per track, in units of the benchmark-01 per-track MAD:
  A  formula   score_variant(F)          vs  LFC(pred(ctx), pred(ctx+F))        our emulation == the server scorer?
  B  composite score_variant(B), (B+F)   vs  LFC(pred(ctx), pred(ctx+B)), ...   composite == plain substitution?
  C  eps       s_api(F|B) - s_api(F|0)   vs  s_loc(F|B) - s_loc(F|0)            the quantity benchmark 02 analyses

Tracks: the BRCA1-strand ('-' or '.') RNA-seq tracks of a few breast ontology terms (5 tracks), so 1-bp predictions
stay small. The identity is per track, so a subset of tracks is a valid test.

  python check_composite.py --per-tier 5
"""
import argparse, gzip, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from dotenv import load_dotenv

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(ROOT))
B01 = os.path.join(REPO, "benchmarks", "01_indel_phase_brca1")
load_dotenv(os.path.join(REPO, ".env")); load_dotenv(os.path.expanduser("~/.env"))

from alphagenome.data import genome                                  # noqa: E402
from alphagenome.models.v1 import dna_client, dna_output, variant_scorers  # noqa: E402

L, GENE, CTX_START, EPS = 1 << 20, "BRCA1", 41_500_000, 1e-3
TERMS = ["UBERON:0008367", "CL:0002327", "CL:0002326"]   # breast epithelium, mammary epithelial, luminal epithelial
SCORER = variant_scorers.RECOMMENDED_VARIANT_SCORERS["RNA_SEQ"]
OUT = os.path.join(HERE, "output")
SEQ = "".join(l.strip() for l in gzip.open(f"{B01}/data/reference/grch38_chr17_41.5-44.7M.fa.gz", "rt")
              if not l.startswith(">")).upper()

_g = pd.read_feather(os.path.join(REPO, "models", "alphagenome2", "reference", "gencode.v46.annotation.gtf.gz.feather"),
                     columns=["Feature", "Start", "End", "Strand", "gene_name", "transcript_id"])
_g = _g[_g.gene_name == GENE]
TX = _g[_g.Feature == "transcript"]
EXONS = _g[_g.Feature == "exon"]
_z = np.load(f"{B01}/alphagenome1_local/rna_seq_brca1_tracks.npz", allow_pickle=True)
MAD = pd.Series(_z["mad"].astype(float), index=list(_z["track"]))

_tl = threading.local()


def client():
    if not hasattr(_tl, "m"):
        _tl.m = dna_client.create(os.environ["ALPHAGENOME_API_KEY"])
    return _tl.m


def retry(fn, tries=5):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:          # noqa: BLE001
            if i == tries - 1:
                msg = str(e).replace(os.environ.get("ALPHAGENOME_API_KEY", "@@"), "<key>")
                raise RuntimeError(f"{type(e).__name__}: {msg[:300]}") from None
            time.sleep(2 ** i)


def mask(ws):
    """Scorer's EXONS mask: OR of the exons of transcripts with TSS in [ws, ws+L)."""
    tss = np.where(TX.Strand == "-", TX.End, TX.Start)
    keep = set(TX.transcript_id[(tss >= ws) & (tss < ws + L)])
    m = np.zeros(L, bool)
    for s, e in EXONS[EXONS.transcript_id.isin(keep)][["Start", "End"]].itertuples(index=False):
        m[max(s - ws, 0):min(e - ws, L)] = True
    return m, len(keep)


def edited(ws, edits):
    s = list(SEQ[ws - CTX_START: ws - CTX_START + L])
    for p, r, a in edits:
        assert s[p - 1 - ws] == r, (p, s[p - 1 - ws], r)
        s[p - 1 - ws] = a
    return "".join(s)


def predict_means(ws, edits, m):
    """Mean 1-bp RNA-seq prediction over the BRCA1 mask, per track (BRCA1-strand tracks only)."""
    out = retry(lambda: client().predict_sequence(edited(ws, edits), requested_outputs=[dna_output.OutputType.RNA_SEQ],
                                                  ontology_terms=TERMS))
    td = out.rna_seq
    md = td.metadata
    sel = (md.strand != "+").to_numpy()
    key = (md.name.astype(str) + "|.").to_numpy()[sel]   # score_variant merges a gene's own-strand track into '.' 
    v = np.asarray(td.values, np.float64)[:, sel]
    assert v.shape[0] == L, v.shape
    return pd.Series(v[m].mean(0), index=key)


def composite(edits):
    lo, hi = min(p for p, _, _ in edits), max(p for p, _, _ in edits)
    ref = SEQ[lo - 1 - CTX_START: hi - CTX_START]
    alt = list(ref)
    for p, r, x in edits:
        assert ref[p - lo] == r, (p, ref[p - lo], r)
        alt[p - lo] = x
    return lo, ref, "".join(alt)


def api_score(ws, edits):
    lo, ref, alt = composite(edits)
    var = genome.Variant("chr17", lo, ref, alt)
    a = retry(lambda: client().score_variant(genome.Interval("chr17", ws, ws + L), var, [SCORER]))[0]
    rows = np.where(a.obs["gene_name"].astype(str).to_numpy() == GENE)[0]
    key = (a.var["name"].astype(str) + "|" + a.var["strand"].astype(str)).to_numpy()
    return pd.Series(np.asarray(a.X, np.float64)[rows[0]], index=key)


def parse(keys):
    return [(int(k.split(":")[0]), k.split(":")[1].split(">")[0], k.split(">")[1]) for k in keys.split(";")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-tier", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    C = pd.read_csv(os.path.join(ROOT, "data", "calls.tsv"), sep="\t", keep_default_na=False)
    W = C[C.kind == "focal_with_bg"]
    pick = []
    for t, d in W.groupby("tier"):   # spread over subtiers (distance bands, doses, ...)
        d = d.sample(frac=1, random_state=0)
        pick += list(d.groupby("subtier").head(1).index[:a.per_tier])
        pick += list(d.index.difference(pick)[:max(0, a.per_tier - len(d.subtier.unique()))])
    P = W.loc[sorted(set(pick))].reset_index(drop=True)
    print(f"{len(P)} pairs: {P.tier.value_counts().to_dict()}", flush=True)

    def one(r):
        ws = int(r.pos) - L // 2
        m, ntx = mask(ws)
        F, B = [(int(r.pos), r.ref, r.alt)], parse(r.bg_keys)
        e = {k: predict_means(ws, ed, m) for k, ed in [("0", []), ("F", F), ("B", B), ("BF", B + F)]}
        s = {k: api_score(ws, ed) for k, ed in [("F", F), ("B", B), ("BF", B + F)]}
        tr = e["0"].index.intersection(s["F"].index)
        lfc = lambda x, y: np.log(e[y][tr] + EPS) - np.log(e[x][tr] + EPS)   # noqa: E731
        rec = dict(call_id=int(r.call_id), tier=r.tier, subtier=r.subtier, n_bg=len(B), n_tx=ntx,
                   span=max(p for p, _, _ in B + F) - min(p for p, _, _ in B + F))
        rows = []
        for t in tr:
            rows.append(dict(rec, track=t, mad=MAD.get(t, np.nan),
                             api_F=s["F"][t], emu_F=lfc("0", "F")[t],
                             api_B=s["B"][t], emu_B=lfc("0", "B")[t],
                             api_BF=s["BF"][t], emu_BF=lfc("0", "BF")[t],
                             eps_api=s["BF"][t] - s["B"][t] - s["F"][t],
                             eps_loc=lfc("B", "BF")[t] - lfc("0", "F")[t]))
        return rows

    t0, res, fails = time.time(), [], []
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (r, f) in enumerate([(r, ex.submit(one, r)) for r in P.itertuples()]):
            try:
                res += f.result()
            except Exception as e:      # noqa: BLE001
                fails.append((int(r.call_id), f"{type(e).__name__}: {e}"[:300]))
            print(f"  {i + 1}/{len(P)} pairs, {(time.time() - t0) / 60:.1f} min, {len(fails)} failed", flush=True)

    os.makedirs(OUT, exist_ok=True)
    D = pd.DataFrame(res)
    D.to_csv(os.path.join(OUT, "composite_check.tsv"), sep="\t", index=False)
    summ = {}
    for name, x, y in [("A_formula", "api_F", "emu_F"), ("B_composite_B", "api_B", "emu_B"),
                       ("B_composite_BF", "api_BF", "emu_BF"), ("C_eps", "eps_api", "eps_loc")]:
        d = (D[x] - D[y]).abs() / D["mad"]
        summ[name] = dict(n=int(d.notna().sum()), max_abs_diff_mad=float(d.max()), median_abs_diff_mad=float(d.median()),
                          max_abs_diff_raw=float((D[x] - D[y]).abs().max()), pearson=float(D[x].corr(D[y])))
    summ["eps_scale"] = dict(median_abs_eps_loc_mad=float((D.eps_loc.abs() / D.mad).median()),
                             max_abs_eps_loc_mad=float((D.eps_loc.abs() / D.mad).max()))
    summ["failed"] = fails
    json.dump(summ, open(os.path.join(OUT, "composite_check_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
