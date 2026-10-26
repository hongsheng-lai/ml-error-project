#!/usr/bin/env python3
"""Build REF / ALT input sequences for the benchmark calls, for any sequence model and any window length.

  from benchmark_inputs import iter_inputs
  for x in iter_inputs(length=131072):          # every row of data/calls.tsv
      ref_seq, alt_seq = x["ref_seq"], x["alt_seq"]   # both exactly `length` bp, already reverse-complemented for strand '-'
      ...                                        # score, then write call_id <tab> score for evaluate.py

Window (the convention of AlphaGenome's Variant.reference_interval.resize(L).shift(shift)):
  s0 = pos - 1, e0 = s0 + len(ref)              # 0-based REF span
  start = (s0 + e0 + 1) // 2 - L // 2 + shift   # so a positive shift moves the window right (variant left of centre)
REF = genome[start, start + L). ALT = the same window with REF replaced by ALT at the same start; an insertion is cut
at the right end and a deletion is filled with the following genome bases, so both stay L bp. This simple ALT rule is
ours; AlphaGenome's own score_variant (scripts/run/run_alphagenome.py) builds ALT and aligns indel outputs itself.
The 3.2 Mb reference (GRCh38 chr17:41,500,000-44,700,000) bounds the windows: L up to 1 Mb works for every call.
With L < 200 kb the +100 kb offset puts the variant outside the window; those calls are skipped.
`variant_offset` is the variant's position in the + strand window (before any reverse complement).

  python benchmark_inputs.py --length 16384 --head 3     # quick look
"""
import argparse, gzip, os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CTX_START = 41_500_000
_COMP = str.maketrans("ACGTN", "TGCAN")


def load_reference():
    with gzip.open(f"{HERE}/data/reference/grch38_chr17_41.5-44.7M.fa.gz", "rt") as fh:
        return "".join(l.strip() for l in fh if not l.startswith(">")).upper()


def window_start(pos, ref, length, shift):
    s0 = pos - 1; e0 = s0 + len(ref)
    return (s0 + e0 + 1) // 2 - length // 2 + shift


def iter_inputs(length=1 << 20, calls=None, genome=None, skip_outside=True):
    """Yield one dict per call; calls whose variant falls outside the window (only possible when |shift| > length/2) are skipped."""
    C = pd.read_csv(f"{HERE}/data/calls.tsv", sep="\t") if calls is None else calls
    G = load_reference() if genome is None else genome
    for r in C.itertuples():
        st = window_start(r.pos, r.ref, length, r.shift)
        a, b = st - CTX_START, st - CTX_START + length
        if a < 0 or b + 64 > len(G):
            raise ValueError(f"call {r.call_id}: window outside the shipped reference")
        v0 = r.pos - 1 - st                                   # variant start inside the window
        if v0 < 0 or v0 + len(r.ref) > length:                # e.g. offset +100 kb with a short window
            if skip_outside: continue
            raise ValueError(f"call {r.call_id}: variant outside a {length} bp window at shift {r.shift}")
        refw = G[a:b]
        assert refw[v0:v0 + len(r.ref)] == r.ref, r.call_id
        altw = (refw[:v0] + r.alt + G[a + v0 + len(r.ref):b + 64])[:length]
        if r.strand == "-":
            refw, altw = refw.translate(_COMP)[::-1], altw.translate(_COMP)[::-1]
        yield {"call_id": r.call_id, "var_idx": r.var_idx, "condition": r.condition, "strand": r.strand,
               "window_start": st, "variant_offset": v0, "ref_seq": refw, "alt_seq": altw}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--length", type=int, default=16384); ap.add_argument("--head", type=int, default=3)
    a = ap.parse_args()
    C = pd.read_csv(f"{HERE}/data/calls.tsv", sep="\t")
    n = 0
    for x in iter_inputs(a.length, C):
        if n < a.head:
            print(x["call_id"], x["condition"], x["strand"], x["window_start"], x["variant_offset"], len(x["ref_seq"]), len(x["alt_seq"]),
                  x["ref_seq"][x["variant_offset"] - 5:x["variant_offset"] + 10], x["alt_seq"][x["variant_offset"] - 5:x["variant_offset"] + 10])
        n += 1
    print(f"{n} calls OK at length {a.length}")
