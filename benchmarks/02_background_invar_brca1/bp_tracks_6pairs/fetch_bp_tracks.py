#!/usr/bin/env python3
"""Fetch base-pair-resolution RNA-seq coverage tracks across the BRCA1 MANE gene span
(chr17:43044294-43125364, 81,070 bp) for 6 representative Benchmark 02 pairs (1 per tier:
N1, N2, N3, P1, P2, L1) using both AlphaGenome 1 API and AlphaGenome 2 API
(breast epithelium UBERON:0008367).

For each pair (focal F, background B), we fetch 3 calls in F's 1,048,576-bp window (+ strand):
  1. focal_alone   : F vs WT       -> gives WT (ref) and F (alt) coverage
  2. bg_only       : B vs WT       -> gives WT (ref) and B (alt) coverage
  3. bg_plus_focal : B+F vs WT     -> gives WT (ref) and B+F (alt) coverage

Outputs (in this directory):
  selected_pairs.tsv
  bp_tracks_alphagenome1_api.npz
  bp_tracks_alphagenome2_api.npz
"""
from __future__ import annotations

import gzip
import os
import time

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from alphagenome.data import genome
from alphagenome.models.v1 import dna_client as dc1
from alphagenome.models.v2 import dna_client as dc2

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(BENCH))

load_dotenv(os.path.join(REPO, ".env"))
load_dotenv(os.path.expanduser("~/.env"))

SELECTED_PAIR_IDS = ["p01948", "p08805", "p08202", "p11379", "p12080", "p13078"]
SEQ_LEN = 1 << 20  # 1,048,576 bp
REGION_START = 43044294
REGION_END = 43125364
CONDITION_ONTOLOGY = "UBERON:0008367"

FASTA = os.path.join(
    REPO, "benchmarks", "01_indel_phase_brca1", "data", "reference", "grch38_chr17_41.5-44.7M.fa.gz"
)
CTX_START = 41_500_000
SEQ = "".join(l.strip() for l in gzip.open(FASTA, "rt") if not l.startswith(">")).upper()


def parse_keys(keys: str):
    return [(int(k.split(":")[0]), k.split(":")[1].split(">")[0], k.split(">")[1]) for k in keys.split(";")]


def composite(edits):
    lo, hi = min(p for p, _, _ in edits), max(p for p, _, _ in edits)
    ref = SEQ[lo - 1 - CTX_START : hi - CTX_START]
    alt = list(ref)
    for p, r, x in edits:
        if ref[p - lo] != r:
            raise ValueError(f"REF mismatch at {p}: genome {ref[p - lo]}, edit {r}")
        alt[p - lo] = x
    return lo, ref, "".join(alt)


def build_call_table() -> pd.DataFrame:
    P = pd.read_csv(os.path.join(BENCH, "data", "pairs.tsv"), sep="\t", keep_default_na=False)
    F = pd.read_csv(os.path.join(BENCH, "data", "focal.tsv"), sep="\t", keep_default_na=False)
    sub = P[P["pair_id"].isin(SELECTED_PAIR_IDS)].merge(
        F[["focal_id", "pos", "ref", "alt", "label", "category", "hgvs_c", "hgvs_p"]],
        on="focal_id",
        how="left",
    )
    order = {pid: i for i, pid in enumerate(SELECTED_PAIR_IDS)}
    sub["_o"] = sub["pair_id"].map(order)
    sub = sub.sort_values("_o").drop(columns=["_o"]).reset_index(drop=True)

    rows = []
    for _, r in sub.iterrows():
        f_edit = (int(r["pos"]), str(r["ref"]), str(r["alt"]))
        b_edits = parse_keys(str(r["bg_keys"]))
        f_iv = genome.Variant("chr17", f_edit[0], f_edit[1], f_edit[2]).reference_interval.resize(SEQ_LEN)

        for state, edits in [
            ("focal_alone", [f_edit]),
            ("bg_only", b_edits),
            ("bg_plus_focal", b_edits + [f_edit]),
        ]:
            lo, ref_s, alt_s = composite(edits)
            rows.append(
                {
                    "pair_id": r["pair_id"],
                    "tier": r["tier"],
                    "subtier": r["subtier"],
                    "band": r["band"],
                    "state": state,
                    "focal_id": r["focal_id"],
                    "focal_pos": f_edit[0],
                    "focal_ref": f_edit[1],
                    "focal_alt": f_edit[2],
                    "hgvs_c": r["hgvs_c"],
                    "hgvs_p": r["hgvs_p"],
                    "n_bg": int(r["n_bg"]),
                    "min_dist": int(r["min_dist"]),
                    "win_start": int(f_iv.start),
                    "win_end": int(f_iv.end),
                    "strand": "+",
                    "comp_pos": int(lo),
                    "comp_span_bp": len(ref_s),
                    "bg_keys": r["bg_keys"],
                    "note": r["note"],
                }
            )
    return pd.DataFrame(rows)


def crop_brca1(track_data) -> np.ndarray:
    iv = track_data.interval
    i0 = REGION_START - iv.start
    i1 = REGION_END - iv.start
    assert 0 <= i0 < i1 <= track_data.values.shape[0], f"BRCA1 region outside {iv}"
    return np.asarray(track_data.values[i0:i1], dtype=np.float16)


def fetch_model(sub: pd.DataFrame, model_tag: str, key: str) -> None:
    out_path = os.path.join(HERE, f"bp_tracks_{model_tag}.npz")
    client = dc1.create(key) if model_tag == "alphagenome1_api" else dc2.create(key)

    refs, alts = [], []
    track_name, track_strand = None, None
    t0 = time.time()
    for i, r in sub.iterrows():
        f_edit = (int(r["focal_pos"]), str(r["focal_ref"]), str(r["focal_alt"]))
        b_edits = parse_keys(str(r["bg_keys"]))
        if r["state"] == "focal_alone":
            edits = [f_edit]
        elif r["state"] == "bg_only":
            edits = b_edits
        else:
            edits = b_edits + [f_edit]
        lo, ref_s, alt_s = composite(edits)
        var = genome.Variant(chromosome="chr17", position=lo, reference_bases=ref_s, alternate_bases=alt_s)
        iv = genome.Interval("chr17", int(r["win_start"]), int(r["win_end"]), strand="+")

        if model_tag == "alphagenome1_api":
            res = client.predict_variant(
                iv,
                var,
                requested_outputs=[dc1.OutputType.RNA_SEQ],
                ontology_terms=[CONDITION_ONTOLOGY],
            )
        else:
            res = client.predict_variant(
                iv,
                var,
                requested_outputs=[dc2.OutputType.RNA_SEQ],
                condition=CONDITION_ONTOLOGY,
            )
        ref_td = res.reference.rna_seq
        alt_td = res.alternate.rna_seq
        if track_name is None:
            track_name = ref_td.metadata["name"].astype(str).to_numpy()
            track_strand = ref_td.metadata["strand"].astype(str).to_numpy()
        refs.append(crop_brca1(ref_td))
        alts.append(crop_brca1(alt_td))
        print(
            f"  [{model_tag}] {i + 1:2d}/{len(sub)} {r['pair_id']} ({r['tier']}) {r['state']:14s} "
            f"({time.time() - t0:.1f}s)",
            flush=True,
        )

    np.savez_compressed(
        out_path,
        pair_id=sub["pair_id"].astype(str).to_numpy(),
        tier=sub["tier"].astype(str).to_numpy(),
        subtier=sub["subtier"].astype(str).to_numpy(),
        state=sub["state"].astype(str).to_numpy(),
        focal_id=sub["focal_id"].astype(str).to_numpy(),
        focal_pos=sub["focal_pos"].to_numpy(dtype=np.int64),
        win_start=sub["win_start"].to_numpy(dtype=np.int64),
        win_end=sub["win_end"].to_numpy(dtype=np.int64),
        region_start=np.int64(REGION_START),
        region_end=np.int64(REGION_END),
        track_name=track_name,
        track_strand=track_strand,
        ref=np.stack(refs, axis=0),
        alt=np.stack(alts, axis=0),
    )
    mb = os.path.getsize(out_path) / 1e6
    print(f"Saved {out_path} ({mb:.2f} MB, shape={np.stack(refs, axis=0).shape})", flush=True)


def main() -> None:
    key = os.environ.get("ALPHAGENOME_API_KEY", "").strip()
    if not key:
        raise RuntimeError("ALPHAGENOME_API_KEY not found in .env or ~/.env")

    sub = build_call_table()
    tsv_path = os.path.join(HERE, "selected_pairs.tsv")
    sub.to_csv(tsv_path, sep="\t", index=False)
    print(f"Wrote {tsv_path} ({len(sub)} calls across {sub['pair_id'].nunique()} pairs)", flush=True)

    fetch_model(sub, "alphagenome1_api", key)
    fetch_model(sub, "alphagenome2_api", key)


if __name__ == "__main__":
    main()
