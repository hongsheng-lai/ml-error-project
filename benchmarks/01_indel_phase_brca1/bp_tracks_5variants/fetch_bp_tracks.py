#!/usr/bin/env python3
"""Fetch base-pair-resolution RNA-seq coverage tracks across the BRCA1 MANE gene span
(chr17:43044294-43125364, 81,070 bp) for 5 representative variants under core nuisance shifts,
using both AlphaGenome 1 API and AlphaGenome 2 API (breast epithelium UBERON:0008367).

  conda activate alphagenome2
  python fetch_bp_tracks.py

Outputs (in this directory):
  selected_variants.tsv
  bp_tracks_alphagenome1_api.npz
  bp_tracks_alphagenome2_api.npz
"""
from __future__ import annotations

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

SELECTED_VAR_IDXS = [100910, 198, 14, 3142, 200228]
CONDITIONS = ["offset0", "offset1", "offset128", "rc", "right_plus"]
REGION_START = 43044294
REGION_END = 43125364
CONDITION_ONTOLOGY = "UBERON:0008367"


def build_call_table() -> pd.DataFrame:
    V = pd.read_csv(os.path.join(BENCH, "data", "variants.tsv"), sep="\t")
    C = pd.read_csv(os.path.join(BENCH, "data", "calls.tsv"), sep="\t")
    sub = C[C["var_idx"].isin(SELECTED_VAR_IDXS) & C["condition"].isin(CONDITIONS)].copy()
    sub = sub.merge(
        V[["var_idx", "label", "category", "consequence", "len_change", "abs_len_change", "set"]],
        on="var_idx",
        how="left",
    )
    order_v = {v: i for i, v in enumerate(SELECTED_VAR_IDXS)}
    order_c = {c: i for i, c in enumerate(CONDITIONS)}
    sub["_ov"] = sub["var_idx"].map(order_v)
    sub["_oc"] = sub["condition"].map(order_c)
    sub = sub.sort_values(["_ov", "_oc"]).drop(columns=["_ov", "_oc"]).reset_index(drop=True)
    return sub


def build_var_interval(r):
    var = genome.Variant(chromosome="chr17", position=int(r.pos), reference_bases=r.ref, alternate_bases=r.alt)
    iv = var.reference_interval.resize(int(r.seq_len)).shift(int(r["shift"]))
    assert iv.start == int(r.win_start) and iv.end == int(r.win_end), (
        f"call {r.call_id}: {iv} != [{r.win_start}, {r.win_end})"
    )
    if r.strand == "-":
        iv = genome.Interval(iv.chromosome, iv.start, iv.end, strand="-")
    return var, iv


def crop_brca1(track_data) -> np.ndarray:
    iv = track_data.interval
    i0 = REGION_START - iv.start
    i1 = REGION_END - iv.start
    assert 0 <= i0 < i1 <= track_data.values.shape[0], f"BRCA1 region outside {iv}"
    return np.asarray(track_data.values[i0:i1], dtype=np.float16)


def fetch_model(sub: pd.DataFrame, model_tag: str, key: str) -> None:
    out_path = os.path.join(HERE, f"bp_tracks_{model_tag}.npz")
    if model_tag == "alphagenome1_api":
        client = dc1.create(key)
    else:
        client = dc2.create(key)

    refs, alts = [], []
    track_name, track_strand = None, None
    t0 = time.time()
    for i, r in sub.iterrows():
        var, iv = build_var_interval(r)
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
            f"  [{model_tag}] {i + 1:2d}/{len(sub)} call_id={r.call_id} var_idx={r.var_idx} {r.condition:10s} "
            f"({time.time() - t0:.1f}s)",
            flush=True,
        )

    np.savez_compressed(
        out_path,
        call_id=sub["call_id"].to_numpy(dtype=np.int64),
        var_idx=sub["var_idx"].to_numpy(dtype=np.int64),
        condition=sub["condition"].astype(str).to_numpy(),
        strand=sub["strand"].astype(str).to_numpy(),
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
    tsv_path = os.path.join(HERE, "selected_variants.tsv")
    sub.to_csv(tsv_path, sep="\t", index=False)
    print(f"Wrote {tsv_path} ({len(sub)} calls across {sub['var_idx'].nunique()} variants)", flush=True)

    fetch_model(sub, "alphagenome1_api", key)
    fetch_model(sub, "alphagenome2_api", key)


if __name__ == "__main__":
    main()
