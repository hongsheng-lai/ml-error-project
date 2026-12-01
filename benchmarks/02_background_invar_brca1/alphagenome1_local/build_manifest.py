#!/usr/bin/env python3
"""Turn data/calls.tsv into an AlphaGenome manifest (benchmark 01 run-2 format) + edits.json.

One row = one score_variant() call on a 1,048,576-bp window centred on the focal SNV (offset 0, + strand).
focal_alone / bg_alone -> context "grch38"; focal_with_bg -> context "edit", edit_key = pair_id, whose edit list
writes the background SNVs into GRCh38 (SNVs only, so the served start never moves).
Adds REPLICATES: a second copy of 150 focal_alone calls (call_id + 1_000_000) to measure the within-job floor.
Outputs: output/manifest.tsv, output/edits.json
"""
import json, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
L = 1 << 20
C = pd.read_csv(f"{ROOT}/data/calls.tsv", sep="\t", keep_default_na=False)
codes = {k: i for i, k in enumerate(pd.unique(C.focal_id))}         # integer per focal (runner shards on var_idx)
M = pd.DataFrame(dict(call_id=C.call_id, var_idx=C.focal_id.map(codes), clinvar_id=-1, chrom="chr17",
                      pos=C.pos, ref=C.ref, alt=C.alt, var_type="SNV", family=C.tier, condition=C.subtier,
                      seq_len=L, shift=0, win_start=C.pos - L // 2, strand="+",
                      context=np.where(C.kind == "focal_with_bg", "edit", "grch38"),
                      edit_key=np.where(C.kind == "focal_with_bg", C.pair_id, ""),
                      benign_key="", hap_scaffold_pos0=-1, kind=C.kind, focal_id=C.focal_id))
rep = M[(M.kind == "focal_alone") & M.focal_id.str.startswith("F")].sample(150, random_state=20261105).copy()
rep["call_id"] += 1_000_000; rep["kind"] = "replicate"; rep["family"] = "T0rep"
M = pd.concat([M, rep], ignore_index=True)
edits = {}
for r in C[C.kind == "focal_with_bg"].itertuples():
    edits[r.pair_id] = [[int(k.split(":")[0]) - 1, int(k.split(":")[0]), k.split(">")[1], k.split(":")[1].split(">")[0]]
                        for k in r.bg_keys.split(";")]
os.makedirs(f"{HERE}/output", exist_ok=True)
M.to_csv(f"{HERE}/output/manifest.tsv", sep="\t", index=False)
json.dump(edits, open(f"{HERE}/output/edits.json", "w"))
print(f"{len(M)} calls ({M.kind.value_counts().to_dict()}), {len(edits)} edit lists -> {HERE}/output/")
