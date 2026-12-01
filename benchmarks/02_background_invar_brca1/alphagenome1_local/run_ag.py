#!/usr/bin/env python3
"""Score output/manifest.tsv with local AlphaGenome weights, reusing benchmark 01's runner pieces.

Imports build_model / scorer_list / FeatureIndex / flatten / ContextExtractor from
../../01_indel_phase_brca1/scripts/run/run_alphagenome.py and EditedContext from its contexts.py, so the model,
scorers and sequence serving are exactly benchmark 01's. Output: output/shard_NNN/part_*.npz (call_id, raw,
quantile) + features.tsv, the same layout as benchmark 01. Resumable.

Prerequisites (benchmark 01 scripts/run/env_setup.sh and scripts/prep/01_download.sh):
  AG_CHECKPOINT   local google/alphagenome-all-folds weights (gated on Hugging Face)
  AG_ANNOTATION   folder with the GENCODE v46 feathers + calibration_scores.pb
"""
import argparse, gzip, json, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
B01 = f"{os.path.dirname(ROOT)}/01_indel_phase_brca1"
sys.path.insert(0, f"{B01}/scripts/run")
import run_alphagenome as R01          # noqa: E402  (module import only: its main() is not run)
from contexts import EditedContext     # noqa: E402
CTX_START = 41_500_000

ap = argparse.ArgumentParser()
ap.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--manifest", default=f"{HERE}/output/manifest.tsv")
ap.add_argument("--edits", default=f"{HERE}/output/edits.json")
ap.add_argument("--out", default=f"{HERE}/output")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
R01.DATA = os.path.dirname(os.environ.get("AG_ANNOTATION", f"{B01}/scripts/data/annotation").rstrip("/"))
args01 = argparse.Namespace(checkpoint=os.environ["AG_CHECKPOINT"], cpu=False)

M = pd.read_csv(a.manifest, sep="\t", keep_default_na=False)
M = M[M.var_idx % a.nshards == a.shard]
out = f"{a.out}/shard_{a.shard:03d}"; os.makedirs(out, exist_ok=True)
done = set()
for f in os.listdir(out):
    if f.startswith("part_"): done.update(np.load(f"{out}/{f}")["call_id"].tolist())
todo = M[~M.call_id.isin(done)]
if a.limit: todo = todo.head(a.limit)
print(f"[shard {a.shard}/{a.nshards}] {len(M)} calls, {len(done)} done, {len(todo)} to do", flush=True)
if todo.empty: raise SystemExit(0)

from alphagenome.data import genome    # noqa: E402
ref_seq = "".join(l.strip() for l in gzip.open(f"{B01}/data/reference/grch38_chr17_41.5-44.7M.fa.gz", "rt")
                  if not l.startswith(">")).upper()
edits = json.load(open(a.edits))
model, org = R01.build_model(args01)
names, scorers = R01.scorer_list(org)
fidx = R01.FeatureIndex()
grch38 = R01.ContextExtractor("chr17", CTX_START, ref_seq)
buf_ids, buf_vals = [], []
part = len([f for f in os.listdir(out) if f.startswith("part_")])

def flush():
    global buf_ids, buf_vals, part
    if not buf_ids: return
    F = len(fidx.keys); raw = np.full((len(buf_ids), F), np.nan, np.float32); qq = np.full_like(raw, np.nan, np.float16)
    for i, v in enumerate(buf_vals):
        if v:
            c = np.fromiter(v.keys(), int); xq = np.array(list(v.values()), np.float32)
            raw[i, c], qq[i, c] = xq[:, 0], xq[:, 1]
    np.savez_compressed(f"{out}/part_{part:05d}.npz", call_id=np.asarray(buf_ids), raw=raw, quantile=qq)
    pd.DataFrame(fidx.keys, columns=["scorer", "gene", "track"]).to_csv(f"{out}/features.tsv", sep="\t", index_label="col")
    part += 1; buf_ids, buf_vals = [], []

t0 = time.time()
for k, r in enumerate(todo.itertuples()):
    v = genome.Variant(chromosome="chr17", position=int(r.pos), reference_bases=r.ref, alternate_bases=r.alt)
    iv = v.reference_interval.resize(int(r.seq_len))
    assert iv.start == r.win_start, (r.call_id, iv.start, r.win_start)
    if r.context == "edit":
        ec = EditedContext(ref_seq, CTX_START, edits[r.edit_key])
        ext = R01.ContextExtractor("chr17", ec.served_start(r.pos - 1, r.pos), ec.seq)
    else:
        ext = grch38
    assert ext.extract(v.reference_interval) == r.ref, r.call_id
    model._fasta_extractors[org] = ext
    res = model.score_variant(iv, v, scorers, organism=org)
    buf_ids.append(r.call_id); buf_vals.append(R01.flatten(res, names, fidx))
    if len(buf_ids) >= R01.CHUNK: flush()
    if k % 50 == 0:
        el = time.time() - t0; print(f"  {k+1}/{len(todo)}  {el/(k+1):.2f} s/call", flush=True)
flush()
print(f"done in {(time.time()-t0)/60:.1f} min -> {out}")
