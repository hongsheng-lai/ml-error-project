"""Score BRCA1 variants with Borzoi (johahi/borzoi-replicate-{0..3}, borzoi-pytorch) under window offsets.

One manifest row = one call = REF vs ALT at window start `win_start` (W = 524,288 bp), read out as Borzoi's logSED
over the bins overlapping BRCA1 exons (MANE Select), for every RNA-seq track:
    logSED_t = log2(sum_bins alt_t + 1) - log2(sum_bins ref_t + 1)
with predictions untransformed exactly as baskerville.dataset.untransform_preds_borzoi (scale, soft-clip, ^(4/3),
rescale; borzoi_sed.py default). bfloat16 autocast like the AlphaGenome runs (dtype=float32 rows: full fp32, no TF32).

Indel stitching (manifest `stitch`=1), as baskerville snps.py --indel_stitch (on by default there): the longer allele
is predicted a second time with its window moved by |d| bp (d = len(alt) - len(ref)), which puts every base downstream
of the variant at the same window position (and pooling-grid phase) as in the other allele. Bins left of the variant
bin come from the first prediction, bins from the variant bin onward from the second. Unlike baskerville, which pads the
shifted input with N, the moved window is filled from the genome (like AlphaGenome's stitching).
  insertion (d>0): REF(w);            ALT(w) | ALT(w+d)   stitched;  exon mask in frame w
  deletion  (d<0): REF(w) | REF(w+D) stitched; ALT(w);    exon mask frame w left of the variant bin, w+D from it on
  d=0 or stitch=0: REF(w), ALT(w);                        exon mask frame w
Reverse strand rows: every input is reverse-complemented; outputs are flipped back and strand pairs swapped.
Each sequence is its own batch-1 forward pass, so a prediction never depends on what it was batched with.

  python run/run_borzoi.py --check            # CPU only: build every call, assert REF and stitch alignment
  python run/run_borzoi.py --smoke 40         # GPU: timing + within-job repeat check -> results/smoke
  python run/run_borzoi.py --shard 0 --nshards 8 [--manifest data/manifest_reps.tsv --out results/reps]
"""
import argparse, gzip, os, time
from collections import OrderedDict
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{ROOT}/data"
CTX0 = 41_500_000
W, NB, BIN = 786_432, 24576, 32
CROP = (W - NB * BIN) // 2  # 163,840: genomic offset of output bin 0 from the window start
CHUNK = 100
COMP = str.maketrans("ACGTN", "TGCAN")


def load_ctx():
    with gzip.open(f"{D}/grch38_chr17_41.5-44.7M.fa.gz", "rt") as f:
        return "".join(l.strip() for l in f if not l.startswith(">")).upper()


class Caller:
    def __init__(self, ctx, exons):
        self.ctx, self.ex = ctx, exons  # exons: [(start0, end0)] genomic, half-open
        self._bgc = ("", None)

    def ref(self, w):
        a = w - CTX0; assert 0 <= a and a + W <= len(self.ctx), w
        return self.ctx[a:a + W]

    def alt(self, w, p0, ref, alt):
        a, q = w - CTX0, p0 - CTX0
        s = self.ctx[a:q] + alt + self.ctx[q + len(ref):a + W + max(0, len(ref) - len(alt))]
        assert len(s) >= W, (w, p0)
        return s[:W]

    def mask(self, f):
        """bool[NB]: output bins (window frame f) overlapping any exon."""
        m = np.zeros(NB, bool); o = f + CROP
        for s, e in self.ex:
            a, b = max(s, o), min(e, o + NB * BIN)
            assert b > a, f"exon {s}-{e} outside output window of frame {f}"
            m[(a - o) // BIN:(b - 1 - o) // BIN + 1] = True
        return m

    def patched(self, bg):
        """Context with background SNVs applied. bg = 'pos:ref>alt;...' (1-based, SNVs only)."""
        if not bg:
            return self.ctx
        if self._bgc[0] == bg:
            return self._bgc[1]
        c = list(self.ctx)
        for it in bg.split(";"):
            p, ra = it.split(":"); rf, al = ra.split(">")
            q = int(p) - 1 - CTX0
            assert len(rf) == len(al) == 1, ("background must be an SNV", it)
            assert self.ctx[q] == rf, ("background REF mismatch", it, self.ctx[q])
            c[q] = al
        self._bgc = (bg, "".join(c))
        return self._bgc[1]

    def plan(self, r):
        """plan() on the background-patched context; REF cache keys carry the background."""
        bg = getattr(r, "bg", "")
        bg = "" if bg is None or (isinstance(bg, float)) or str(bg) in ("", "nan", ".") else str(bg)
        base, self.ctx = self.ctx, self.patched(bg)
        try:
            p = self._plan(r)
        finally:
            self.ctx = base
        if bg:
            p["keys"] = {k: (v + (bg,) if v else v) for k, v in p["keys"].items()}
        return p

    def _plan(self, r):
        """-> dict(seqs={name: (window_start, seq)}, ref=[names], alt=[names], vb, mask)"""
        w, p0, ref, alt = int(r.win_start), int(r.pos) - 1, r.ref, r.alt
        assert self.ctx[p0 - CTX0:p0 - CTX0 + len(ref)] == ref, (r.call_id, "REF mismatch")
        d = len(alt) - len(ref)
        vb = (p0 + 1 - (w + CROP)) // BIN
        assert 0 < vb < NB - 1, (r.call_id, vb)
        R0, A0 = self.ref(w), self.alt(w, p0, ref, alt)
        u = p0 - w
        assert R0[:u] == A0[:u]
        if d == 0 or not int(r.stitch):
            return dict(seqs={"R": R0, "A": A0}, keys={"R": ("ref", w), "A": None}, ref=["R"], alt=["A"], vb=vb,
                        mask=self.mask(w))
        if d > 0:  # insertion: second ALT at w+d lines up downstream with REF(w)
            A1 = self.alt(w + d, p0, ref, alt)
            x0 = p0 + len(ref) - w
            assert A1[x0:] == R0[x0:], (r.call_id, "insertion stitch misaligned")
            return dict(seqs={"R": R0, "A": A0, "A1": A1}, keys={"R": ("ref", w), "A": None, "A1": None},
                        ref=["R"], alt=["A", "A1"], vb=vb, mask=self.mask(w))
        Dl = -d  # deletion: second REF at w+D lines up downstream with ALT(w)
        R1 = self.ref(w + Dl)
        x0 = p0 + len(alt) - w
        assert R1[x0:] == A0[x0:], (r.call_id, "deletion stitch misaligned")
        m = self.mask(w); m[vb:] = self.mask(w + Dl)[vb:]
        return dict(seqs={"R": R0, "R1": R1, "A": A0}, keys={"R": ("ref", w), "R1": ("ref", w + Dl), "A": None},
                    ref=["R", "R1"], alt=["A"], vb=vb, mask=m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=f"{D}/manifest_core.tsv")
    ap.add_argument("--out", default=f"{ROOT}/results/core")
    ap.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()

    M = pd.read_csv(f"{args.manifest}", sep="\t")
    ex = pd.read_csv(f"{D}/brca1_exons.tsv", sep="\t")
    caller = Caller(load_ctx(), list(zip(ex.start0, ex.end0)))

    if args.check:
        t0 = time.time(); nf = 0
        for r in M.itertuples():
            p = caller.plan(r); nf += len(p["seqs"])
        print(f"check OK: {len(M)} calls, {nf} forward passes (before REF cache), {time.time() - t0:.0f} s")
        return

    if args.smoke:
        pick = M.groupby(["exp", "var_type", "strand", "stitch", "dtype"], sort=False).head(2)
        M = pd.concat([pick, M.drop(pick.index).sample(max(0, args.smoke - len(pick)), random_state=0)]).head(args.smoke)
        out = f"{os.path.dirname(args.out)}/smoke"
    else:
        M = M[M.var_idx % args.nshards == args.shard]
        out = f"{args.out}/shard_{args.shard:03d}"
    os.makedirs(out, exist_ok=True)
    done = set()
    for f in os.listdir(out):
        if f.startswith("part_") and f.endswith(".npz"):
            done.update(np.load(f"{out}/{f}")["call_id"].tolist())
    todo = M[~M.call_id.isin(done)].sort_values(["replicate", "var_idx", "win_start"], kind="stable")
    print(f"[shard {args.shard}/{args.nshards}] {len(M)} calls, {len(done)} done, {len(todo)} to do", flush=True)
    if todo.empty:
        return

    import torch, json, io, contextlib
    from baskerville.seqnn import SeqNN
    from baskerville.dataset import untransform_preds
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    dev = "cuda"; REL = os.environ.get("CERBERUS_RELEASE", "/data/ssalzbe1/hlai21/cerberus/baskerville/releases/cerberus")
    T = pd.read_csv(f"{REL}/targets_human.txt", sep="\t", index_col=0)
    rna = np.where(T.description.astype(str).str.startswith("RNA:"))[0]
    pos = {int(a): k for k, a in enumerate(T.index)}; pair = np.array([pos[int(p)] for p in T.strand_pair])
    rna_t = torch.as_tensor(rna, device=dev); rna_pair_t = torch.as_tensor(pair[rna], device=dev); Trna = T.iloc[rna]
    pd.Series(T.identifier.to_numpy()[rna], name="identifier").to_csv(f"{out}/tracks.tsv", sep="\t", index_label="col")
    models = {}

    def model(rep):
        if rep not in models:
            with contextlib.redirect_stdout(io.StringIO()): sn = SeqNN(json.load(open(f"{REL}/params.json"))["model"])
            sd = torch.load(f"{REL}/models/f{rep}c0/model_best.pth", map_location="cpu", weights_only=True)
            sn.model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd.items()}, strict=True)
            models[rep] = sn.model.eval().to(dev)
        return models[rep]

    LUT = np.full(256, 4, np.int64)
    for i, b in enumerate("ACGT"):
        LUT[ord(b)] = i

    def onehot(s):
        x = LUT[np.frombuffer(s.encode(), np.uint8)]; o = np.zeros((1, 4, len(s)), np.float32); m = x < 4
        o[0, x[m], np.where(m)[0]] = 1
        return torch.from_numpy(o).to(dev)

    cache = OrderedDict()

    def predict(seq, rep, strand, dtype, key):
        """-> untransformed RNA-track coverage [n_rna, NB] in forward-strand bin order (float32)."""
        ck = (key, rep, strand, dtype) if key else None
        if ck and ck in cache:
            cache.move_to_end(ck); return cache[ck]
        s = seq.translate(COMP)[::-1] if strand == "-" else seq
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dtype == "bfloat16")):
            y = model(rep)(onehot(s), 0).coverage[0].float()
        y = y[rna_pair_t].flip(-1) if strand == "-" else y[rna_t]
        y = untransform_preds(y, Trna)
        if ck:
            cache[ck] = y
            if len(cache) > 6:
                cache.popitem(last=False)
        return y

    buf, part = [], len([f for f in os.listdir(out) if f.startswith("part_")])
    log = open(f"{out}/calls_log.tsv", "a")

    def flush():
        nonlocal buf, part
        if not buf:
            return
        ids, ls, rs = zip(*buf)
        np.savez_compressed(f"{out}/part_{part:05d}.npz", call_id=np.asarray(ids), logsed=np.stack(ls), refsum=np.stack(rs))
        part += 1; buf = []

    t_start = time.time(); nfwd = 0
    reps_check = []
    for k, r in enumerate(todo.itertuples()):
        t0 = time.time()
        p = caller.plan(r)
        rep, strand, dtype = int(r.replicate), r.strand, r.dtype
        P = {n: predict(s, rep, strand, dtype, p["keys"][n]) for n, s in p["seqs"].items()}
        vb = p["vb"]

        def side(names):
            return P[names[0]] if len(names) == 1 else torch.cat([P[names[0]][:, :vb], P[names[1]][:, vb:]], 1)

        mk = torch.as_tensor(p["mask"], device=dev)
        rs, as_ = side(p["ref"])[:, mk].sum(1), side(p["alt"])[:, mk].sum(1)
        lsed = (torch.log2(as_ + 1) - torch.log2(rs + 1)).cpu().numpy().astype(np.float32)
        rsum = rs.cpu().numpy().astype(np.float32)
        torch.cuda.synchronize(); dt = time.time() - t0
        if args.smoke:  # within-job repeat, cache cleared: must be bit-identical
            cache.clear()
            P2 = {n: predict(s, rep, strand, dtype, None) for n, s in p["seqs"].items()}
            P = P2
            l2 = (torch.log2(side(p["alt"])[:, mk].sum(1) + 1) - torch.log2(side(p["ref"])[:, mk].sum(1) + 1)).cpu().numpy()
            reps_check.append(float(np.abs(l2 - lsed).max()))
            print(f"  smoke {r.call_id} {r.exp}/{r.condition} {r.var_type} d={r.len_change} strand={strand} stitch={r.stitch} "
                  f"{dtype}: {dt:.3f}s, {len(p['seqs'])} seqs, mean logSED {lsed.mean():+.5f}, repeat max|diff| {reps_check[-1]:.2e}",
                  flush=True)
        buf.append((r.call_id, lsed, rsum)); nfwd += len(p["seqs"])
        log.write(f"{r.call_id}\t{r.exp}\t{r.condition}\t{dt:.4f}\t{len(p['seqs'])}\n"); log.flush()
        if len(buf) >= CHUNK:
            flush()
        if k % 200 == 0:
            el = time.time() - t_start
            print(f"  {k + 1}/{len(todo)} {r.exp}/{r.condition} {dt:.3f}s (elapsed {el / 3600:.2f} h, "
                  f"ETA {el / (k + 1) * (len(todo) - k - 1) / 3600:.2f} h)", flush=True)
    flush()
    el = time.time() - t_start
    print(f"[shard {args.shard}] finished {len(todo)} calls ({nfwd} sequences, cache hits excluded from neither) "
          f"in {el / 3600:.3f} h = {el / len(todo):.3f} s/call", flush=True)
    if reps_check:
        print(f"within-job repeat max|diff| over smoke calls: {max(reps_check):.3e}")


if __name__ == "__main__":
    main()
