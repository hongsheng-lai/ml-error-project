"""Score BRCA1 ClinVar Pathogenic variants under context perturbations with AlphaGenome.

One manifest row (data/processed/manifest/calls.tsv) = one call to the official
AlphaGenomeModel.score_variant() (REF + ALT forward pass, all recommended scorers,
indel stitching, quantile calibration). The only thing we change per call is the
sequence source: the model's FASTA extractor is replaced by a ContextExtractor that
serves either
  grch38     : the GRCh38 chr17 context (baseline / flank / shift),
  benign     : the GRCh38 context with ClinVar Benign SNVs written in (REF and ALT both),
  hprc:<hap> : an HPRC haplotype scaffold, placed so that the variant's projected
               haplotype position sits at the GRCh38 coordinate of the variant.
  edit       : (run 2) the GRCh38 context with the edit list `edit_key` of --edits applied (SNVs and
               indels, see run/contexts.py); the focal variant keeps its GRCh38 coordinate.
A manifest column `strand` ('+'/'-', default '+') scores the window on the reverse strand (run 2).
Gene / splice-site annotations always come from GENCODE v46 in GRCh38 coordinates
(for HPRC contexts this is an approximation away from the variant; see README).

Usage (normally via run/alphagenome.sbatch):
  python run/run_alphagenome.py --shard 0 --nshards 8
  python run/run_alphagenome.py --smoke 12      # first 12 calls of mixed families, timing only
"""
import argparse, json, os, sys, time, hashlib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = f"{ROOT}/data"
CTX_CHROM, CTX_START = "chr17", 41_500_000
KEEP_GENES = ("BRCA1",)  # gene-centric scorers keep protein-coding genes only (NBR2 is lncRNA)
CHUNK = 100


def read_fasta(path):
    with open(path) as fh:
        return "".join(l.strip() for l in fh if not l.startswith(">")).upper()


class ContextExtractor:
    """Duck-types alphagenome.io.fasta.FastaExtractor over one in-memory sequence.

    `seq[i]` is reported at genomic coordinate `start + i` on `chrom`; anything
    outside is N-padded, exactly like FastaExtractor at chromosome ends.
    """

    def __init__(self, chrom, start, seq):
        self.chrom, self.start, self.seq = chrom, start, seq

    def extract(self, interval):
        assert interval.chromosome == self.chrom, interval
        s, e = interval.start - self.start, interval.end - self.start
        a, b = max(s, 0), min(e, len(self.seq))
        core = self.seq[a:b] if b > a else ""
        left = min(max(0, -s), e - s)
        return "N" * left + core + "N" * (e - s - left - len(core))


def build_model(args):
    from alphagenome_research.model import dna_model as rdm
    org = rdm.dna_model.Organism.HOMO_SAPIENS
    a = f"{DATA}/annotation"
    settings = {org: rdm.OrganismSettings(
        fasta_path=None,  # replaced per call by ContextExtractor
        gtf_feather_path=f"{a}/gencode.v46.annotation.gtf.gz.feather",
        pas_feather_path=f"{a}/polyadb_human_v3_exon3_contiguous_gtfv46.feather",
        splice_site_starts_feather_path=f"{a}/gencode.v46.splice_sites_starts.feather",
        splice_site_ends_feather_path=f"{a}/gencode.v46.splice_sites_ends.feather",
        calibration_path=f"{a}/calibration_scores.pb",
    )}
    if os.environ.get("AG_COMPUTE_DTYPE", "bfloat16") == "float32":
        # Tier-1 F1: the released model computes and outputs in bfloat16 (jmp policy in dna_model.create_model);
        # this swaps the policy for full float32 to measure how much of the context "change" is output quantisation.
        import jmp
        _get_policy = jmp.get_policy
        jmp.get_policy = lambda _: _get_policy("params=float32,compute=float32,output=float32")
        print("compute dtype: float32 (AG_COMPUTE_DTYPE)", flush=True)
    device = None
    if args.cpu:  # validation only (real weights, no GPU)
        import jax
        device = jax.devices("cpu")[0]
    model = rdm.create(args.checkpoint, organism_settings=settings, device=device)
    return model, org


def scorer_list(org):
    from alphagenome.models.v1 import variant_scorers
    names = [k for k, s in variant_scorers.RECOMMENDED_VARIANT_SCORERS.items()
             if org.to_proto() in variant_scorers.SUPPORTED_ORGANISMS[s.base_variant_scorer]]
    return names, [variant_scorers.RECOMMENDED_VARIANT_SCORERS[k] for k in names]


class FeatureIndex:
    """Fixed feature layout: (scorer, gene|'', track name|strand) -> column."""

    def __init__(self):
        self.cols, self.keys = {}, []

    def block(self, scorer, gene, adata):
        names = (adata.var["name"].astype(str) + "|" + adata.var["strand"].astype(str)).tolist()
        idx = []
        for n in names:
            k = (scorer, gene, n)
            if k not in self.cols:
                self.cols[k] = len(self.keys); self.keys.append(k)
            idx.append(self.cols[k])
        return np.asarray(idx)


def flatten(results, scorer_names, fidx):
    """AnnData list -> {col: (raw, quantile)} for the kept rows."""
    vals = {}
    for name, ad in zip(scorer_names, results):
        has_q = "quantiles" in ad.layers
        X = np.asarray(ad.X, dtype=np.float32)
        Q = np.asarray(ad.layers["quantiles"], dtype=np.float32) if has_q else np.full_like(X, np.nan)
        if "gene_name" in ad.obs.columns:
            for g in KEEP_GENES:
                rows = np.where(ad.obs["gene_name"].astype(str).to_numpy() == g)[0]
                cols = fidx.block(name, g, ad)
                if len(rows):
                    r = rows[0]
                    for c, x, q in zip(cols, X[r], Q[r]):
                        vals[c] = (x, q)
        else:
            cols = fidx.block(name, "", ad)
            if X.shape[0]:
                for c, x, q in zip(cols, X[0], Q[0]):
                    vals[c] = (x, q)
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--checkpoint", default=os.environ.get("AG_CHECKPOINT", f"{ROOT}/weights/alphagenome-all-folds"))
    ap.add_argument("--out", default=f"{ROOT}/results")
    ap.add_argument("--manifest", default=f"{DATA}/processed/manifest/calls.tsv")
    ap.add_argument("--cpu", action="store_true", help="run on CPU (validation with small windows only)")
    ap.add_argument("--families", default="", help="comma list; default: every family in the manifest")
    ap.add_argument("--edits", default=f"{ROOT}/next_run/edits.json", help="edit lists for context 'edit' (run 2)")
    ap.add_argument("--bsets", default=f"{DATA}/processed/manifest/benign_sets.json", help="benign-SNV sets for context 'benign'")
    ap.add_argument("--smoke", type=int, default=0, help="score N calls (mixed families) and report timing; writes to results/smoke")
    args = ap.parse_args()

    M = pd.read_csv(args.manifest, sep="\t")
    if args.families:
        M = M[M.family.isin(args.families.split(","))]
    if args.smoke:
        # a few calls of every family / length / variant type, to time and JIT everything once
        M = M.groupby(["family", "condition", "var_type"], sort=False).head(1).head(args.smoke)
        out = f"{args.out}/smoke"
    else:
        # interleave variants across shards so every shard sees every family
        M = M[M.var_idx % args.nshards == args.shard]
        out = f"{args.out}/shard_{args.shard:03d}"
    os.makedirs(out, exist_ok=True)
    done = set()
    for f in os.listdir(out):
        if f.startswith("part_") and f.endswith(".npz"):
            done.update(np.load(f"{out}/{f}")["call_id"].tolist())
    todo = M[~M.call_id.isin(done)]
    print(f"[shard {args.shard}/{args.nshards}] {len(M)} calls, {len(done)} done, {len(todo)} to do", flush=True)
    if todo.empty:
        return

    import jax
    from alphagenome.data import genome
    print("JAX devices:", jax.devices(), flush=True)

    ref_seq = read_fasta(f"{DATA}/processed/ref/grch38_chr17_41.5-44.7M.fa")
    ref_bytes = bytearray(ref_seq.encode())
    benign = pd.read_csv(f"{DATA}/processed/variants/benign_snv_pool.tsv", sep="\t")
    bsets = json.load(open(args.bsets))
    haps = {}
    edit_lists, edited = None, {}

    model, org = build_model(args)
    scorer_names, scorers = scorer_list(org)
    fidx = FeatureIndex()
    grch38 = ContextExtractor(CTX_CHROM, CTX_START, ref_seq)

    buf_ids, buf_vals, part = [], [], len([f for f in os.listdir(out) if f.startswith("part_")])
    log = open(f"{out}/calls_log.tsv", "a")

    def flush():
        nonlocal buf_ids, buf_vals, part
        if not buf_ids:
            return
        F = len(fidx.keys)
        raw = np.full((len(buf_ids), F), np.nan, np.float32)
        qq = np.full((len(buf_ids), F), np.nan, np.float16)
        for i, v in enumerate(buf_vals):
            if v:
                c = np.fromiter(v.keys(), int)
                xq = np.array(list(v.values()), np.float32)
                raw[i, c], qq[i, c] = xq[:, 0], xq[:, 1]
        np.savez_compressed(f"{out}/part_{part:05d}.npz", call_id=np.asarray(buf_ids), raw=raw, quantile=qq)
        pd.DataFrame(fidx.keys, columns=["scorer", "gene", "track"]).to_csv(f"{out}/features.tsv", sep="\t", index_label="col")
        part += 1; buf_ids, buf_vals = [], []

    t_start = time.time()
    for k, r in enumerate(todo.itertuples()):
        variant = genome.Variant(chromosome=r.chrom, position=int(r.pos), reference_bases=r.ref, alternate_bases=r.alt)
        interval = variant.reference_interval.resize(int(r.seq_len)).shift(int(r.shift))
        assert interval.start == r.win_start, (r.call_id, interval, r.win_start)
        if getattr(r, "strand", "+") == "-":
            interval = genome.Interval(interval.chromosome, interval.start, interval.end, strand="-")
        n_inj = 0
        if r.context == "grch38":
            ext = grch38
        elif r.context == "benign":
            b = ref_bytes[:]
            for i in bsets[r.benign_key]:
                p = int(benign.pos.iat[i]) - 1 - CTX_START
                assert chr(b[p]) == benign.ref.iat[i]
                b[p] = ord(benign.alt.iat[i]); n_inj += 1
            ext = ContextExtractor(CTX_CHROM, CTX_START, b.decode())
        elif r.context == "edit":
            from contexts import EditedContext
            if edit_lists is None:
                edit_lists = json.load(open(args.edits))
            if r.edit_key not in edited:
                if len(edited) > 8:  # keep the big HG002 contexts, drop one-off single edits
                    for key in [x for x in edited if len(edit_lists[x]) == 1]:
                        del edited[key]
                edited[r.edit_key] = EditedContext(ref_seq, CTX_START, edit_lists[r.edit_key])
            ec = edited[r.edit_key]; n_inj = len(ec.edits)
            ext = ContextExtractor(CTX_CHROM, ec.served_start(r.pos - 1, r.pos - 1 + len(r.ref)), ec.seq)
        else:
            hap = r.context.split(":", 1)[1]
            if hap not in haps:
                haps[hap] = read_fasta(f"{DATA}/processed/hprc/{hap}.scaffold.fa")
            ext = ContextExtractor(CTX_CHROM, (r.pos - 1) - int(r.hap_scaffold_pos0), haps[hap])
        # the focal REF must be present in the context (score_variant would silently overwrite it)
        assert ext.extract(variant.reference_interval) == r.ref, (r.call_id, r.context)
        model._fasta_extractors[org] = ext
        t0 = time.time()
        res = model.score_variant(interval, variant, scorers, organism=org)
        dt = time.time() - t0
        if args.smoke:  # first call may include JIT compilation; time a warm repeat
            t0 = time.time()
            res = model.score_variant(interval, variant, scorers, organism=org)
            dt_first, dt = dt, time.time() - t0
            print(f"    first (incl. compile) {dt_first:.1f}s, warm {dt:.2f}s", flush=True)
        buf_ids.append(r.call_id); buf_vals.append(flatten(res, scorer_names, fidx))
        log.write(f"{r.call_id}\t{r.family}\t{r.condition}\t{r.var_type}\t{r.seq_len}\t{n_inj}\t{dt:.3f}\n"); log.flush()
        if len(buf_ids) >= CHUNK:
            flush()
        if k % 50 == 0 or args.smoke:
            el = time.time() - t_start
            print(f"  {k+1}/{len(todo)} call {r.call_id} {r.family}/{r.condition} {r.var_type} L={r.seq_len} {dt:.2f}s "
                  f"(elapsed {el/3600:.2f} h, ETA {el/(k+1)*(len(todo)-k-1)/3600:.2f} h)", flush=True)
    flush()
    print(f"[shard {args.shard}] finished {len(todo)} calls in {(time.time()-t_start)/3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
