# Same as benchmarks/01_indel_phase_brca1/gpn_star/gpn_star_scorer.py.
"""Single-call GPN-Star variant scoring with explicit control of window offset and strand.

WHY NOT THE CLI
---------------
`gpn star vep` is the supported entry point, but it hard-codes the two things this
benchmark perturbs:

  1. the window is always centred on the variant
         start = pos - window_size // 2 ;  end = pos + window_size // 2
  2. the reported score is the MEAN of the forward and reverse-complement
         orientations:  (llr_fwd + llr_rev) / 2

(2) matters a lot: the published score is reverse-complement-symmetric *by
construction*, so running the CLI twice would show perfect strand invariance and
measure nothing. This module therefore reimplements one forward pass, exposing
`shift` and `strand` as arguments, and returns a SINGLE-orientation LLR.

Set `strand="avg"` to recover the published, CLI-equivalent score.

WHAT ONE CALL DOES
------------------
GPN-Star is a masked language model over a whole-genome alignment (WGA). For one
variant it needs a window of the alignment, with the human base at the variant
position masked:

    msa          (L, n_species) uint8 tokens, column 0 = human (the target)
    input_ids    (1, L, 1)      human row only, masked at the variant
    source_ids   (1, L, n_species)  all species, human masked at the variant
    -> logits    (1, L, 1, 6)
    LLR = logits[variant_index, ALT] - logits[variant_index, REF]

Negative LLR = the alternate allele is less likely than the reference, i.e. the
site looks evolutionarily constrained.

HARD CONSTRAINT: SNVs ONLY
--------------------------
`ref` and `alt` must each be a single A/C/G/T base. This is not a limitation of
this file -- GPN-Star represents sequence as a fixed alignment with one token per
reference column, so an insertion or deletion has no representation. The paper
says so directly: "the reliance on a fixed alignment format makes the model less
suitable for analysing indels and structural variants."
"""
from __future__ import annotations

import numpy as np
import torch

from gpn import register_auto_classes
from gpn.data import Tokenizer
from gpn.star.data import GenomeMSA
from transformers import AutoModelForMaskedLM

_COMPLEMENT = {"A": "T", "C": "G", "G": "C", "T": "A"}


class GPNStarScorer:
    """One loaded model + one loaded alignment; scores variants under context shifts.

    Args:
        model_path:  HF id, e.g. "songlab/gpn-star-hg38-v100-200m".
        msa_path:    path to the Zarr store itself, e.g.
                     "/data/multiz100way/100/all.zarr".
        n_species:   species count of that store (100 for v100, 447 for m447,
                     243 for p243). Must match the checkpoint.
        window_size: even, and <= the model's max_position_embeddings (1536 for the
                     released human checkpoints). This is the model's entire field
                     of view -- see the note on offsets in README.md.
        device:      "cpu", "cuda", or "mps".
    """

    def __init__(
        self,
        model_path: str = "songlab/gpn-star-hg38-v100-200m",
        msa_path: str = "",
        n_species: int = 100,
        window_size: int = 512,
        device: str = "cpu",
    ):
        if window_size <= 0 or window_size % 2:
            raise ValueError("window_size must be positive and even (centred inference)")
        register_auto_classes("star")
        self.model = AutoModelForMaskedLM.from_pretrained(model_path).eval().to(device)
        max_pos = getattr(self.model.config, "max_position_embeddings", None)
        if max_pos is not None and window_size > max_pos:
            raise ValueError(f"window_size {window_size} exceeds max_position_embeddings {max_pos}")
        self.msa = GenomeMSA(msa_path, n_species=n_species, in_memory=False)
        self.tokenizer = Tokenizer()           # vocab "-ACGT?": gap/pad 0, A1 C2 G3 T4, mask 5
        self.window_size = window_size
        self.device = device
        self._chrom_cache: dict[str, str] = {}

    # ---------------------------------------------------------------- helpers

    def resolve_chrom(self, chrom: str) -> str:
        """Match our 'chr17' against the store's own spelling ('17' or 'chr17').

        The published multiz100way archive uses bare names ('6', '17'). Guessing
        wrong raises a KeyError deep inside Zarr, so resolve it once, explicitly.
        """
        if chrom in self._chrom_cache:
            return self._chrom_cache[chrom]
        keys = set(getattr(self.msa, "data", {}).keys())
        for candidate in (chrom, chrom.removeprefix("chr"), f"chr{chrom}"):
            if candidate in keys:
                self._chrom_cache[chrom] = candidate
                return candidate
        raise KeyError(f"{chrom!r} not in alignment store; it has {sorted(keys)[:8]}...")

    def window(self, pos: int, shift: int = 0) -> tuple[int, int, int]:
        """Return (start, end, variant_index) for a 1-based `pos` and offset `shift`.

        Coordinates are 0-based half-open, matching gpn.star.inference. shift=0
        reproduces the CLI exactly: the variant lands at window_size // 2.
        A positive shift slides the WINDOW right, so the variant moves LEFT
        within it -- the same sign convention as the AlphaGenome benchmark.
        """
        pos0 = pos - 1
        start = pos0 - self.window_size // 2 + shift
        end = start + self.window_size
        index = pos0 - start                      # == window_size // 2 - shift
        if not 0 <= index < self.window_size:
            # index == window_size // 2 - shift, so the admissible range is
            # asymmetric: -window_size/2 < shift <= window_size/2. Both extremes
            # put the variant in the first or last column, with context on one
            # side only; build_panel.py stays a base inside that on purpose.
            half = self.window_size // 2
            raise ValueError(
                f"shift={shift} puts the variant at index {index}, outside a "
                f"{self.window_size}-bp window; need {-half} < shift <= {half}"
            )
        return start, end, index

    # ------------------------------------------------------------ one forward

    def _llr_one_orientation(self, chrom, start, end, index, ref, alt, strand):
        """One forward pass. `index` is the variant's position in the FORWARD window."""
        msa = self.msa.get_msa(chrom, start, end, strand=strand, tokenize=True)
        msa = np.asarray(msa, dtype=np.int64)              # (L, n_species)
        if msa.shape[0] != self.window_size:
            raise ValueError(f"alignment returned {msa.shape[0]} columns, expected {self.window_size}")

        if strand == "-":
            # Reversing the window maps column i -> L-1-i, and the alleles must be
            # complemented. gpn.star.inference does the same thing for its centred
            # case, where it appears as the constant `pos_rev = pos_fwd - 1`.
            index = self.window_size - 1 - index
            ref, alt = _COMPLEMENT[ref], _COMPLEMENT[alt]

        ref_id, alt_id = self.tokenizer.vocab.index(ref), self.tokenizer.vocab.index(alt)
        observed = self.tokenizer.vocab[msa[index, 0]]
        if observed != ref:
            raise ValueError(
                f"REF mismatch at {chrom}:{start}-{end} index {index} strand {strand}: "
                f"alignment has {observed!r}, variant says {ref!r}"
            )

        # Mask the human base at the variant. Both tensors must be masked: the model
        # sees the target row (input_ids) and the full alignment (source_ids), and
        # leaving the answer visible in either one leaks it.
        source_ids = msa.copy()
        source_ids[index, 0] = self.tokenizer.mask_token_id()
        input_ids = source_ids[:, :1].copy()

        with torch.no_grad():
            logits = self.model(
                input_ids=torch.from_numpy(input_ids[None]).to(self.device),
                source_ids=torch.from_numpy(source_ids[None]).to(self.device),
                target_species=torch.zeros((1, 1), dtype=torch.long, device=self.device),
            ).logits[0, index, 0]                           # (vocab,)
        return float(logits[alt_id] - logits[ref_id])

    # ------------------------------------------------------------------ public

    def score(self, chrom: str, pos: int, ref: str, alt: str,
              shift: int = 0, strand: str = "+") -> float:
        """Log-likelihood ratio log P(ALT) - log P(REF) for one SNV.

        Args:
            chrom, pos, ref, alt: 1-based VCF-style SNV. ref != alt, both in ACGT.
            shift:  window offset in bp (axis 1). 0 = centred, as the CLI does it.
            strand: "+" forward, "-" reverse complement (axis 2), or "avg" for the
                    mean of the two, which is what `gpn star vep` reports.
        """
        if ref not in _COMPLEMENT or alt not in _COMPLEMENT or ref == alt:
            raise ValueError(f"GPN-Star VEP takes biallelic SNVs only; got {ref!r}>{alt!r}")
        name = self.resolve_chrom(chrom)
        start, end, index = self.window(pos, shift)
        if strand == "avg":
            fwd = self._llr_one_orientation(name, start, end, index, ref, alt, "+")
            rev = self._llr_one_orientation(name, start, end, index, ref, alt, "-")
            return (fwd + rev) / 2
        if strand not in ("+", "-"):
            raise ValueError(f"strand must be '+', '-' or 'avg'; got {strand!r}")
        return self._llr_one_orientation(name, start, end, index, ref, alt, strand)
