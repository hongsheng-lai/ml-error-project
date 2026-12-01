"""GPN-Star scoring of a focal SNV with background SNVs written into the human row of the alignment.

GPN-Star's score is the log-likelihood ratio at the masked focal column, conditional on the whole window:
    s(F | B) = log P(alt_F | context with B) - log P(ref_F | context with B)
so eps = s(F|B) - s(F|0) is the background's epistatic effect on F as the model sees it.

Only the human (target) row changes; the other 99 species keep their aligned bases. Backgrounds outside
the 512-bp window are invisible to the model, so they are not applied (the caller records how many were).
Forward strand only: benchmark 01 already measured the strand axis.
"""
from __future__ import annotations

import numpy as np
import torch

from gpn_star_scorer import GPNStarScorer


class BackgroundScorer(GPNStarScorer):
    def score_with_background(self, chrom, pos, ref, alt, background=()):
        """background: iterable of (pos1, ref, alt) SNVs. Returns (llr, n_applied)."""
        name = self.resolve_chrom(chrom)
        start, end, index = self.window(pos, 0)
        msa = np.asarray(self.msa.get_msa(name, start, end, strand="+", tokenize=True), dtype=np.int64)
        if msa.shape[0] != self.window_size:
            raise ValueError(f"alignment returned {msa.shape[0]} columns, expected {self.window_size}")
        vocab = self.tokenizer.vocab
        if vocab[msa[index, 0]] != ref:
            raise ValueError(f"focal REF mismatch at {chrom}:{pos}: alignment {vocab[msa[index, 0]]!r}, variant {ref!r}")
        n = 0
        for bpos, bref, balt in background:
            j = bpos - 1 - start
            if not 0 <= j < self.window_size:
                continue
            if j == index:
                raise ValueError(f"background {bpos} sits on the focal column")
            if vocab[msa[j, 0]] != bref:
                raise ValueError(f"background REF mismatch at {chrom}:{bpos}: alignment {vocab[msa[j, 0]]!r}, says {bref!r}")
            msa[j, 0] = vocab.index(balt)
            n += 1
        source_ids = msa.copy()
        source_ids[index, 0] = self.tokenizer.mask_token_id()
        input_ids = source_ids[:, :1].copy()
        with torch.no_grad():
            logits = self.model(
                input_ids=torch.from_numpy(input_ids[None]).to(self.device),
                source_ids=torch.from_numpy(source_ids[None]).to(self.device),
                target_species=torch.zeros((1, 1), dtype=torch.long, device=self.device),
            ).logits[0, index, 0]
        return float(logits[vocab.index(alt)] - logits[vocab.index(ref)]), n
