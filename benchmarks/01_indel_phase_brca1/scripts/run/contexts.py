"""Edited GRCh38 contexts for run 2 (shared by prep/08_run2_manifest.py and run/run_alphagenome.py).

An edit is [start0, end0, alt, ref] in 0-based genomic coordinates (half-open): GRCh38 bases
[start0, end0) (== ref) are replaced by alt. SNV: end0 = start0 + 1; deletion: alt == "";
insertion: start0 == end0, ref == "". Edits must not overlap each other.

The edited sequence is served so that the focal variant stays at its GRCh38 coordinate: every
edit that lies entirely left of the focal REF span shifts the served start by its length change.
Edits overlapping the focal span are refused.
"""
import bisect
import numpy as np


class EditedContext:
    def __init__(self, ref, ctx_start, edits):
        edits = sorted((int(s), int(e), a.upper(), r.upper()) for s, e, a, r in edits)
        pieces, prev = [], ctx_start
        for s, e, a, r in edits:
            assert s >= prev, ("overlapping edits", s, prev)
            assert ref[s - ctx_start:e - ctx_start] == r, ("REF mismatch", s, e, r)
            pieces.append(ref[prev - ctx_start:s - ctx_start]); pieces.append(a); prev = e
        pieces.append(ref[prev - ctx_start:])
        self.seq = "".join(pieces)
        self.ctx_start = ctx_start
        self.edits = edits
        self.ends = [e for _, e, _, _ in edits]
        self.cum = np.concatenate([[0], np.cumsum([len(a) - (e - s) for s, e, a, _ in edits])]).astype(int)

    def served_start(self, focal_start0, focal_end0):
        """Coordinate of seq[0] such that the focal REF span keeps its GRCh38 coordinates."""
        i = bisect.bisect_right(self.ends, focal_start0)   # edits entirely left of the focal span
        if i < len(self.edits):
            s, e = self.edits[i][0], self.edits[i][1]
            assert not (s < focal_end0 and e > focal_start0) and not (s == e and focal_start0 < s < focal_end0), \
                ("edit overlaps focal span", self.edits[i], focal_start0, focal_end0)
        return self.ctx_start - int(self.cum[i])
