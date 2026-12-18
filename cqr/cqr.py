"""Region-blocked splits, quantile regression, Mondrian conformal calibration, and the unstable flag.

CQR (Romano, Patterson & Candes 2019): fit lower/upper quantiles q_lo, q_hi on TRAIN; on CALIBRATION compute the
conformity score E = max(q_lo(x) - y, y - q_hi(x)); with n calibration points in a group, take
Q = the ceil((n+1)(1-alpha))-th smallest E; the interval for a new x is [q_lo(x) - Q, q_hi(x) + Q].
Mondrian: Q is computed separately per variant group, so coverage holds within each group, not only overall.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score


def block_split(S: pd.DataFrame, block_bp: int, frac=(0.6, 0.2, 0.2), seed: int = 0) -> pd.Series:
    """Assign whole genomic blocks (and so every call of a variant) to train / calib / test."""
    blk = (S["pos"] // block_bp).astype(int)
    ub = np.sort(blk.unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(ub)
    n_tr, n_ca = int(round(frac[0] * len(ub))), int(round(frac[1] * len(ub)))
    lab = {b: "train" for b in ub[:n_tr]} | {b: "calib" for b in ub[n_tr:n_tr + n_ca]} | \
          {b: "test" for b in ub[n_tr + n_ca:]}
    return blk.map(lab)


def fit_quantiles(X, y, alpha: float, seed: int = 0, **kw):
    params = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                  l2_regularization=1.0, random_state=seed) | kw
    lo = HistGradientBoostingRegressor(loss="quantile", quantile=alpha / 2, **params).fit(X, y)
    hi = HistGradientBoostingRegressor(loss="quantile", quantile=1 - alpha / 2, **params).fit(X, y)
    return lo, hi


def conformal_quantile(E: np.ndarray, alpha: float) -> float:
    n = len(E)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else float(np.sort(E)[k - 1])


PARENT = {"frameshift": "indel", "inframe_indel": "indel"}   # length-changing variants share the mechanism


def mondrian_offsets(E: np.ndarray, groups: np.ndarray, alpha: float, min_n: int = 30) -> dict:
    """Conformal offset per group; a group with < min_n calibration units borrows its PARENT group's pool
    (e.g. the few in-frame indels are calibrated together with the frameshifts)."""
    parent = np.array([PARENT.get(g, g) for g in groups])
    out = {}
    for g in np.unique(groups):
        pool = groups == g
        if pool.sum() < min_n:
            pool = parent == PARENT.get(g, g)
        out[g] = conformal_quantile(E[pool], alpha)
    return out


def threshold_from_labels(s0: np.ndarray, label: np.ndarray) -> tuple[float, int, float]:
    """ClinVar-derived decision threshold on the baseline score (Youden's J), from TRAIN variants only.

    Returns (threshold, direction, auroc): direction -1 means Pathogenic = score below the threshold.
    """
    yp = (label == "Pathogenic").astype(int)
    auc = roc_auc_score(yp, s0)
    d = 1 if auc >= 0.5 else -1
    cand = np.unique(s0)
    best, bt = -1, cand[0]
    for t in cand:
        pred = (d * (s0 - t) > 0).astype(int)
        j = pred[yp == 1].mean() - pred[yp == 0].mean()
        if j > best:
            best, bt = j, t
    return float(bt), d, float(max(auc, 1 - auc))


def fit_quantile(X, y, q: float, seed: int = 0, **kw):
    params = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                  l2_regularization=1.0, random_state=seed) | kw
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, **params).fit(X, y)
