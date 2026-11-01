"""Shared constants and statistics helpers for the BRCA1 x AlphaGenome pilot."""

import itertools
import os

import numpy as np
import pandas as pd
from scipy import stats

# --- paths -------------------------------------------------------------------

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
VARIANTS_CSV = os.path.join(DATA, "variants.csv")

# --- ClinVar ordinal axis ----------------------------------------------------

CODE = {"Benign": 0, "Likely benign": 1, "Likely pathogenic": 2, "Pathogenic": 3}
LABEL = ["Benign", "Likely\nbenign", "Likely\npathogenic", "Pathogenic"]

# Fixed in advance: permutation counts and seeds.
N_PERM_RHO = 200_000
N_PERM_JT = 50_000
N_BOOT = 10_000
SEED_RHO = 0
SEED_JT = 1
SEED_BOOT = 2


def load_variants():
    return pd.read_csv(VARIANTS_CSV)


# --- statistics --------------------------------------------------------------


def perm_pvalue(x, y, n_perm=N_PERM_RHO, seed=SEED_RHO):
    """One-sided exact (n <= 9) or Monte Carlo permutation p for Spearman rho > 0."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    obs = stats.spearmanr(x, y)[0]
    if len(y) <= 9:
        null = [stats.spearmanr(x, p)[0] for p in itertools.permutations(y)]
    else:
        rng = np.random.default_rng(seed)
        null = [stats.spearmanr(x, rng.permutation(y))[0] for _ in range(n_perm)]
    null = np.asarray(null)
    return (np.sum(null >= obs - 1e-12) + 1) / (len(null) + 1)


def jt_stat(x, y):
    """Jonckheere-Terpstra statistic: sum of pairwise U over ordered class pairs."""
    x = np.asarray(x)
    y = np.asarray(y, dtype=float)
    s = 0.0
    for a, b in itertools.combinations(sorted(set(x.tolist())), 2):
        s += stats.mannwhitneyu(y[x == b], y[x == a]).statistic
    return s


def jt_pvalue(x, y, n_perm=N_PERM_JT, seed=SEED_JT):
    """One-sided permutation p for a monotone increasing trend across classes."""
    x = np.asarray(x)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    obs = jt_stat(x, y)
    null = np.array([jt_stat(rng.permutation(x), y) for _ in range(n_perm)])
    return (np.sum(null >= obs) + 1) / (len(null) + 1)


def auroc(x, y):
    """AUROC for P/LP (code >= 2) scoring above B/LB (code <= 1)."""
    x = np.asarray(x)
    y = np.asarray(y, dtype=float)
    path, ben = y[x >= 2], y[x <= 1]
    if len(path) == 0 or len(ben) == 0:
        return np.nan
    return stats.mannwhitneyu(path, ben).statistic / (len(path) * len(ben))


def boot(stat, x, y, B=N_BOOT, seed=SEED_BOOT):
    """Bootstrap percentile CI, resampling within class so every class stays present."""
    x = np.asarray(x)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    idx_by_class = [np.where(x == c)[0] for c in np.unique(x)]
    out = []
    for _ in range(B):
        idx = np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by_class])
        try:
            out.append(stat(x[idx], y[idx]))
        except ValueError:
            out.append(np.nan)
    out = np.asarray(out, dtype=float)
    if np.all(np.isnan(out)):
        return (np.nan, np.nan)
    lo, hi = np.nanpercentile(out, [2.5, 97.5])
    return (lo, hi)
