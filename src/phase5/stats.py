"""Phase 5 statistics: Wilson interval, exact two-sided McNemar, paired bootstrap of a mean difference, Holm correction. Pure functions."""

import math
from typing import Dict, List, Sequence

import numpy as np
from scipy.stats import binomtest


def wilson(k: int, n: int, z: float = 1.959964) -> List[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """a, b: boolean per-image correctness/agreement of variant and comparator. Returns discordant counts and the exact two-sided p."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10 = int((a & ~b).sum())          # variant right, comparator wrong
    n01 = int((~a & b).sum())
    n = n10 + n01
    p = 1.0 if n == 0 else float(binomtest(n10, n, 0.5).pvalue)
    return {"n10": n10, "n01": n01, "p": p}


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42, chunk: int = 2000) -> Dict[str, float]:
    """Percentile 95% CI of mean(a) - mean(b) over image resamples (paired), in percentage points."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    rng = np.random.RandomState(seed)
    means = np.empty(n_boot)
    for s in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s)
        means[s:s + m] = d[rng.randint(0, n, size=(m, n))].mean(axis=1)
    return {"diff_pp": float(d.mean() * 100), "ci_lo_pp": float(np.percentile(means, 2.5) * 100), "ci_hi_pp": float(np.percentile(means, 97.5) * 100)}


def holm(pvals: Sequence[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1), in input order."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj
