"""Shared definitions for the revised experiments. Losses use mean squared error."""

import hashlib
import json
from functools import lru_cache

import numpy as np
from scipy.special import betaincinv, roots_legendre
from scipy.stats import norm

ALPHA = 0.1
Q = float(norm.ppf(1 - ALPHA / 2))
SEED = 20261212


def rng_for(experiment, rep, *keys):
    text = json.dumps([experiment, int(rep), *keys], sort_keys=True)
    digest = hashlib.sha256(text.encode()).digest()
    return np.random.default_rng(
        np.random.SeedSequence([SEED, *np.frombuffer(digest[:16], dtype=np.uint32)])
    )


def radius(scores):
    scores = np.asarray(scores)
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - ALPHA)))
    return float(np.partition(scores, k - 1)[k - 1]) if k <= n else float("inf")


def equal_tail(residual):
    s = np.sort(residual)
    n = len(s)
    lo = int(np.floor((n + 1) * ALPHA / 2))
    hi = int(np.ceil((n + 1) * (1 - ALPHA / 2)))
    return (float(s[lo - 1]) if lo > 0 else -np.inf, float(s[hi - 1]) if hi <= n else np.inf)


def shortest_interval(residual):
    s = np.sort(residual)
    count = int(np.ceil(len(s) * (1 - ALPHA)))
    widths = s[count - 1 :] - s[: len(s) - count + 1]
    j = int(np.argmin(widths))
    return float(s[j]), float(s[j + count - 1])


def normal_coverage(q, mean=0.0, scale=1.0):
    return float(norm.cdf((q - mean) / scale) - norm.cdf((-q - mean) / scale))


def normal_interval_coverage(lo, hi, mean=0.0, scale=1.0):
    return float(norm.cdf((hi - mean) / scale) - norm.cdf((lo - mean) / scale))


def ols(x, y, intercept=False):
    z = np.column_stack((np.ones(len(x)), x)) if intercept else x
    coef = np.linalg.solve(z.T @ z, z.T @ y)
    return (float(coef[0]), coef[1:]) if intercept else (0.0, coef)


def truncated_normal_moment(a, r=1.4):
    if abs(a) < 1e-15:
        return 0.0
    c = r / abs(a)
    return float(a * a * 2 * (norm.cdf(c) - 0.5 - c * norm.pdf(c)) + r * r * 2 * norm.sf(c))


@lru_cache(None)
def mean_w(n2, degree=512):
    k = int(np.ceil((n2 + 1) * 0.9))
    x, weights = roots_legendre(degree)
    u = betaincinv(k, n2 + 1 - k, (x + 1) / 2)
    return float((weights / 2) @ norm.ppf((1 + u) / 2))


def groups(x, minimum=10):
    bits = x[:, : min(5, x.shape[1])] > np.median(x[:, : min(5, x.shape[1])], axis=0)
    ids = bits @ (2 ** np.arange(bits.shape[1]))
    return [np.flatnonzero(ids == k) for k in np.unique(ids) if np.sum(ids == k) >= minimum]


def test_metrics(y, pred, q, ids=None):
    covered = np.abs(y - pred) <= q
    out = {"q": float(q), "coverage": float(covered.mean())}
    if ids:
        out["mingc"] = float(min(covered[g].mean() for g in ids))
    return out


def add_metrics(row, name, values):
    for key, value in values.items():
        row[f"{key}_{name}"] = float(value)


def wins(a, b):
    tol = 1e-9 * max(1.0, abs(a), abs(b))
    return float(a < b - tol), float(abs(a - b) <= tol)
