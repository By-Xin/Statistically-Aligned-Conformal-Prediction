"""Source information and correction complexity, equal target-label budgets.

Independent follow-up. Frozen-source caches use source labels only. Calibration
and test values never enter fitting, tuning, or selection of the split.
"""

import os

for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[key] = "1"
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from common import rng_for, radius, equal_tail
from models import fit_rf
from sensitivity import fit_both

BASE = Path(__file__).resolve().parent
VERSION = "mechanism-v1"


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False) + "\n")
    tmp.replace(path)


def source_function(x):
    return (
        2 * np.sin(3 * x[:, 0])
        + 1.5 * np.cos(2 * x[:, 1])
        + 1.2 * np.sin(x[:, 2] + x[:, 3])
        + 1.5 * x[:, 4] / np.pi
        + np.cos(x[:, 0] + x[:, 1])
    )


def correction(x, k):
    # The single-frequency experiment in Table C.5, for X uniform on [-pi,pi]^5.
    return 2 * np.sqrt(2) * np.sin(k * x[:, 0])


def source_cache(rep, root):
    path = root / "source_cache" / f"{rep:04d}.npz"
    if path.exists():
        return str(path)
    rng = rng_for(VERSION + "_nonlinear", rep)
    x = rng.uniform(-np.pi, np.pi, (800 + 1000 + 4000, 5))
    h = source_function(x)
    eps = rng.normal(size=len(x))
    xs = rng.uniform(-np.pi, np.pi, (5000, 5))
    ys = source_function(xs) + rng.normal(size=5000)
    source = RandomForestRegressor(
        n_estimators=256, min_samples_leaf=2, max_features=1.0, random_state=rep + 54123, n_jobs=1
    )
    source.fit(xs, ys)
    pred = source.predict(x)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=x, h=h, eps=eps, learned=pred)
    return str(path)


def nonlinear_task(rep, n, k, mode, learner, root):
    path = root / "raw" / f"nonlinear_{rep:04d}_{n}_{k}_{mode}_{learner}.json"
    if path.exists():
        return str(path)
    data = np.load(root / "source_cache" / f"{rep:04d}.npz")
    x = data["x"]
    h = data["h"]
    eps = data["eps"]
    base = h if mode == "analytic" else data["learned"]
    g = correction(x, k)
    f = h + g
    y = f + eps
    tr = np.arange(n)
    ca = np.arange(800, 1800)
    te = np.arange(1800, len(x))
    seed = rep + 19871
    if learner == "KRR":
        both = fit_both(x[tr], np.column_stack((y[tr] - base[tr], y[tr])), seed)
        fits = both["wide"]
        info = {}
        for name, fit in zip(["ACP", "Target"], fits):
            info["lambda_" + name] = fit.lam
            info["bandwidth_multiplier_" + name] = fit.gamma * 5
    else:
        fits = [fit_rf(x[tr], resp, seed) for resp in [y[tr] - base[tr], y[tr]]]
        info = {}
        for name, fit in zip(["ACP", "Target"], fits):
            info["leaf_" + name] = fit.min_samples_leaf
    row = dict(
        family="nonlinear",
        rep=rep,
        n1=n,
        n2=1000,
        n_target=n + 1000,
        k=k,
        mode=mode,
        learner=learner,
        source_train=0 if mode == "analytic" else 5000,
        source_mse_plugin=float(np.mean((f[te] - base[te]) ** 2)),
        source_estimation_mse_plugin=float(np.mean((h[te] - base[te]) ** 2)),
        **info,
    )
    # Integrate independent test noise analytically, conditional on test X.
    # This reduces MC noise; test covariates are never used for tuning.
    from scipy.special import ndtr

    def coverage(lo, hi, pred):
        err = f[te] - pred
        return float(np.mean(ndtr(hi - err) - ndtr(lo - err)))

    for name, fit in zip(["ACP", "Target"], fits):
        pc = fit.predict(x[ca])
        pt = fit.predict(x[te])
        if name == "ACP":
            pc += base[ca]
            pt += base[te]
        q = radius(abs(y[ca] - pc))
        row["q_" + name] = q
        row["coverage_" + name] = coverage(-q, q, pt)
        row["risk_" + name] = float(np.mean((f[te] - pt) ** 2))
    full = np.r_[tr, ca]
    res = y[full] - base[full]
    qv = radius(abs(res))
    lo, hi = equal_tail(res)
    row.update(
        q_Vanilla=qv,
        q_GlobalEqualTail=(hi - lo) / 2,
        coverage_Vanilla=coverage(-qv, qv, base[te]),
        coverage_GlobalEqualTail=coverage(lo, hi, base[te]),
    )
    save_json(path, [row])
    return str(path)
