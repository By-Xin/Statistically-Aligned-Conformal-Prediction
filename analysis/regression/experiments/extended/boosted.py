import time
from setup_run import ROOT, target_pool, subset, np
import ctypes
from scipy.special import betainc
from sklearn.model_selection import KFold
from common import radius

LIB = ctypes.CDLL(str(ROOT / "length_boost.so"))
ARRAY = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
LIB.boost.argtypes = [ctypes.c_int] * 5 + [ARRAY] * 6
LIB.boost.restype = None
LIB.soft_quantile.argtypes = [ctypes.c_int] + [ARRAY] * 3
LIB.soft_quantile.restype = ctypes.c_double
ROUNDS = 500


def hd_weights(size):
    return np.diff(betainc(0.9 * (size + 1), 0.1 * (size + 1), np.arange(size + 1) / size))


def train(features, residual, fit, rounds, validate=False):
    total, width = features.shape
    unit = max(np.sqrt(np.mean(residual[:fit] ** 2)), 1e-8)
    losses = np.zeros(rounds + 1)
    location = np.zeros(total)
    scale = np.ones(total)
    validation = total - fit if validate else 0
    assert len(residual) == fit + validation and (not validate or validation >= 9)
    LIB.boost(
        fit,
        total,
        width,
        rounds,
        validation,
        np.ascontiguousarray(features),
        np.ascontiguousarray(residual / unit),
        hd_weights(fit),
        location,
        scale,
        losses,
    )
    return location * unit, scale * unit, losses * unit


def evaluate(dataset, rep, budgets=(25, 50, 100)):
    data = target_pool(dataset, rep)
    rows = []
    for budget in budgets:
        start = time.time()
        features, labels, base, xt, yt, frozen, fit, checksum = subset(data, budget)
        residual = labels - base
        folds = min(3, fit // 9)
        costs = []
        for training, held in KFold(folds, shuffle=True, random_state=rep + 537).split(
            features[:fit]
        ):
            indices = np.r_[training, held]
            costs.append(
                train(features[indices], residual[indices], len(training), ROUNDS, True)[2]
            )
        chosen = int(np.argmin(np.mean(costs, axis=0)))
        location, scale, _ = train(np.vstack([features, xt]), residual[:fit], fit, chosen)
        cutoff = radius(
            abs(residual[fit:] - location[fit : len(labels)]) / scale[fit : len(labels)]
        )
        halfwidth = scale[len(labels) :] * cutoff
        hit = abs(yt - frozen - location[len(labels) :]) <= halfwidth
        assert np.isfinite(halfwidth).all() and np.all(halfwidth > 0)
        rows.append(
            dict(
                dataset=dataset,
                rep=rep,
                budget=budget,
                pool=checksum,
                folds=folds,
                rounds=chosen,
                length_Boost=2 * halfwidth.mean(),
                cov_Boost=hit.mean(),
                seconds_Boost=time.time() - start,
            )
        )
    return rows


def verify():
    generator = np.random.default_rng(204)
    scores = np.ascontiguousarray(generator.exponential(10, 50))
    weights = hd_weights(len(scores))
    direction = generator.normal(size=len(scores))

    def soft(values):
        grad = np.zeros_like(values)
        value = LIB.soft_quantile(len(values), values, weights, grad)
        return value, grad

    step = 1e-6
    derivative = (soft(scores + step * direction)[0] - soft(scores - step * direction)[0]) / (
        2 * step
    )
    np.testing.assert_allclose(derivative, soft(scores)[1] @ direction, atol=1e-7)
