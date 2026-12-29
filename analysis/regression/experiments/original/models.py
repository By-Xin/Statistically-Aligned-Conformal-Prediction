"""Exact KRR / random-feature ridge and forests, with training-only tuning."""

from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold


def kernel(x, z, gamma):
    return np.exp(-gamma * cdist(x, z, "sqeuclidean"))


@dataclass
class FixedKernel:
    x: object
    dual: object
    gamma: float

    def predict(self, z):
        return kernel(z, self.x, self.gamma) @ self.dual


def fixed_kernel(x, y, lam, gamma):
    K = kernel(x, x, gamma)
    K.flat[:: len(x) + 1] += lam * len(x)
    dual = cho_solve(
        cho_factor(K, lower=True, overwrite_a=True, check_finite=False), y, check_finite=False
    )
    return FixedKernel(x, dual, gamma)


def scale_fit(x):
    mean = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-12] = 1.0
    return mean, scale


@dataclass
class TunedKernel:
    mean: object
    scale: object
    x: object
    dual: object
    center: float
    gamma: float
    lam: float
    frequency: object = None
    phase: object = None
    impl: str = "exact"

    def predict(self, z):
        z = (z - self.mean) / self.scale
        if self.impl == "rff":
            phi = np.sqrt(2 / len(self.phase)) * np.cos(z @ self.frequency + self.phase)
            return phi @ self.dual + self.center
        return kernel(z, self.x, self.gamma) @ self.dual + self.center


def fit_krr_multi(x, Y, seed, folds=5, approx_threshold=2000):
    """Each response chooses its own hyperparameters; all see identical folds/grid.

    Responses are centered using the training fold only. This defines a
    translation-equivariant learner. The penalty is n*lambda in sum-loss APIs.
    """
    Y = np.asarray(Y)
    Y = Y[:, None] if Y.ndim == 1 else Y
    lambdas = [1e-4, 1e-3, 1e-2, 0.1]
    multipliers = [0.5, 1.0, 2.0]
    params = [(lam, mul) for mul in multipliers for lam in lambdas]
    losses = np.zeros((len(params), Y.shape[1]))
    approx = len(x) > approx_threshold
    rng = np.random.default_rng(seed)
    base_freq = rng.normal(size=(x.shape[1], 500))
    phase = rng.uniform(0, 2 * np.pi, 500)
    for train, val in KFold(folds, shuffle=True, random_state=seed).split(x):
        mean, scale = scale_fit(x[train])
        xt = (x[train] - mean) / scale
        xv = (x[val] - mean) / scale
        center = Y[train].mean(0)
        yc = Y[train] - center
        for j, (lam, mul) in enumerate(params):
            gamma = mul / max(1, np.sum(xt.var(0)))
            if approx:
                frequency = np.sqrt(2 * gamma) * base_freq
                phi = np.sqrt(2 / 500) * np.cos(xt @ frequency + phase)
                phiv = np.sqrt(2 / 500) * np.cos(xv @ frequency + phase)
                M = phi.T @ phi
                M.flat[::501] += len(train) * lam
                coef = cho_solve(
                    cho_factor(M, lower=True, check_finite=False), phi.T @ yc, check_finite=False
                )
                pred = phiv @ coef + center
            else:
                K = kernel(xt, xt, gamma)
                K.flat[:: len(train) + 1] += len(train) * lam
                coef = cho_solve(
                    cho_factor(K, lower=True, overwrite_a=True, check_finite=False),
                    yc,
                    check_finite=False,
                )
                pred = kernel(xv, xt, gamma) @ coef + center
            losses[j] += np.mean((Y[val] - pred) ** 2, axis=0)
    best = np.argmin(losses, axis=0)
    models = []
    mean, scale = scale_fit(x)
    xt = (x - mean) / scale
    for col, index in enumerate(best):
        lam, mul = params[index]
        gamma = mul / max(1, np.sum(xt.var(0)))
        center = float(Y[:, col].mean())
        yc = Y[:, col] - center
        if approx:
            frequency = np.sqrt(2 * gamma) * base_freq
            phi = np.sqrt(2 / 500) * np.cos(xt @ frequency + phase)
            M = phi.T @ phi
            M.flat[::501] += len(x) * lam
            dual = cho_solve(
                cho_factor(M, lower=True, check_finite=False), phi.T @ yc, check_finite=False
            )
            models.append(
                TunedKernel(mean, scale, None, dual, center, gamma, lam, frequency, phase, "rff")
            )
        else:
            model = fixed_kernel(xt, yc, lam, gamma)
            models.append(TunedKernel(mean, scale, xt, model.dual, center, gamma, lam))
    return models


def fit_rf(x, y, seed, folds=3, trees=256):
    grid = [(leaf, features) for leaf in [2, 10, 30] for features in [0.7, 1.0]]
    errors = np.zeros(len(grid))
    for train, val in KFold(folds, shuffle=True, random_state=seed).split(x):
        for j, (leaf, features) in enumerate(grid):
            model = RandomForestRegressor(
                n_estimators=48,
                min_samples_leaf=leaf,
                max_features=features,
                n_jobs=1,
                random_state=seed,
            )
            model.fit(x[train], y[train])
            errors[j] += np.mean((y[val] - model.predict(x[val])) ** 2)
    leaf, features = grid[int(np.argmin(errors))]
    model = RandomForestRegressor(
        n_estimators=trees,
        min_samples_leaf=leaf,
        max_features=features,
        n_jobs=1,
        random_state=seed,
    )
    model.fit(x, y)
    return model
