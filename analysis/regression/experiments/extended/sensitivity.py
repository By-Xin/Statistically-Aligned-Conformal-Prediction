import numpy as np
from scipy.linalg import eigh
from sklearn.model_selection import KFold
from models import kernel, scale_fit, fixed_kernel, TunedKernel

LAMBDAS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1]
MULTIPLIERS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]


def fit_both(x, Y, seed):
    """Select original and expanded grids with identical folds and exact kernels."""
    Y = np.asarray(Y)
    Y = Y[:, None] if Y.ndim == 1 else Y
    params = [(lam, mul) for mul in MULTIPLIERS for lam in LAMBDAS]
    losses = np.zeros((len(params), Y.shape[1]))
    for train, val in KFold(5, shuffle=True, random_state=seed).split(x):
        mean, scale = scale_fit(x[train])
        xt = (x[train] - mean) / scale
        xv = (x[val] - mean) / scale
        center = Y[train].mean(0)
        yc = Y[train] - center
        for j, mul in enumerate(MULTIPLIERS):
            gamma = mul / max(1, np.sum(xt.var(0)))
            K = kernel(xt, xt, gamma)
            Kv = kernel(xv, xt, gamma)
            eigen, V = eigh(K, check_finite=False, overwrite_a=True)
            trans = V.T @ yc
            for k, lam in enumerate(LAMBDAS):
                coef = V @ (trans / (eigen[:, None] + len(train) * lam))
                losses[j * len(LAMBDAS) + k] += np.mean(
                    (Y[val] - (Kv @ coef + center)) ** 2, axis=0
                )
    narrow = np.array(
        [
            i
            for i, (lam, mul) in enumerate(params)
            if lam in [1e-4, 1e-3, 1e-2, 0.1] and mul in [0.5, 1.0, 2.0]
        ]
    )
    selected = {
        "wide": np.argmin(losses, axis=0),
        "narrow": narrow[np.argmin(losses[narrow], axis=0)],
    }
    mean, scale = scale_fit(x)
    xt = (x - mean) / scale
    models = {}
    cache = {}
    for mode, indices in selected.items():
        models[mode] = []
        for col, index in enumerate(indices):
            if (col, int(index)) not in cache:
                lam, mul = params[index]
                gamma = mul / max(1, np.sum(xt.var(0)))
                center = float(Y[:, col].mean())
                fit = fixed_kernel(xt, Y[:, col] - center, lam, gamma)
                cache[col, int(index)] = TunedKernel(mean, scale, xt, fit.dual, center, gamma, lam)
            models[mode].append(cache[col, int(index)])
    return models
