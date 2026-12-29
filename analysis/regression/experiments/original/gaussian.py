import numpy as np
from common import rng_for, shortest_interval, equal_tail, radius
from scipy.linalg import solve_triangular, cho_factor, cho_solve
from scipy.special import ndtr
from sklearn.model_selection import KFold

PENALTY = np.logspace(-4, 3, 15)
SCALES = [0, 1, 2, 4]
OMITTED = [0, 0.25, 0.60, 0.70, 1, 2, 4]


def solve_ridge(design, gram, response, train, test, final=False):
    size = len(train)
    dim = design.shape[1]
    basis, upper = np.linalg.qr(design[train], mode="complete")
    inverse = solve_triangular(upper[:dim], basis[:, :dim].T)
    kernel = gram[np.ix_(train, train)]
    extra = basis[:, dim:]
    values, rotation = np.linalg.eigh(extra.T @ kernel @ extra)
    directions = extra @ rotation
    factors = 1 / (values[None, :] + size * PENALTY[:, None])
    projection = directions.T @ response[train]
    if final:
        dual = directions @ (factors[:, :, None] * projection)
        primary = inverse @ (response[train] - kernel @ dual)
        return dual, primary
    weights = design[test] @ inverse
    mapped = (gram[np.ix_(test, train)] - weights @ kernel) @ directions
    return weights @ response[train] + (mapped * factors[:, None, :]) @ projection


def ordinary(features, response, truth, dim, fit, seed):
    design = features[:fit, :dim]
    other = features[:fit, dim:]
    gram = other @ other.T
    losses = np.zeros((len(PENALTY), response.shape[1]))
    for train, held in KFold(10, shuffle=True, random_state=seed).split(design):
        predicted = solve_ridge(design, gram, response, train, held)
        losses += np.mean((predicted - response[held]) ** 2, axis=1)
    indices = np.argmin(losses, axis=0)
    matches = np.isclose(losses, losses.min(0), rtol=1e-12, atol=1e-14).sum(0)
    dual, primary = solve_ridge(design, gram, response, np.arange(fit), None, True)
    cols = np.arange(response.shape[1])
    chosen = dual[indices, :, cols].T
    coefficients = np.vstack([primary[indices, :, cols].T, other.T @ chosen])
    return metrics(features, response, truth, coefficients, fit), PENALTY[indices], matches


def metrics(features, response, truth, coefficients, fit):
    errors = abs(response[fit:] - features[fit:] @ coefficients)
    index = (9 * (len(errors) + 1) + 9) // 10 - 1
    radii = np.partition(errors, index, axis=0)[index]
    risk = np.sum((coefficients - truth) ** 2, axis=0)
    return radii, 2 * ndtr(radii / np.sqrt(1 + risk)) - 1, risk


def evaluate(rep):
    generator = rng_for("mechanism-v1_linear", rep)
    features = generator.normal(size=(600, 2000))
    noise = generator.normal(size=600)
    source = generator.normal(size=2000) / np.sqrt(2000)
    output = []
    for dim in [1, 5, 20, 40, 80]:
        settings = [
            (strength, omitted) for strength in SCALES for omitted in (OMITTED if dim == 5 else [0])
        ]
        signal = np.array([item[0] for item in settings])
        error = np.array([item[1] for item in settings])
        correction = np.zeros((2000, len(settings)))
        correction[:dim] = 2 / np.sqrt(dim)
        correction[dim] = np.sqrt(error)
        truth = correction + source[:, None] * signal
        residual = features @ correction + noise[:, None]
        response = features @ truth + noise[:, None]
        aligned = np.zeros_like(correction)
        aligned[:dim] = np.linalg.lstsq(features[:100, :dim], residual[:100], rcond=None)[0]
        acp, cova, riska = metrics(features, residual, correction, aligned, 100)
        for fit in [100, 300, 500] if dim == 5 and rep < 500 else [100]:
            keep = (
                np.arange(len(settings))
                if fit == 100
                else np.flatnonzero((signal == 4) & np.isin(error, [0, 0.25, 0.70]))
            )
            (target, covt, riskt), penalties, ties = ordinary(
                features, response[:, keep], truth[:, keep], dim, fit, rep + 1627
            )
            posterior = correction[:, keep].copy()
            train = features[:fit]
            gram = train @ train.T
            for strength in np.unique(signal[keep]):
                if strength == 0:
                    continue
                coeff = cho_solve(
                    cho_factor(gram + 2000 / strength**2 * np.eye(fit)),
                    train @ (strength * source) + noise[:fit],
                )
                posterior[:, signal[keep] == strength] += (train.T @ coeff)[:, None]
            privileged, covp, riskp = metrics(
                features, response[:, keep], truth[:, keep], posterior, fit
            )
            for col, index in enumerate(keep):
                signed = residual[:, index]
                low, high = shortest_interval(signed)
                left, right = equal_tail(signed)
                vanilla = radius(abs(signed))
                scale = np.sqrt(5 + error[index])
                output.append(
                    dict(
                        rep=rep,
                        dim=dim,
                        strength=signal[index],
                        omega2=error[index],
                        fit=fit,
                        acp=acp[index],
                        target=target[col],
                        priv=privileged[col],
                        vanilla=vanilla,
                        glob=(right - left) / 2,
                        envelope=(high - low) / 2,
                        cova=cova[index],
                        covt=covt[col],
                        covp=covp[col],
                        covv=2 * ndtr(vanilla / scale) - 1,
                        covg=ndtr(right / scale) - ndtr(left / scale),
                        riska=riska[index],
                        riskt=riskt[col],
                        riskp=riskp[col],
                        penalty=penalties[col],
                        ties=ties[col],
                    )
                )
    return output
