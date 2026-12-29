import numpy as np
from common import rng_for
from scipy.special import ndtr, betainc
from scipy.stats import beta

from comparisons import rank_mean, factor

BASE = rank_mean(600, False)
ACP_FACTOR = rank_mean(500, False) * factor(100, 5)
BREAK = (ACP_FACTOR / BASE) ** 2 - 1


def order(values):
    rank = (9 * (values.shape[1] + 1) + 9) // 10 - 1
    return np.partition(abs(values), rank, axis=1)[:, rank]


def globals_of(signed):
    sorted_values = np.sort(signed, axis=1)
    return (sorted_values[:, 570] - sorted_values[:, 29]) / 2, np.min(
        sorted_values[:, 539:] - sorted_values[:, :61], axis=1
    ) / 2


def append(rows, fields, **arrays):
    names = tuple(arrays)
    for values in zip(*arrays.values()):
        rows.append({**fields, **dict(zip(names, values))})


def rotation(batch):
    size = 50
    generator = rng_for("v5_rotation", batch)
    features = generator.normal(size=(size, 600, 6))
    noise = generator.normal(size=(size, 600))
    reps = batch * size + np.arange(size)
    rows = []
    for mse in [0.02, 0.1, 4.0]:
        crossing = (mse - BREAK) / (mse * (1 + BREAK))
        differences = np.array([-0.05, -0.02, 0, 0.02, 0.05]) + crossing
        grid = np.unique(
            np.r_[np.arange(11) / 10, differences[(differences > 0) & (differences < 1)]]
        )
        residual = np.sqrt(mse) * features[:, :, 0] + noise
        vanilla = order(residual)
        glob, envelope = globals_of(residual)
        for fraction in grid:
            design = features[:, :, :5].copy()
            design[:, :, 0] = (
                np.sqrt(1 - fraction) * features[:, :, 0] + np.sqrt(fraction) * features[:, :, 5]
            )
            train = design[:, :100]
            transposed = train.transpose(0, 2, 1)
            coef = np.linalg.solve(transposed @ train, transposed @ residual[:, :100, None])
            acp = order(residual[:, 100:] - (design[:, 100:] @ coef)[:, :, 0])
            deviation = coef[:, :, 0].copy()
            deviation[:, 0] -= np.sqrt(mse * (1 - fraction))
            risk = mse * fraction + np.sum(deviation**2, axis=1)
            expected = ACP_FACTOR * np.sqrt(1 + mse * fraction) - BASE * np.sqrt(1 + mse)
            append(
                rows,
                dict(mse=mse, frac=fraction, crossing=crossing, theory=expected),
                rep=reps,
                acp=acp,
                vanilla=vanilla,
                glob=glob,
                envelope=envelope,
                risk=risk,
                cova=2 * ndtr(acp / np.sqrt(1 + risk)) - 1,
                covv=2 * ndtr(vanilla / np.sqrt(1 + mse)) - 1,
            )
    return rows


def uniform_mass(center, cutoff):
    return np.maximum(0, np.minimum(1, cutoff - center) - np.maximum(-1, -cutoff - center)) / 2


def lookup(batch):
    size = 100
    reps = batch * size + np.arange(size)
    rows = []
    for categories in [20, 100, 300, 1000]:
        generator = rng_for("v5_lookup", batch, categories)
        table = generator.choice([-1, 1], size=(size, categories))
        indices = generator.integers(categories, size=(size, 600))
        signs = generator.choice([-1, 1], size=(size, 600))
        noise = generator.uniform(-1, 1, size=(size, 600))
        signed = 4 * signs + noise
        vanilla = order(signed)
        glob, envelope = globals_of(signed)
        shift = (noise[:, :100] * signs[:, :100]).mean(1)
        acp = order(noise[:, 100:] - signs[:, 100:] * shift[:, None])
        assert acp.max() <= 2
        for fit in [100, 591]:
            seen = np.zeros_like(table, dtype=bool)
            seen[np.arange(size)[:, None], indices[:, :fit]] = True
            for guess in [0, 1]:
                error = 4 * (table - np.where(seen, table, guess))
                mass = (error == 0).mean(1)
                held = np.take_along_axis(error, indices[:, fit:], axis=1) + noise[:, fit:]
                target = order(held)
                count = 600 - fit
                rank = (9 * (count + 1) + 9) // 10
                predicted = betainc(rank, count + 1 - rank, mass)
                cutoff = beta.ppf(0.005, rank, count + 1 - rank)
                append(
                    rows,
                    dict(categories=categories, fit=fit, guess=guess, cutoff=cutoff),
                    rep=reps,
                    unseen=1 - seen.mean(1),
                    mass=mass,
                    prob=predicted,
                    acp=acp,
                    target=target,
                    vanilla=vanilla,
                    glob=glob,
                    envelope=envelope,
                    cova=uniform_mass(shift, acp),
                    covt=uniform_mass(error, target[:, None]).mean(1),
                    covv=np.clip((vanilla - 3) / 2, 0, 1),
                )
    return rows
