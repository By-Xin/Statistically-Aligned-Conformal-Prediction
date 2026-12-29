from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import betaln, betainc, ndtr, ndtri, roots_legendre
from scipy.stats import beta, chi2, norm

ROOT = Path(__file__).resolve().parent


def table(name, rows):
    text = "\\\\\n".join(" & ".join(map(str, row)) for row in rows)
    (TABLES / (name + ".tex")).write_text(text + "\n")


def factor(fit, dim):
    degrees = fit - dim + 1
    return np.exp(betaln((degrees - 1) / 2, dim / 2) - betaln(degrees / 2, dim / 2))


@lru_cache(None)
def expectation(size, rank):
    assert 1 <= rank <= size
    center = ndtri(0.95)
    return quad(
        lambda point: betainc(size + 1 - rank, rank, 2 * ndtr(-point)),
        0,
        14,
        points=[center],
        epsabs=1e-12,
        epsrel=1e-12,
    )[0]


def rank_mean(size, randomized):
    lower, remainder = divmod(9 * (size + 1), 10)
    top = lower + int(remainder > 0)
    weight = remainder / 10 if randomized else 1
    return weight * expectation(size, top) + (1 - weight) * expectation(size, lower)


def simulate(size, generator, repeats):
    lower, remainder = divmod(9 * (size + 1), 10)
    top = lower + int(remainder > 0)
    upper_cdf = generator.beta(top, size + 1 - top, repeats)
    lower_cdf = upper_cdf * generator.beta(lower, 1, repeats) if remainder else upper_cdf
    randomized = np.where(generator.random(repeats) < remainder / 10, upper_cdf, lower_cdf)
    return np.array([upper_cdf, randomized]), ndtri((1 + np.array([upper_cdf, randomized])) / 2)


def rounding():
    rows, details = [], []
    for total in [18, 20, 28, 38, 50, 100, 200, 1000]:
        half = total // 2
        generator = np.random.default_rng([20261213, total, 90])
        repeats = 100000
        coverage_a, radii_a = simulate(half, generator, repeats)
        coverage_v, radii_v = simulate(total, generator, repeats)
        radii_a *= np.sqrt(1 + generator.chisquare(1, repeats) / generator.chisquare(half, repeats))
        item = [
            total,
            f"{((9 * (half + 1) + 9) // 10) / (half + 1):.4f}",
            f"{((9 * (total + 1) + 9) // 10) / (total + 1):.4f}",
        ]
        for index, mode in enumerate(["ceiling", "random"]):
            mean_a = rank_mean(half, index) * factor(half, 1)
            mean_v = rank_mean(total, index)
            theory = mean_a / mean_v
            ratio = radii_a[index].mean() / radii_v[index].mean()
            error = (
                (radii_a[index] - ratio * radii_v[index]).std(ddof=1)
                / np.sqrt(repeats)
                / radii_v[index].mean()
            )
            assert abs(theory - ratio) < 5 * error
            item.extend([f"{theory:.4f}", f"{ratio:.4f}"])
            details.append(
                dict(
                    total=total,
                    rule=mode,
                    mean_a=mean_a,
                    mean_v=mean_v,
                    ratio=theory,
                    estimate=ratio,
                    se=error,
                    coverage_a=coverage_a[index].mean(),
                    coverage_v=coverage_v[index].mean(),
                    threshold=theory**2 - 1,
                )
            )
        rows.append(item)
    result = pd.DataFrame(details)
    result.to_csv(DEST / "rounding.csv", index=False)
    table("rounding", rows)
    print(result.round(6).to_string(index=False))


def allocation():
    sizes = np.arange(9, 64001)
    ranks = (9 * (sizes + 1) + 9) // 10
    low = np.maximum(0, ndtri(0.95) - 18 / np.sqrt(sizes))
    high = ndtri(0.95) + 34 / np.sqrt(sizes)
    area = np.zeros_like(low)
    for node, weight in zip(*roots_legendre(180)):
        point = low + (high - low) * (node + 1) / 2
        area += weight * betainc(sizes + 1 - ranks, ranks, 2 * ndtr(-point))
    means = low + (high - low) * area / 2
    results, rows = [], []
    import linear

    cases = sorted((t["d"], t["n"]) for t in linear.tasks("full") if t["experiment"] == "E5")
    for dim, total in cases:
        fit = np.arange(dim + 1, total - 8)
        values = means[total - fit - 9] * factor(fit, dim)
        best = fit[values.argmin()]
        optimum = rank_mean(total - best, False) * factor(best, dim)
        equal = rank_mean(total // 2, False) * factor(total // 2, dim)
        gain = 100 * (1 - optimum / equal)
        grid = pd.DataFrame(linear.e5({"n": total, "d": dim}))
        splits = [
            grid.loc[grid[key].idxmin(), "xi"] for key in ["mean_radius", "q95", "algebraic_upper"]
        ]
        valid = grid.upper_applicable.sum()
        rows.append([dim, total, best, f"{gain:.4f}", *[f"{value:.2f}" for value in splits], valid])
        results.append(
            dict(
                dim=dim,
                total=total,
                best=best,
                optimum=optimum,
                equal=equal,
                gain_percent=gain,
                mean_grid=splits[0],
                q95_grid=splits[1],
                bound_grid=splits[2],
                valid=valid,
            )
        )
    result = pd.DataFrame(results)
    result.to_csv(DEST / "splits.csv", index=False)
    print(result.round(6).to_string(index=False))
    table("split_gains", rows)


def bounds():
    rows = []
    sizes = np.arange(9, 601)
    ranks = (9 * (sizes + 1) + 9) // 10
    for failure in [0.01, 0.0025]:
        tail = norm.ppf((1 + beta.ppf(failure / 2, ranks, sizes + 1 - ranks)) / 2)
        for strength in [1, 2, 4]:
            for method, degrees in [("all", 1400), ("fit", 1400 + sizes)]:
                lower = tail * np.sqrt(1 + strength**2 / 2000 * chi2.ppf(failure, degrees))
                rows.append(
                    dict(
                        failure=failure,
                        strength=strength,
                        method=method,
                        minimum=lower.min(),
                        argmin=sizes[lower.argmin()],
                        at500=lower[491],
                    )
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(DEST / "bounds.csv", index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    import argparse
    import sys

    sys.path.insert(0, str(ROOT / "original"))
    parser = argparse.ArgumentParser(
        description="Compute the rank, bound and allocation comparisons."
    )
    parser.add_argument("--output", type=Path, required=True)
    DEST = parser.parse_args().output
    TABLES = DEST / "tables"
    DEST.mkdir(parents=True, exist_ok=False)
    TABLES.mkdir()
    rounding()
    bounds()
    allocation()
