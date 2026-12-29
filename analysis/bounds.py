"""Re-evaluate the bounds for Table A.1."""

from pathlib import Path
from math import ceil, floor, sqrt, log
import numpy as np
from scipy.stats import f, chi2, norm, beta

n, d, dg, n1 = 600, 2000, 5, 100
n2 = n - n1
nu = n1 - dg + 1
tau2, sigma2, gamma2 = 16 / d, 1.0, 4.0


# Integer expression for ceil(0.9*(m+1)).
def k(m):
    return (9 * (m + 1) + 9) // 10


def w(m, u):
    return norm.ppf((1 + beta.ppf(u, k(m), m + 1 - k(m))) / 2)


def bound_row(omega2, delta):
    s02 = sigma2 + omega2
    UA = sqrt(s02) * w(n2, 1 - delta / 2) * sqrt(1 + dg / nu * f.ppf(1 - delta, dg, nu))
    m = np.arange(1, n + 1)
    m = m[k(m) <= m]
    T = w(m, delta / 2) * np.sqrt(sigma2 + tau2 * chi2.ppf(delta, d - n + m))
    BT = min(T)
    BG = sqrt(s02 + gamma2) * norm.ppf(0.95 - sqrt(log(2 / delta) / (2 * n)))
    print(f"omega^2={omega2:.2f}, delta={delta:.4f}, m*={m[np.argmin(T)]}")
    print("UA, BT, BG:", *[f"{x:.10f}" for x in (UA, BT, BG)])
    upper = ceil(1e4 * UA) / 1e4
    lower = [floor(1e4 * x) / 1e4 for x in (BT, BG)]
    print(
        "Table A.1 (outward rounding):",
        *[f"{x:.4f}" for x in (upper, *lower)],
        f"{1 - 4 * delta:.2f}",
    )
    assert upper < min(lower) and m[np.argmin(T)] == 9
    return [
        f"{omega2:g}",
        f"{delta:.4f}",
        *[f"{x:.4f}" for x in [upper, *lower]],
        f"{1 - 4 * delta:.2f}",
    ]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    path = parser.parse_args().output
    rows = [bound_row(omega, delta) for omega, delta in ((0.0, 0.01), (0.25, 0.01), (0.0, 0.0025))]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            print(" & ".join(row), chr(92) * 2, file=handle)
