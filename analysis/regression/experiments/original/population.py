"""Perturbations of the center, Section 5.2.1."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_hermitenorm
from scipy.stats import norm, laplace, gamma
from common import Q


def law(name):
    if name == "normal":
        return norm.cdf, norm.pdf, lambda rng, n: rng.normal(size=n), Q
    if name == "laplace":
        return (
            laplace.cdf,
            laplace.pdf,
            lambda rng, n: rng.laplace(size=n),
            float(laplace.ppf(0.95)),
        )

    def F(x):
        return gamma.cdf(4 + 2 * np.asarray(x), 4)

    def f(x):
        return 2 * gamma.pdf(4 + 2 * np.asarray(x), 4)

    q = brentq(lambda t: F(t) - F(-t) - 0.9, 0, 10)
    return F, f, lambda rng, n: (rng.gamma(4, size=n) - 4) / 2, q


def cdf_shift(name, h, t):
    F, _, _, _ = law(name)
    if h == "constant":
        return lambda x: float(F(x - t) - F(-x - t))
    if name == "normal":
        return lambda x: float(2 * norm.cdf(x / np.sqrt(1 + t * t)) - 1)
    z, w = roots_hermitenorm(256)
    w = w / np.sqrt(2 * np.pi)
    return lambda x: float(w @ (F(x - t * z) - F(-x - t * z)))


def e1_pop(t):
    F, f, _, q = law(t["noise"])
    location_first = (f(q) - f(-q)) / (f(q) + f(-q))
    first = location_first if t["h"] == "constant" else 0.0
    if t["noise"] == "normal":
        second = q / 2
    elif t["noise"] == "laplace":
        second = 0.5
    else:

        def derivative(x):
            z = 4 + 2 * x
            return float(4 * gamma.pdf(z, 4) * (3 / z - 1)) if z > 0 else 0.0

        if t["h"] == "constant":
            # Implicit differentiation also includes movement of the quantile.
            second = -(
                derivative(q) * (location_first - 1) ** 2
                - derivative(-q) * (location_first + 1) ** 2
            ) / (2 * (f(q) + f(-q)))
        else:
            second = (derivative(-q) - derivative(q)) / (2 * (f(q) + f(-q)))
    rows = []
    for amp in np.r_[-np.geomspace(1e-4, 0.4, 20)[::-1], np.geomspace(1e-4, 0.4, 20)]:
        G = cdf_shift(t["noise"], t["h"], amp)
        quant = brentq(lambda x: G(x) - 0.9, 0, 20, xtol=1e-13)
        rows.append(
            dict(
                rep=0,
                noise=t["noise"],
                h=t["h"],
                amplitude=float(amp),
                q_reference=q,
                q_population=quant,
                shift=quant - q,
                D2=float(amp * amp),
                mean_error=float(amp if t["h"] == "constant" else 0),
                first_coefficient=float(first),
                second_coefficient=float(second),
            )
        )
    return rows
