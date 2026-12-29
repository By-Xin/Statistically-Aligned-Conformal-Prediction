"""Paired linear, global-recalibration and exact-distribution experiments."""

import numpy as np
from scipy.special import betainc, betaincinv, gammaln, roots_legendre
from scipy.optimize import brentq
from scipy.stats import norm

from common import (
    Q,
    rng_for,
    radius,
    equal_tail,
    shortest_interval,
    ols,
    normal_coverage,
    normal_interval_coverage,
    truncated_normal_moment,
    mean_w,
    wins,
)


def tasks(profile):
    pilot = profile == "pilot"
    out = []

    def add(experiment, total, batch, **config):
        for start in range(0, total, batch):
            out.append(
                dict(experiment=experiment, start=start, stop=min(total, start + batch), **config)
            )

    for n in [200, 3200] if pilot else [200, 400, 800, 1600, 3200, 6400, 12800]:
        add("E2A", 40 if pilot else 4000, 10, n=n, d=5)
    for n in [500] if pilot else [500, 2000]:
        for a in [0.0, 0.5] if pilot else [0.0, 0.1, 0.25, 0.5, 1.0]:
            add("E3A", 40 if pilot else 2000, 20, n=n, a=a, d=5)
    for n in [1000] if pilot else [250, 1000, 4000, 16000, 64000]:
        for d in [5] if pilot else [1, 5, 20]:
            add("E5", 1, 1, n=n, d=d)
    return out


def e2a(t):
    n, d = t["n"], t["d"]
    n1 = n // 2
    n2 = n - n1
    amplitudes = np.r_[0.0, np.geomspace(0.01, 1, 25)]
    rows = []
    c0 = 2 * norm.pdf(Q + 0.3)
    L = norm.pdf(1)
    delta = 0.01
    dp = 0.02
    e2 = np.sqrt(np.log(2 / dp) / (2 * n2))
    en = np.sqrt(np.log(2 / dp) / (2 * n))
    u = int(np.ceil((n2 + 1) * 0.9)) / n2 - 0.9
    rho2 = 18 * (d + np.log(2 / delta)) / n1
    b = (u + e2 + L * rho2) / c0
    design_ok = np.sqrt(d / n1) + np.sqrt(2 * np.log(4 / delta) / n1) <= 0.2247
    for rep in range(t["start"], t["stop"]):
        rng = rng_for("E2A", rep, n, d)
        x = rng.normal(size=(n, d))
        eps = rng.normal(size=n)
        _, noise_coef = ols(x[:n1], eps[:n1])
        risk = float(noise_coef @ noise_coef)
        qa = radius(np.abs(eps[n1:] - x[n1:] @ noise_coef))
        qo = radius(np.abs(eps[n1:]))
        conditional = (u + e2 + L * risk) / c0
        for a in amplitudes:
            residual = eps + a * x[:, 0]
            qv = radius(np.abs(residual))
            qs = radius(np.abs(residual[n1:]))
            m = truncated_normal_moment(a)
            lower = min((0.117 * m - en) / (2 * norm.pdf(Q)), 0.3)
            row = dict(
                rep=rep,
                n=n,
                n1=n1,
                n2=n2,
                d=d,
                a=float(a),
                risk=risk,
                q_ACP=qa,
                q_Vanilla=qv,
                q_VanillaSplit=qs,
                q_OracleCP=qo,
                q_Oracle=Q,
                coverage_ACP=normal_coverage(qa, scale=np.sqrt(1 + risk)),
                coverage_Vanilla=normal_coverage(qv, scale=np.sqrt(1 + a * a)),
                coverage_VanillaSplit=normal_coverage(qs, scale=np.sqrt(1 + a * a)),
                coverage_OracleCP=normal_coverage(qo),
                coverage_Oracle=0.9,
                theory_upper=b,
                theory_lower=lower,
                theory_valid=bool(design_ok and b <= 0.3 and 0.117 * m > en),
                theory_predict_shorter=bool(
                    design_ok and b <= 0.3 and b < lower and 0.117 * m > en
                ),
                conditional_bound=conditional,
                conditional_valid=bool(conditional <= 0.3),
                conditional_violation=bool(conditional <= 0.3 and abs(qa - Q) > conditional),
            )
            row["win_ACP_Vanilla"], row["tie_ACP_Vanilla"] = wins(qa, qv)
            rows.append(row)
    return rows


def e3a(t):
    n, d, a = t["n"], t["d"], t["a"]
    n1 = n // 2
    n2 = n - n1
    rows = []
    scale = np.sqrt(1 + a * a)
    V = truncated_normal_moment(a)
    bound = min((0.117 * V - 2 * np.sqrt(np.log(100) / (2 * n))) / (2 * norm.pdf(Q)), 0.3)
    bound_valid = 0.117 * V > 2 * np.sqrt(np.log(100) / (2 * n))
    for rep in range(t["start"], t["stop"]):
        rng = rng_for("E3A", rep, n, d, a)
        x = rng.normal(size=(n, d))
        eps = rng.normal(size=n)
        residual = a * x[:, 0] + eps
        for b in [0.0, 0.5, 1.0, 2.0]:
            r = residual + b
            c, coef = ols(x[:n1], r[:n1], True)
            qa = radius(np.abs(r[n1:] - c - x[n1:] @ coef))
            error = coef.copy()
            error[0] -= a
            risk = (c - b) ** 2 + error @ error
            row = dict(
                rep=rep,
                n=n,
                n1=n1,
                n2=n2,
                d=d,
                a=a,
                b=b,
                V=V,
                risk=float(risk),
                q_ACP=qa,
                coverage_ACP=normal_coverage(qa, mean=b - c, scale=np.sqrt(1 + error @ error)),
                q_Oracle=Q,
                coverage_Oracle=0.9,
                theory_lower=bound,
                theory_valid=bool(bound_valid),
            )
            for name, center in [
                ("GlobalShift", float(r[:n1].mean())),
                ("GlobalMedian", float(np.median(r[:n1]))),
            ]:
                q = radius(np.abs(r[n1:] - center))
                row["q_" + name] = q
                row["coverage_" + name] = normal_coverage(q, mean=b - center, scale=scale)
            for name, interval in [
                ("GlobalEqualTail", equal_tail(r)),
                ("GlobalShortest", shortest_interval(r)),
            ]:
                lo, hi = interval
                row["q_" + name] = (hi - lo) / 2
                row["coverage_" + name] = normal_interval_coverage(lo, hi, mean=b, scale=scale)
            for name, rr in [("Vanilla", r), ("VanillaSplit", r[n1:])]:
                q = radius(np.abs(rr))
                row["q_" + name] = q
                row["coverage_" + name] = normal_coverage(q, mean=b, scale=scale)
            row["global_bound_violation"] = bool(
                bound_valid and row["q_GlobalShortest"] - Q < bound
            )
            row["win_ACP_AllGlobal"], _ = wins(qa, row["q_GlobalShortest"])
            rows.append(row)
    return rows


def e5(t):
    n, d = t["n"], t["d"]
    nodes, weights = roots_legendre(768)
    u = (nodes + 1) / 2
    weights = weights / 2
    rows = []
    c0 = 2 * norm.pdf(Q + 0.3)
    L = norm.pdf(1)
    for xi in np.round(np.arange(0.02, 0.90, 0.02), 2):
        n1 = int(round(n * xi))
        n2 = n - n1
        if n1 <= d + 2:
            continue
        nu = n1 - d + 1
        scale = 1 / np.sqrt(1 - betaincinv(d / 2, nu / 2, u))
        k = int(np.ceil((n2 + 1) * 0.9))

        def cdf(q):
            h = np.clip(2 * norm.cdf(q / scale) - 1, 0, 1)
            return float(weights @ betainc(k, n2 + 1 - k, h))

        q95 = brentq(lambda q: cdf(q) - 0.95, Q, 10, xtol=1e-10)
        factor = np.exp(
            gammaln((nu - 1) / 2)
            + gammaln((nu + d) / 2)
            - gammaln(nu / 2)
            - gammaln((nu + d - 1) / 2)
        )
        mean = mean_w(n2, 768) * factor
        rho2 = 18 * (d + np.log(200)) / n1
        e = np.sqrt(np.log(100) / (2 * n2))
        rounding = k / n2 - 0.9
        bound = (rounding + e + L * rho2) / c0
        valid = np.sqrt(d / n1) + np.sqrt(2 * np.log(400) / n1) <= 0.2247 and bound <= 0.3
        rows.append(
            dict(
                rep=0,
                n=n,
                d=d,
                xi=float(xi),
                n1=n1,
                n2=n2,
                mean_radius=float(mean),
                q95=float(q95),
                algebraic_upper=float(bound),
                upper_applicable=bool(valid),
            )
        )
    return rows


FUNCTIONS = {"E2A": e2a, "E3A": e3a, "E5": e5}
