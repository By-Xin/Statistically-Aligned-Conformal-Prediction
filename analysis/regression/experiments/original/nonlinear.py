"""Joint input construction and separate tuning of ACP and Target learners."""

import numpy as np
from common import Q, rng_for, radius, groups, test_metrics, add_metrics, wins
from models import fit_krr_multi, fit_rf


def tasks(profile):
    pilot = profile == "pilot"
    out = []

    def add(experiment, total, batch, **cfg):
        for start in range(0, total, batch):
            out.append(
                dict(experiment=experiment, start=start, stop=min(total, start + batch), **cfg)
            )

    for learner in ["KRR", "RF"]:
        ngrid = [50] if pilot else [50, 100, 200, 500, 1000, 2000]
        for n1 in ngrid:
            for tau in [0.0, 3.0] if pilot else [0.0, 0.5, 3.0]:
                add(
                    "E4C",
                    1 if pilot else (200 if learner == "KRR" else 100),
                    1,
                    n1=n1,
                    n2=2000,
                    n_test=4000,
                    tau=tau,
                    learner=learner,
                )
    return out


def target_function(x):
    return 2 * np.sin(x[:, 0]) + x[:, 1] ** 2 - 1 + 0.5 * x[:, 2]


def disturbance(x):
    return (np.sin(3 * x[:, 0]) + x[:, 1] * x[:, 3]) / np.sqrt(1 + (1 - np.exp(-18)) / 2)


def controlled_fits(x, y, source, xt, st, n1, learner, seed):
    """Returns cal/test predictions; source is an independent fixed function."""
    if learner == "KRR":
        add, target = fit_krr_multi(x[:n1], np.column_stack((y[:n1] - source[:n1], y[:n1])), seed)
        comp = fit_krr_multi(np.column_stack((x[:n1], source[:n1])), y[:n1], seed)[0]
        out = {
            "Add": (source[n1:] + add.predict(x[n1:]), st + add.predict(xt)),
            "Target": (target.predict(x[n1:]), target.predict(xt)),
            "Comp": (
                comp.predict(np.column_stack((x[n1:], source[n1:]))),
                comp.predict(np.column_stack((xt, st))),
            ),
        }
        info = {
            "lambda_add": add.lam,
            "lambda_target": target.lam,
            "lambda_comp": comp.lam,
            "gamma_add": add.gamma,
            "gamma_target": target.gamma,
            "gamma_comp": comp.gamma,
            "implementation": add.impl,
        }
    else:
        add = fit_rf(x[:n1], y[:n1] - source[:n1], seed)
        target = fit_rf(x[:n1], y[:n1], seed)
        comp = fit_rf(np.column_stack((x[:n1], source[:n1])), y[:n1], seed)
        out = {
            "Add": (source[n1:] + add.predict(x[n1:]), st + add.predict(xt)),
            "Target": (target.predict(x[n1:]), target.predict(xt)),
            "Comp": (
                comp.predict(np.column_stack((x[n1:], source[n1:]))),
                comp.predict(np.column_stack((xt, st))),
            ),
        }
        info = {
            "implementation": "RF",
            "leaf_add": add.min_samples_leaf,
            "leaf_target": target.min_samples_leaf,
            "leaf_comp": comp.min_samples_leaf,
        }
    return out, info


def e4c(t):
    rows = []
    n1, n2 = t["n1"], t["n2"]
    n = n1 + n2
    for rep in range(t["start"], t["stop"]):
        rng = rng_for("E4C", rep, n1, t["tau"])
        x = rng.normal(size=(n, 5))
        xt = rng.normal(size=(t["n_test"], 5))
        f = target_function(x)
        ft = target_function(xt)
        source = f + t["tau"] * disturbance(x)
        st = ft + t["tau"] * disturbance(xt)
        y = f + rng.normal(size=n)
        yt = ft + rng.normal(size=len(xt))
        ids = groups(xt)
        pred, info = controlled_fits(x, y, source, xt, st, n1, t["learner"], rep + 1123)
        row = dict(rep=rep, n1=n1, n2=n2, tau=t["tau"], learner=t["learner"], **info)
        for name, (cal, test) in pred.items():
            q = radius(np.abs(y[n1:] - cal))
            add_metrics(row, name, test_metrics(yt, test, q, ids))
            row["risk_" + name] = float(np.mean((ft - test) ** 2))
        add_metrics(row, "Vanilla", test_metrics(yt, st, radius(np.abs(y - source)), ids))
        add_metrics(row, "Oracle", test_metrics(yt, ft, Q, ids))
        for name in ["Add", "Comp"]:
            row["win_" + name + "_Target"], row["tie_" + name + "_Target"] = wins(
                row["q_" + name], row["q_Target"]
            )
        rows.append(row)
    return rows


FUNCTIONS = {"E4C": e4c}
