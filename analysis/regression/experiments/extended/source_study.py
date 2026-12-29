import os
import gzip
import json
import warnings
from pathlib import Path
from time import process_time

for variable in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
]:
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parent
from setup_run import PROTOCOLS, subset, target_pool, np
from common import rng_for, radius, equal_tail
from realdata import load, indices
from models import fit_rf
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
import boosted

RAW = ROOT / "source_runs"


def fit_center(features, response, learner, seed, timing):
    start = process_time()
    if learner == "RF":
        model = fit_rf(features, response, seed)
    else:
        model = GridSearchCV(
            make_pipeline(StandardScaler(), Ridge()),
            {"ridge__alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]},
            cv=KFold(3, shuffle=True, random_state=seed),
            scoring="neg_mean_squared_error",
            n_jobs=1,
        )
        model.fit(features, response)
    timing["fit"] = process_time() - start
    return model


def fit_source(kind, features, response, seed):
    if kind == "Linear":
        estimator = make_pipeline(StandardScaler(), LinearRegression())
    elif kind == "MLP":
        network = MLPRegressor(
            hidden_layer_sizes=(64, 32), max_iter=200, early_stopping=True, random_state=seed
        )
        estimator = TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), network), transformer=StandardScaler()
        )
    else:
        estimator = RandomForestRegressor(
            n_estimators=256, min_samples_leaf=2, random_state=seed, n_jobs=1
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return estimator.fit(features, response)


def evaluate(model, features, base, labels, test, frozen, yt, timing):
    start = process_time()
    half = radius(abs(labels - (base + model.predict(features))))
    timing["cal"] = process_time() - start
    start = process_time()
    center = frozen + model.predict(test)
    timing["predict"] = process_time() - start
    timing.update(length=2 * half, coverage=float(np.mean(abs(yt - center) <= half)))


def boost_length(features, labels, base, test, frozen, yt, fit, seed):
    residual = labels - base
    losses = []
    for train, held in KFold(min(3, fit // 9), shuffle=True, random_state=seed).split(
        features[:fit]
    ):
        order = np.r_[train, held]
        losses.append(boosted.train(features[order], residual[order], len(train), 2000, True)[2])
    rounds = int(np.argmin(np.mean(losses, axis=0)))
    center, scale, _ = boosted.train(np.vstack([features, test]), residual[:fit], fit, rounds)
    split = len(labels)
    cutoff = radius(abs(residual[fit:] - center[fit:split]) / scale[fit:split])
    widths = cutoff * scale[split:]
    return dict(
        length=float(2 * widths.mean()),
        coverage=float(np.mean(abs(yt - frozen - center[split:]) <= widths)),
        rounds=rounds,
    )


def run(task):
    dataset, rep = task
    path = RAW / f"{dataset}_{rep:03d}.json.gz"
    if path.is_file():
        return
    raw, response, metadata = load(dataset)
    protocol = PROTOCOLS[dataset]
    historical, pool, held = indices(
        response, metadata, protocol, rng_for("E7", rep, dataset, protocol)
    )
    features, labels, cache, test, reference, cached_test, digest = target_pool(dataset, rep)
    assert np.array_equal(raw[pool], features) and np.array_equal(test, raw[held])
    rows = []
    targets = {}
    for index, kind in enumerate(["Linear", "MLP", "RF"]):
        source = fit_source(kind, raw[historical], response[historical], rep + 739)
        start = process_time()
        base = source.predict(features)
        frozen = source.predict(test)
        query = process_time() - start
        if kind == "RF":
            np.testing.assert_allclose(base, cache, atol=1e-10, rtol=0)
            np.testing.assert_allclose(frozen, cached_test, atol=1e-10, rtol=0)
        for budget in [25, 50, 100]:
            selected, values, initial, xt, yt, baseline, fit, checksum = subset(
                (features, labels, base, test, reference, frozen, digest), budget
            )
            residual = values - initial
            left, right = equal_tail(residual)
            half = radius(abs(residual))
            delta = yt - baseline
            global_cp = dict(
                length=float(right - left),
                coverage=float(np.mean((delta >= left) & (delta <= right))),
            )
            vanilla = dict(length=float(2 * half), coverage=float(np.mean(abs(delta) <= half)))
            boost = boost_length(selected, values, initial, xt, baseline, yt, fit, rep + 537)
            for learner in ["Ridge", "RF"]:
                key = (learner, budget)
                if key not in targets:
                    timing = {}
                    target = fit_center(selected[:fit], values[:fit], learner, rep + 537, timing)
                    evaluate(target, selected[fit:], 0, values[fit:], xt, 0, yt, timing)
                    targets[key] = timing
                timing = {}
                correction = fit_center(selected[:fit], residual[:fit], learner, rep + 537, timing)
                evaluate(
                    correction,
                    selected[fit:],
                    initial[fit:],
                    values[fit:],
                    xt,
                    baseline,
                    yt,
                    timing,
                )
                rows.append(
                    dict(
                        dataset=dataset,
                        rep=rep,
                        budget=budget,
                        source=kind,
                        learner=learner,
                        pool=checksum,
                        nfit=fit,
                        ncal=len(values) - fit,
                        ntest=len(yt),
                        nquery=len(features) + len(xt),
                        query=query,
                        ACP=timing,
                        Target=targets[key],
                        Vanilla=vanilla,
                        Global=global_cp,
                        Boost=boost,
                    )
                )
    temporary = path.with_suffix(".tmp")
    with gzip.open(temporary, "wt") as stream:
        json.dump(rows, stream, allow_nan=False)
    temporary.replace(path)
