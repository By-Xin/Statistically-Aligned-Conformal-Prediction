"""Paired UCI designs and historical predictions for Section 6 and Appendix D."""

from functools import lru_cache
from pathlib import Path
import hashlib, os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from common import (
    rng_for,
    radius,
    equal_tail,
    shortest_interval,
    groups,
    test_metrics,
    add_metrics,
    wins,
)
from nonlinear import controlled_fits

DATA = Path(os.environ.get("UCI_ROOT", Path(__file__).resolve().parent / "data"))
CACHE = Path(__file__).resolve().parent / "source_prediction_cache"


def source_predictions(xs, ys, xc, xt, seed):
    """Reuse the identical frozen source across paired KRR and RF target fits."""
    digest = hashlib.sha256(b"RF256_minleaf2_source_v1")
    for a in [xs, ys, xc, xt]:
        digest.update(str(a.shape).encode())
        digest.update(np.ascontiguousarray(a).tobytes())
    digest.update(str(seed).encode())
    CACHE.mkdir(exist_ok=True)
    path = CACHE / (digest.hexdigest() + ".npz")
    if path.exists():
        with np.load(path) as data:
            return data["cal"], data["test"]
    model = RandomForestRegressor(n_estimators=256, min_samples_leaf=2, n_jobs=1, random_state=seed)
    model.fit(xs, ys)
    base = model.predict(xc)
    bt = model.predict(xt)
    temp = path.with_name(path.stem + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(temp, cal=base, test=bt)
    os.replace(temp, path)
    return base, bt


@lru_cache(None)
def load(name):
    if name == "wine":
        red = pd.read_csv(DATA / name / "winequality-red.csv", sep=";")
        white = pd.read_csv(DATA / name / "winequality-white.csv", sep=";")
        frame = pd.concat([red, white], ignore_index=True)
        domain = np.r_[np.zeros(len(red)), np.ones(len(white))]
        return (
            frame.drop(columns="quality").to_numpy(float),
            frame.quality.to_numpy(float),
            dict(domain=domain, columns=list(frame.columns[:-1])),
        )
    if name == "bike":
        f = pd.read_csv(DATA / name / "hour.csv")
        cols = [
            "season",
            "yr",
            "mnth",
            "hr",
            "holiday",
            "weekday",
            "workingday",
            "weathersit",
            "temp",
            "atemp",
            "hum",
            "windspeed",
        ]
        return (
            f[cols].to_numpy(float),
            f.cnt.to_numpy(float),
            dict(year=f.yr.to_numpy(), month=f.mnth.to_numpy(), columns=cols),
        )
    if name == "abalone":
        f = pd.read_csv(DATA / name / "abalone.data", header=None)
        sex = np.column_stack([(f[0].to_numpy() == k).astype(float) for k in ["M", "F", "I"]])
        x = np.column_stack((sex, f.iloc[:, 1:-1].to_numpy(float)))
        return (
            x,
            f.iloc[:, -1].to_numpy(float),
            dict(columns=["sex_M", "sex_F", "sex_I"] + [str(i) for i in range(1, 8)]),
        )
    if name == "communities":
        f = pd.read_csv(DATA / name / "communities.data", header=None, na_values="?")
        features = f.iloc[:, 5:-1].dropna(axis=1)
        return (
            features.to_numpy(float),
            f.iloc[:, -1].to_numpy(float),
            dict(columns=[str(c) for c in features.columns]),
        )
    if name == "concrete":
        f = pd.read_excel(DATA / name / "Concrete_Data.xls")
        return (
            f.iloc[:, :-1].to_numpy(float),
            f.iloc[:, -1].to_numpy(float),
            dict(age=f.iloc[:, -2].to_numpy(float), columns=list(f.columns[:-1])),
        )
    if name == "seoul":
        f = pd.read_csv(DATA / name / "SeoulBikeData.csv", encoding="latin1")
        y = f.pop("Rented Bike Count").to_numpy(float)
        date = pd.to_datetime(f.pop("Date"), format="%d/%m/%Y")
        f["day"] = date.dt.day
        f["month"] = date.dt.month
        f["year"] = date.dt.year
        # Fixed public categorical vocabulary, no outcome-dependent preprocessing.
        for col, values in [
            ("Seasons", ["Winter", "Spring", "Summer", "Autumn"]),
            ("Holiday", ["No Holiday", "Holiday"]),
            ("Functioning Day", ["Yes", "No"]),
        ]:
            v = f.pop(col)
            assert set(v.unique()) <= set(values), (col, v.unique())
            for value in values:
                f[col + "_" + value] = (v == value).astype(float)
        return f.to_numpy(float), y, dict(month=date.dt.month.to_numpy(), columns=list(f.columns))
    raise ValueError(name)


def tasks(profile):
    pilot = profile == "pilot"
    out = []
    settings = [
        (x, "random_pool") for x in ["abalone", "bike", "communities", "concrete", "seoul", "wine"]
    ]
    settings += [("wine", "red_to_white"), ("bike", "year_pool"), ("bike", "future_stress")]
    settings += [("seoul", "winter_to_summer"), ("concrete", "young_to_old")]
    if pilot:
        settings = [("wine", "red_to_white"), ("concrete", "random_pool")]
    for dataset, protocol in settings:
        for learner in ["KRR", "RF"]:
            for rep in range(1 if pilot else 200):
                out.append(
                    dict(
                        experiment="E7",
                        dataset=dataset,
                        protocol=protocol,
                        learner=learner,
                        start=rep,
                        stop=rep + 1,
                    )
                )
    return out


def indices(y, meta, protocol, rng):
    N = len(y)
    if protocol == "random_pool":
        perm = rng.permutation(N)
        s = int(0.3 * N)
        c = int(0.4 * N)
        return perm[:s], perm[s : s + c], perm[s + c :]
    if protocol == "red_to_white":
        src = np.flatnonzero(meta["domain"] == 0)
        target = rng.permutation(np.flatnonzero(meta["domain"] == 1))
        source = rng.choice(src, min(1200, len(src)), replace=False)
        return source, target[:2400], target[2400:]
    if protocol == "winter_to_summer":
        source = rng.choice(np.flatnonzero(np.isin(meta["month"], [12, 1, 2])), 1500, replace=False)
        target = rng.permutation(np.flatnonzero(np.isin(meta["month"], [6, 7, 8])))
        return source, target[:1200], target[1200:]
    if protocol == "young_to_old":
        src = np.flatnonzero(meta["age"] <= 28)
        source = rng.choice(src, min(600, len(src)), replace=False)
        target = rng.permutation(np.flatnonzero(meta["age"] > 28))
        c = int(0.6 * len(target))
        return source, target[:c], target[c:]
    src = np.flatnonzero(meta["year"] == 0)
    source = rng.choice(src, 3000, replace=False)
    target = np.flatnonzero(meta["year"] == 1)
    if protocol == "year_pool":
        target = rng.permutation(target)
        return source, target[:4000], target[4000:]
    ali = np.flatnonzero((meta["year"] == 1) & (meta["month"] <= 3))
    rec = np.flatnonzero((meta["year"] == 1) & (meta["month"] >= 4) & (meta["month"] <= 6))
    test = np.flatnonzero((meta["year"] == 1) & (meta["month"] >= 7))
    return (
        source,
        np.r_[rng.choice(ali, 1000, False), rng.choice(rec, 1000, False)],
        rng.choice(test, 2000, False),
    )


def run(t):
    x, y, meta = load(t["dataset"])
    rows = []
    assert np.isfinite(x).all() and np.isfinite(y).all()
    for rep in range(t["start"], t["stop"]):
        rng = rng_for("E7", rep, t["dataset"], t["protocol"])
        source, cal, test = indices(y, meta, t["protocol"], rng)
        assert not (set(source) & set(cal) or set(source) & set(test) or set(cal) & set(test))
        n1 = len(cal) // 2
        xc = x[cal]
        yc = y[cal]
        xt = x[test]
        yt = y[test]
        base, bt = source_predictions(x[source], y[source], xc, xt, rep + 739)
        res = yc - base
        ids = groups(xt)
        preds, info = controlled_fits(xc, yc, base, xt, bt, n1, t["learner"], rep + 537)
        row = dict(
            rep=rep,
            dataset=t["dataset"],
            protocol=t["protocol"],
            learner=t["learner"],
            n_total=len(y),
            d=x.shape[1],
            n_src=len(source),
            n1=n1,
            n2=len(cal) - n1,
            n_test=len(test),
            source="RF256",
            coverage_guarantee="empirical_only_future_shift"
            if t["protocol"] == "future_stress"
            else "random_target_pool",
            **info,
        )
        add_metrics(row, "Vanilla", test_metrics(yt, bt, radius(np.abs(res)), ids))
        add_metrics(row, "VanillaSplit", test_metrics(yt, bt, radius(np.abs(res[n1:])), ids))
        for name, center in [
            ("GlobalShift", float(res[:n1].mean())),
            ("GlobalMedian", float(np.median(res[:n1]))),
        ]:
            add_metrics(
                row, name, test_metrics(yt, bt + center, radius(np.abs(res[n1:] - center)), ids)
            )
        for name, interval in [
            ("GlobalEqualTail", equal_tail(res)),
            ("GlobalShortest", shortest_interval(res)),
        ]:
            lo, hi = interval
            add_metrics(row, name, test_metrics(yt, bt + (lo + hi) / 2, (hi - lo) / 2, ids))
        for name, (pred, testpred) in preds.items():
            add_metrics(row, name, test_metrics(yt, testpred, radius(np.abs(yc[n1:] - pred)), ids))
            row["mse_" + name] = float(np.mean((yt - testpred) ** 2))
        row["learned_correction_mean"] = float((preds["Add"][1] - bt).mean())
        row["learned_correction_variance"] = float((preds["Add"][1] - bt).var())
        for name in ["Add", "Comp"]:
            row["win_" + name + "_Target"], row["tie_" + name + "_Target"] = wins(
                row["q_" + name], row["q_Target"]
            )
        rows.append(row)
    return rows


if __name__ == "__main__":
    import json

    info = []
    for dataset in ["abalone", "bike", "communities", "concrete", "seoul", "wine"]:
        x, y, meta = load(dataset)
        assert np.isfinite(x).all() and np.isfinite(y).all()
        info.append(
            dict(
                dataset=dataset,
                n=len(y),
                d=x.shape[1],
                target_min=float(y.min()),
                target_max=float(y.max()),
                columns=meta["columns"],
            )
        )
    (DATA / "processed_manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
