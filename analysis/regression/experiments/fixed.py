import os

for variable in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[variable] = "1"

import argparse
import hashlib
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent
SEED = 20261213
NAMES = ["Frozen", "Affine", "Add", "Target"]
SIZES = {
    "bike": [400, 1000, 2000, 4000],
    "concrete": [42, 84, 168],
    "recipe": [84],
    "seoul": [120, 300, 600, 1200],
    "wine": [240, 600, 1200, 2400],
}
POOLS = {}


def seed(task, model, repeat, stage):
    sequence = np.random.SeedSequence([SEED, list(SIZES).index(task), model, repeat, stage])
    return int(sequence.generate_state(1)[0])


def checked(path, digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
    return path


def load(root, task):
    if task == "wine":
        red = checked(
            root / "wine/winequality-red.csv",
            "4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e",
        )
        white = checked(
            root / "wine/winequality-white.csv",
            "76c3f809815c17c07212622f776311faeb31e87610d52c26d87d6e361b169836",
        )
        historical = pd.read_csv(red, sep=";")
        frame = pd.concat([historical, pd.read_csv(white, sep=";")], ignore_index=True)
        labels = frame.pop("quality").to_numpy(float)
        return (
            frame.to_numpy(float),
            labels,
            np.arange(len(historical)),
            np.arange(len(historical), len(frame)),
            None,
        )
    if task == "seoul":
        path = checked(
            root / "seoul/SeoulBikeData.csv",
            "373339b71a8935d69e9af0abf26a70744632119862eeb3919efb389a7b749c60",
        )
        frame = pd.read_csv(path, encoding="latin1")
        labels = frame.pop("Rented Bike Count").to_numpy(float)
        date = pd.to_datetime(frame.pop("Date"), format="%d/%m/%Y")
        frame["day"], frame["month"], frame["year"] = date.dt.day, date.dt.month, date.dt.year
        for column, levels in [
            ("Seasons", ["Winter", "Spring", "Summer", "Autumn"]),
            ("Holiday", ["No Holiday", "Holiday"]),
            ("Functioning Day", ["Yes", "No"]),
        ]:
            values = frame.pop(column)
            for level in levels:
                frame[column + "_" + level] = (values == level).astype(float)
        return (
            frame.to_numpy(float),
            labels,
            np.flatnonzero(date.dt.month.isin([12, 1, 2])),
            np.flatnonzero(date.dt.month.isin([6, 7, 8])),
            None,
        )
    if task == "bike":
        path = checked(
            root / "bike/hour.csv",
            "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f",
        )
        frame = pd.read_csv(path)
        columns = "season yr mnth hr holiday weekday workingday weathersit temp atemp hum windspeed".split()
        features = frame[columns].to_numpy(float)
        labels = frame.cnt.to_numpy(float)
        return features, labels, np.flatnonzero(frame.yr == 0), np.flatnonzero(frame.yr == 1), None
    path = checked(
        root / "concrete/Concrete_Data.xls",
        "710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4",
    )
    values = pd.read_excel(path).to_numpy(float)
    features, labels = values[:, :-1], values[:, -1]
    historical, targets = (
        np.flatnonzero(features[:, -1] <= 28),
        np.flatnonzero(features[:, -1] > 28),
    )
    groups = np.unique(features[:, :-1], axis=0, return_inverse=True)[1].ravel()
    if task == "recipe":
        historical = historical[~np.isin(groups[historical], groups[targets])]
        assert len(historical) == 334 and len(np.unique(groups[targets])) == 140
        assert not np.intersect1d(groups[historical], groups[targets]).size
    return features, labels, historical, targets, groups[targets]


def freeze(job):
    task, model = job
    features, labels, historical, targets, groups = POOLS[task]
    size = {"bike": 3000, "concrete": 600, "recipe": 334, "seoul": 1500, "wine": 1200}[task]
    indices = np.random.default_rng(seed(task, model, 0, 1)).choice(historical, size, replace=False)
    forest = RandomForestRegressor(
        n_estimators=256, min_samples_leaf=2, n_jobs=1, random_state=seed(task, model, 0, 2)
    )
    forest.fit(features[indices], labels[indices])
    return job, forest.predict(features[targets])


def estimates(train, labels, frozen, future, original, state):
    design = np.column_stack((np.ones(len(frozen)), frozen))
    offset, slope = np.linalg.lstsq(design, labels, rcond=None)[0]

    def predict(outcome):
        forest = RandomForestRegressor(
            n_estimators=96, min_samples_leaf=2, max_features=1.0, n_jobs=1, random_state=state
        )
        return forest.fit(train, outcome).predict(future)

    return np.column_stack(
        (original, offset + slope * original, original + predict(labels - frozen), predict(labels))
    )


def choose(train, labels, frozen, task, repeat):
    splitter = KFold(n_splits=3, shuffle=True, random_state=seed(task, 0, repeat, 4))
    errors = np.empty((len(labels), len(NAMES)))
    for fold, (inside, outside) in enumerate(splitter.split(train)):
        predictions = estimates(
            train[inside],
            labels[inside],
            frozen[inside],
            train[outside],
            frozen[outside],
            seed(task, 0, repeat, 5 + fold),
        )
        errors[outside] = abs(labels[outside, None] - predictions)
    scores = np.sort(errors, axis=0)[(9 * len(labels) + 9) // 10 - 1]
    return int(np.argmin(scores)), scores


def radius(scores):
    rank = (9 * (len(scores) + 1) + 9) // 10
    assert 1 <= rank <= len(scores)
    return np.sort(scores, axis=0)[rank - 1]


def evaluate(job):
    task, model, repeat = job
    features, labels, groups, bases = READY[task]
    frozen = bases[model]
    rng = np.random.default_rng(seed(task, 0, repeat, 3))
    if task == "recipe":
        order = np.array(
            [
                rng.choice(np.flatnonzero(groups == group))
                for group in rng.permutation(np.unique(groups))
            ]
        )
        assert len(np.unique(groups[order])) == len(order) == 140
    else:
        order = rng.permutation(len(labels))
    half = max(SIZES[task]) // 2
    test = order[2 * half :]
    rows = []
    for size in SIZES[task]:
        fit = order[: size // 2]
        cal = order[half : half + size // 2]
        assert len(np.unique(np.r_[fit, cal, test])) == size + len(test)
        choice, scores = choose(features[fit], labels[fit], frozen[fit], task, repeat)
        future = np.r_[cal, test]
        predictions = estimates(
            features[fit],
            labels[fit],
            frozen[fit],
            features[future],
            frozen[future],
            seed(task, 0, repeat, 8),
        )
        widths = radius(abs(labels[cal, None] - predictions[: len(cal)]))
        coverage = np.mean(abs(labels[test, None] - predictions[len(cal) :]) <= widths, axis=0)
        row = dict(
            task=task,
            model=model,
            repeat=repeat,
            size=size,
            selected=NAMES[choice],
            ntest=len(test),
        )
        for index, method in enumerate(NAMES):
            row["score_" + method] = scores[index]
            row["length_" + method] = 2 * widths[index]
            row["cov_" + method] = coverage[index]
        row.update(length_Select=2 * widths[choice], cov_Select=coverage[choice])
        all_labels = np.r_[fit, cal]
        residuals = np.sort(labels[all_labels] - frozen[all_labels])
        vanilla = radius(abs(residuals))
        edge = (size + 1) // 20
        lower, upper = residuals[edge - 1], residuals[-edge]
        error = labels[test] - frozen[test]
        row.update(
            length_Vanilla=2 * vanilla,
            cov_Vanilla=np.mean(abs(error) <= vanilla),
            length_Global=upper - lower,
            cov_Global=np.mean((lower <= error) & (error <= upper)),
        )
        rows.append(row)
    return rows


def run(args):
    global READY
    started = time.time()
    for task in SIZES:
        POOLS[task] = load(args.data, task)
    models = [
        (task, model)
        for task in SIZES
        for model in range(1, (1 if task == "recipe" else args.models) + 1)
    ]
    context = mp.get_context("fork")
    with context.Pool(min(len(models), args.jobs)) as workers:
        predictions = dict(workers.map(freeze, models))
    READY = {}
    for task, (features, labels, historical, targets, groups) in POOLS.items():
        bases = {model: value for (name, model), value in predictions.items() if name == task}
        READY[task] = features[targets], labels[targets], groups, bases
    jobs = [
        (task, model, repeat)
        for task, model in models
        for repeat in range(args.recipe_repeats if task == "recipe" else args.repeats)
    ]
    np.random.default_rng(SEED).shuffle(jobs)
    print("Frozen:", len(models), "models; target splits:", len(jobs), flush=True)
    rows = []
    with context.Pool(min(args.jobs, len(jobs))) as workers:
        for count, result in enumerate(workers.imap_unordered(evaluate, jobs), 1):
            rows.extend(result)
            if count % 100 == 0 or count == len(jobs):
                print(count, len(jobs), round(time.time() - started, 1), "seconds", flush=True)
    frame = pd.DataFrame(rows).sort_values(["task", "model", "repeat", "size"])
    assert not frame.duplicated(["task", "model", "repeat", "size"]).any()
    assert (frame.groupby(["task", "size", "repeat"]).length_Target.nunique() == 1).all()
    frame.to_csv(args.output, index=False, compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--models", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=60)
    parser.add_argument("--recipe-repeats", type=int, default=200)
    parser.add_argument("--output", type=Path, default=ROOT / "new_fixed.csv.gz")
    args = parser.parse_args()
    if not __debug__ or min(args.jobs, args.repeats, args.recipe_repeats, args.models) < 1:
        parser.error("Enable assertions and use positive job and study counts.")
    if args.output.exists():
        parser.error("Choose a new output file.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run(args)
