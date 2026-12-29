import argparse
import os
import sys
from pathlib import Path

for variable in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "original"))
import common
import gaussian
import linear
import nonlinear
import realdata
import simulations

PROTOCOLS = {
    "bike": "year_pool",
    "concrete": "young_to_old",
    "wine": "red_to_white",
    "seoul": "winter_to_summer",
}


def application(dataset, repeat, data):
    realdata.DATA = data
    features, labels, meta = realdata.load(dataset)
    protocol = PROTOCOLS[dataset]
    generator = common.rng_for("E7", repeat, dataset, protocol)
    history, pool, test = realdata.indices(labels, meta, protocol, generator)
    frozen, original = realdata.source_predictions(
        features[history], labels[history], features[pool], features[test], repeat + 739
    )
    half = len(pool) // 2
    rows = []
    for budget in [25, 50, 100] if dataset == "concrete" else [10, 25, 50, 100]:
        fit = half * budget // 100
        indices = np.r_[:fit, half : half + fit]
        inputs, outcomes, base = features[pool[indices]], labels[pool[indices]], frozen[indices]
        errors = outcomes - base
        row = dict(dataset=dataset, rep=repeat, budget=budget, fit=fit)

        def measure(method, calibration, prediction):
            width = common.radius(abs(calibration))
            row["length_" + method] = 2 * width
            row["cov_" + method] = np.mean(abs(labels[test] - prediction) <= width)

        measure("Vanilla", errors, original)
        low, high = common.equal_tail(errors)
        row["length_Global"] = high - low
        row["cov_Global"] = np.mean(
            (labels[test] - original >= low) & (labels[test] - original <= high)
        )
        offset, slope = np.linalg.lstsq(
            np.column_stack([np.ones(fit), base[:fit]]), outcomes[:fit], rcond=None
        )[0]
        measure("Affine", outcomes[fit:] - (offset + slope * base[fit:]), offset + slope * original)
        for learner in ["RF", "KRR"]:
            predictions, _ = nonlinear.controlled_fits(
                inputs, outcomes, base, features[test], original, fit, learner, repeat + 537
            )
            for name, (calibration, prediction) in predictions.items():
                measure(name + learner, outcomes[fit:] - calibration, prediction)
        rows.append(row)
    return rows


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "study", choices=["real", "quality", "rotation", "lookup", "gaussian", "amplitude", "shift"]
    )
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dataset", choices=list(PROTOCOLS))
    parser.add_argument("--data", type=Path, default=realdata.DATA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or args.jobs < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Enable assertions and use positive job and repetition counts.")
    if args.study != "real" and args.dataset is not None:
        parser.error("--dataset is only supported for the real study.")
    if args.study == "real" and not args.data.is_dir():
        parser.error("Use --data or UCI_ROOT to specify the extracted UCI directory.")
    if args.output.exists():
        parser.error("Choose an unused output file.")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def count(total):
        return range(min(args.limit, total) if args.limit else total)

    if args.study == "real":
        tasks = [
            delayed(application)(name, repeat, args.data)
            for name in PROTOCOLS
            if not args.dataset or args.dataset == name
            for repeat in count(200)
        ]
    elif args.study in ["rotation", "lookup", "gaussian"]:
        function = {
            "rotation": simulations.rotation,
            "lookup": simulations.lookup,
            "gaussian": gaussian.evaluate,
        }[args.study]
        tasks = [
            delayed(function)(repeat) for repeat in count(1000 if args.study == "gaussian" else 100)
        ]
    else:
        module = nonlinear if args.study == "quality" else linear
        name = {"quality": "E4C", "amplitude": "E2A", "shift": "E3A"}[args.study]
        tasks = [
            delayed(module.FUNCTIONS[name])(
                dict(task, stop=min(task["stop"], args.limit or task["stop"]))
            )
            for task in module.tasks("full")
            if task["experiment"] == name and (not args.limit or task["start"] < args.limit)
        ]
    results = Parallel(n_jobs=args.jobs, verbose=5)(tasks)
    frame = pd.DataFrame([row for group in results for row in group])
    destination = args.output
    frame.to_csv(destination, index=False)
    print(len(frame), destination)


if __name__ == "__main__":
    run()
