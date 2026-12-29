"""Optional raw-data and simulation runs for the supplementary experiments."""

from pathlib import Path
import argparse
import os
import sys
import gzip
import json
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "extended"), str(HERE / "original")]
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import pandas as pd
import realdata
from setup_run import PROTOCOLS


def worker(spec):
    study, dataset, rep, path = spec
    if study == "hetero":
        from hetero import hetero

        return hetero(rep)
    if study == "boost":
        import boosted

        budgets = [25, 50, 100] if dataset == "concrete" else [10, 25, 50, 100]
        records = []
        for cap in (500, 2000):
            boosted.ROUNDS = cap
            records.extend(
                dict(cap=cap, **item) for item in boosted.evaluate(dataset, rep, budgets)
            )
        return records
    if study == "sources":
        import source_study

        source_study.RAW = path
        source_study.run((dataset, rep))
        with gzip.open(path / f"{dataset}_{rep:03d}.json.gz", "rt") as f:
            return pd.json_normalize(json.load(f)).to_dict("records")
    if study == "frequency":
        import frequency

        frequency.source_cache(rep, path)
        records = []
        for method in ["KRR", "RF"] if rep < 100 else ["KRR"]:
            for n in (50, 200, 800):
                for k in (1, 4, 12):
                    for mode in ("analytic", "learned"):
                        file = frequency.nonlinear_task(rep, n, k, mode, method, path)
                        records.extend(json.loads(Path(file).read_text()))
        return records
    raise ValueError(study)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "study", choices=["population", "hetero", "boost", "sources", "frequency", "controls"]
    )
    parser.add_argument("--limit", type=int, help="Repetitions per setting for a shorter run")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True, help="New directory for raw output")
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or args.jobs < 1 or not __debug__:
        parser.error("Use positive counts and enable Python assertions.")
    if args.study in ["hetero", "boost", "sources"]:
        if not (HERE / "extended/length_boost.so").exists():
            parser.error("Compile extended/length_boost.cpp first (see README).")
        from boosted import verify

        verify()
    if args.study in ["controls", "boost", "sources"] and not realdata.DATA.is_dir():
        parser.error("Set UCI_ROOT to the prepared input directory.")
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    repeats = 1000 if args.study == "hetero" else 200
    count = min(repeats, args.limit or repeats)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        if args.study == "population":
            from population import e1_pop

            groups = [
                e1_pop(dict(noise=law, h="constant")) for law in ["normal", "gamma4", "laplace"]
            ]
        elif args.study == "controls":
            jobs = [
                x
                for x in realdata.tasks("full")
                if x["protocol"] in ("random_pool", "future_stress") and x["start"] < count
            ]
            groups = pool.map(realdata.run, jobs)
        else:
            names = list(PROTOCOLS) if args.study in ("boost", "sources") else [None]
            groups = pool.map(
                worker, [(args.study, key, i, dest) for i in range(count) for key in names]
            )
        data = pd.DataFrame([row for group in groups for row in group])
    data.to_csv(dest / "draws.csv.gz", index=False)
    if args.study == "hetero":
        keys = ["length", "cov", "low", "high"]
        actual = data.groupby(["contrast", "method"])[keys].mean()
        print(actual.round(7))
        summary = actual.copy()
        for col in keys:
            margin = 1.96 * data.groupby(["contrast", "method"])[col].sem()
            summary[col + "_lo"] = actual[col] - margin
            summary[col + "_hi"] = actual[col] + margin
        summary.to_csv(dest / "hetero.csv")
    print("Wrote", len(data), "rows to", dest)


if __name__ == "__main__":
    main()
