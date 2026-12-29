"""Generate the two follow-up analyses in Appendix C.2, separately from the initial sweep."""

import os
from pathlib import Path
from argparse import ArgumentParser
from multiprocessing import get_context

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
from bounds import k as rank


def radius(residuals):
    order = rank(residuals.shape[1]) - 1
    return np.partition(np.abs(residuals), order, axis=1)[:, order]


def simulate(task):
    size, amplitude, batch = task
    generator = np.random.default_rng([2026121307, size, batch])
    fit = size // 2
    draws = []
    for start in range(0, 500, 20):
        features = generator.normal(size=(20, size, 5))
        noise = generator.normal(size=(20, size))
        response = noise + amplitude * features[:, :, 0]
        design = features[:, :fit]
        transpose = design.transpose(0, 2, 1)
        estimate = np.linalg.solve(transpose @ design, transpose @ response[:, :fit, None])
        scores = response[:, fit:] - (features[:, fit:] @ estimate)[:, :, 0]
        draws.append(np.column_stack([radius(scores), radius(response)]))
    return np.concatenate(draws)


def batch_results(task):
    batch, amplitudes = task
    generator = np.random.default_rng([2026121308, batch])
    features = generator.normal(size=(500, 400, 5))
    noise = generator.normal(size=(500, 400))
    design = features[:, :200]
    transpose = design.transpose(0, 2, 1)
    estimate = np.linalg.solve(transpose @ design, transpose @ noise[:, :200, None])
    acp = radius(noise[:, 200:] - (features[:, 200:] @ estimate)[:, :, 0])
    return np.column_stack(
        [acp] + [radius(noise + amplitude * features[:, :, 0]) for amplitude in amplitudes]
    )


def statistics(acp, vanilla):
    ratio = acp.mean(axis=0) / vanilla.mean(axis=0)
    margin = (
        1.96
        * np.std(acp - ratio * vanilla, axis=0, ddof=1)
        / (np.sqrt(len(acp)) * vanilla.mean(axis=0))
    )
    return np.stack((ratio, ratio - margin, ratio + margin, (acp < vanilla).mean(axis=0)), axis=-1)


def generate(jobs, output):
    output.mkdir(parents=True, exist_ok=False)
    # These are the three discrepancies identified in the initial sweep.
    settings = [(200, 0.2610157215682536), (400, 0.1778279410038923), (12800, 0.0316227766016837)]
    amplitudes = np.r_[0.0, np.geomspace(0.01, 1.0, 25)]
    cols = ["ratio", "lo", "hi", "paired_win"]
    rows = []
    with get_context("spawn").Pool(jobs) as pool:
        for n, a in settings:
            runs = np.concatenate(pool.map(simulate, [(n, a, i) for i in range(200)], chunksize=1))
            assert runs.shape == (100000, 2)
            np.save(output / f"boundary_{n}.npy", runs)
            rows.append([n, a, *statistics(runs[:, 0], runs[:, 1])])
        pd.DataFrame(rows, columns=["n", "amplitude", *cols]).to_csv(
            output / "boundary.csv", index=False
        )
        runs = np.concatenate(
            pool.map(batch_results, [(i, amplitudes) for i in range(200)], chunksize=1)
        )
        assert runs.shape == (100000, 27)
        np.save(output / "sweep_400.npy", runs)
        frame = pd.DataFrame(statistics(runs[:, :1], runs[:, 1:]), columns=cols)
        frame.insert(0, "amplitude", amplitudes)
        frame.to_csv(output / "sweep_400.csv", index=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or args.jobs < 1:
        parser.error("Enable assertions and request at least one process.")
    generate(args.jobs, args.output)
