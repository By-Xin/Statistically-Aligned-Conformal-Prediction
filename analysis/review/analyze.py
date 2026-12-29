import multiprocessing as mp
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh

seeds = [17, 29, 43]
budgets = [40, 100, 200, 400, 800, 1600]
if Path.cwd().name.endswith("2"):
    budgets = [400]
repeats = 400
labels = np.load("labels.npy")
features = np.load("mini.npy").astype(float)
kernel = features @ features.T
scores = np.column_stack([np.load(f"qwen_{seed}.npy") @ np.load("anchors.npy") for seed in seeds])
assert len(labels) >= max(budgets) + 500 and np.isfinite(scores).all()
bounded = True
stars = Path.cwd().name.rstrip("2") == "yelp"
blackbox = np.column_stack([scores, np.random.default_rng(192).permutation(scores)])
methods = ["Vanilla", "Global", "Target", "Affine", "Additive", "Composite"]


def fit(train, query):
    gram = kernel[np.ix_(train, train)]
    cross = kernel[np.ix_(query, train)]
    center = gram.mean(0)
    gram = gram - center - center[:, None] + center.mean()
    cross = cross - center - cross.mean(1, keepdims=True) + center.mean()
    values = np.column_stack([labels[train], blackbox[train]])
    means = values.mean(0)
    values -= means
    eig, basis = eigh(gram, driver="evd")
    projected = basis.T @ values
    squares = basis**2
    candidates, losses = [], []
    for penalty in [0.01, 0.1, 1.0, 10.0, 100.0]:
        inverse = 1 / (eig + penalty)
        weights = basis @ (inverse[:, None] * projected)
        diagonal = (squares @ inverse - 1 / (penalty * len(train)))[:, None]
        target, source = weights[:, :1], weights[:, 1:]
        norm = (values[:, 1:] * source).sum(0).clip(min=1e-12)
        slope = (values[:, 1:] * target).sum(0) / norm
        errors = np.column_stack(
            [
                target / diagonal,
                (target - source) / diagonal,
                (target - source * slope) / (diagonal - source**2 / norm),
            ]
        )
        losses.append((errors**2).mean(0))
        candidates.append((weights, slope))
    best = np.argmin(losses, axis=0)
    count = blackbox.shape[1]
    selected = []
    offsets = []
    for column, choice in enumerate(best):
        weights, slope = candidates[choice]
        if column == 0:
            selected.append(weights[:, 0])
            offsets.append(np.full(len(query), means[0]))
        else:
            index = (column - 1) % count
            scale = 1 if column <= count else slope[index]
            selected.append(weights[:, 0] - scale * weights[:, index + 1])
            offsets.append(means[0] + scale * (blackbox[query, index] - means[index + 1]))
    pred = cross @ np.column_stack(selected) + np.column_stack(offsets)
    slope = values[:, 0] @ values[:, 1:] / (values[:, 1:] ** 2).sum(0).clip(min=1e-12)
    affine = means[0] + slope * (blackbox[query] - means[1:])
    return (
        np.broadcast_to(pred[:, :1], affine.shape),
        affine,
        pred[:, 1 : count + 1],
        pred[:, count + 1 :],
    )


def evaluate(run):
    order = np.random.default_rng(20261214 + run).permutation(len(labels))
    test = order[-500:]
    truth = labels[test, None]
    rows = []
    for size in budgets:
        half = size // 2
        train, cal = order[:half], order[half:size]
        query = np.r_[cal, test]
        residual = labels[order[:size], None] - blackbox[order[:size]]

        def symmetric(errors, center):
            rank = (9 * (len(errors) + 1) + 9) // 10
            radius = np.partition(abs(errors), rank - 1, axis=0)[rank - 1]
            return center, -radius, radius

        tail = (size + 1) // 20
        sorted_res = np.sort(residual, axis=0)
        intervals = [
            symmetric(residual, blackbox[test]),
            (blackbox[test], sorted_res[tail - 1], sorted_res[-tail]),
        ]
        for prediction in fit(train, query):
            intervals.append(symmetric(labels[cal, None] - prediction[:half], prediction[half:]))
        for center, low, high in intervals:
            coverage = ((truth - center >= low) & (truth - center <= high)).mean(0)
            clipped = (
                (np.clip(center + high, 0, 1) - np.clip(center + low, 0, 1)).mean(0)
                if bounded
                else high - low
            )
            cardinality = np.zeros_like(coverage)
            if stars:
                for value in np.linspace(0, 1, 5):
                    cardinality += ((value - center >= low) & (value - center <= high)).mean(0)
            rows.append(np.stack([high - low, coverage, clipped, cardinality], axis=-1))
    return np.array(rows).reshape(len(budgets), len(methods), 2, 3, 4)


if __name__ == "__main__":
    with mp.Pool(int(os.getenv("WORKERS", "4"))) as pool:
        runs = np.array(pool.map(evaluate, range(repeats), chunksize=2))
    assert np.isfinite(runs).all()
    np.save("runs.npy", runs)
    summary = []
    for scenario, name in enumerate(["ICL", "Shuffled"]):
        for position, size in enumerate(budgets):
            raw = runs[:, position, :, scenario]
            pooled = raw.mean(axis=2)
            for index, method in enumerate(methods):
                width, coverage, clipped, cardinality = pooled[:, index].T
                row = dict(
                    scenario=name,
                    n=size,
                    method=method,
                    width=width.mean(),
                    coverage=coverage.mean(),
                    clipped=clipped.mean(),
                    coverage_mc95=1.96 * coverage.std(ddof=1) / np.sqrt(repeats),
                    joint=(raw[:, index, :, 0] < raw[:, :3, :, 0].min(1)).mean(),
                )
                joint = (raw[:, index, :, 0] < raw[:, :3, :, 0].min(1)).mean(1)
                row["joint_mc95"] = 1.96 * joint.std(ddof=1) / np.sqrt(repeats)
                if stars:
                    row["star_count"] = cardinality.mean()
                for base, key in enumerate(methods[:3]):
                    reference = pooled[:, base, 0]
                    ratio = width.mean() / reference.mean()
                    margin = (
                        1.96
                        * (width - ratio * reference).std(ddof=1)
                        / np.sqrt(repeats)
                        / reference.mean()
                    )
                    row[key + "_ratio"] = ratio
                    row[key + "_lo"], row[key + "_hi"] = ratio - margin, ratio + margin
                    row[key + "_win"] = (raw[:, index, :, 0] < raw[:, base, :, 0]).mean()
                    for prompt, seed in enumerate(seeds):
                        row[f"{key}_{seed}"] = (
                            raw[:, index, prompt, 0].mean() / raw[:, base, prompt, 0].mean()
                        )
                summary.append(row)
    pd.DataFrame(summary).to_csv("summary.csv", index=False)
