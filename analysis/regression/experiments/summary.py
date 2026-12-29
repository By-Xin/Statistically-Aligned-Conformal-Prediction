from pathlib import Path

import numpy as np
import pandas as pd

import argparse


def table(name, rows):
    text = "\\\\\n".join(" & ".join(map(str, row)) for row in rows)
    (TABLES / (name + ".tex")).write_text(text + "\n")


METHODS = ["Frozen", "Affine", "Add", "Target"]
TASKS = {
    "bike": "Bike",
    "concrete": "Concrete",
    "recipe": "Disjoint",
    "seoul": "Seoul",
    "wine": "Wine",
}


def interval(values, digits=3):
    mean = values.mean()
    half = 1.96 * values.sem()
    return f"{mean:.{digits}f} [{mean - half:.{digits}f}, {mean + half:.{digits}f}]"


def summarize():
    frame = pd.read_csv(ROOT / "fixed.csv.gz")
    assert len(frame) == 7400 and not frame.duplicated(["task", "model", "repeat", "size"]).any()
    assert frame.groupby(["task", "size", "repeat"]).length_Target.nunique().max() == 1
    scores = frame[["score_" + key for key in METHODS]].to_numpy()
    chosen = np.argmin(scores, axis=1)
    assert (frame.selected == np.array(METHODS)[chosen]).all()
    for field in ["length_", "cov_"]:
        values = frame[[field + key for key in METHODS]].to_numpy()
        assert np.array_equal(values[np.arange(len(values)), chosen], frame[field + "Select"])
    frame["diff"] = frame.length_Add - frame.length_Target
    frame["win"] = (frame["diff"] < 0).astype(float)
    frame["joint"] = (
        frame.length_Add < frame[["length_Target", "length_Global", "length_Vanilla"]].min(axis=1)
    ).astype(float)
    frame["loss"] = frame.length_Select - frame.length_Add
    frame["adv_affine"] = frame.length_Add - frame.length_Affine
    models = (
        frame.groupby(["task", "size", "model"])
        .agg(
            diff=("diff", "mean"),
            se=("diff", "sem"),
            win=("win", "mean"),
            joint=("joint", "mean"),
            cov=("cov_Add", "mean"),
            add=("length_Add", "mean"),
            target=("length_Target", "mean"),
            affine_gap=("adv_affine", "mean"),
            n=("repeat", "size"),
        )
        .reset_index()
    )
    models.to_csv(ROOT / "fixed_models.csv", index=False)
    details, blocks, summary, rivals, spreads, coverage = [], [], [], [], [], []
    for (task, size), group in frame.groupby(["task", "size"]):
        names = [TASKS[task], size]
        small = models[(models.task == task) & (models["size"] == size)]
        assert len(group) == (200 if task == "recipe" else 480)
        assert len(small) == (1 if task == "recipe" else 8)
        batch = group.groupby("repeat").mean(numeric_only=True)
        rates = group.selected.value_counts().reindex(METHODS, fill_value=0)
        means = batch.mean()
        lengths = [means["length_" + key] for key in METHODS]
        cost = 100 * (means.length_Select / min(lengths) - 1)
        best = METHODS[np.argmin(lengths)]
        record = dict(
            task=task,
            size=size,
            reps=len(batch),
            best=best,
            regret=cost,
            select=means.length_Select,
            coverage=means.cov_Select,
            cov_se=batch.cov_Select.sem(),
            loss=means.loss,
            loss_se=batch.loss.sem(),
            min_diff=small["diff"].min(),
            med_diff=small["diff"].median(),
            max_diff=small["diff"].max(),
            min_win=small.win.min(),
            max_win=small.win.max(),
            n_better=(small["diff"] < 0).sum(),
        )
        for key in METHODS + ["Vanilla", "Global"]:
            record["length_" + key] = means["length_" + key]
            record["coverage_" + key] = means["cov_" + key]
            record["delta_" + key] = means.length_Select - means["length_" + key]
            if key in METHODS:
                record["count_" + key] = rates[key]
        details.append(record)
        coverage.append(
            [
                *names,
                *[
                    f"{means['cov_' + key]:.4f}"
                    for key in METHODS + ["Select", "Vanilla", "Global"]
                ],
            ]
        )
        summary.append(
            [
                *names,
                *rates.tolist(),
                interval(batch.cov_Select),
                f"{means.length_Select:.3f}",
                f"{means.length_Vanilla:.3f}",
                f"{cost:+.2f}",
            ]
        )
        rivals.append(
            [
                *names,
                *[f"{value:.3f}" for value in lengths],
                f"{means.length_Global:.3f}",
                f"{means.cov_Vanilla:.3f}",
                interval(batch.loss, 4 if task == "wine" else 3),
            ]
        )
        if task != "recipe":
            spreads.append(
                [
                    *names,
                    f"{record['min_diff']:.3f}",
                    f"{record['med_diff']:.3f}",
                    f"{record['max_diff']:.3f}",
                    f"{record['min_win']:.3f}",
                    f"{record['max_win']:.3f}",
                    record["n_better"],
                ]
            )
    for task in ["bike", "concrete", "seoul", "wine"]:
        part = models.query("task == @task")
        for model, group in part.groupby("model"):
            entries = [
                f"{row.diff:.3f} / {row.win:.3f}" for row in group.sort_values("size").itertuples()
            ]
            blocks.append([TASKS[task], model, *(["---"] * (4 - len(entries))), *entries])
    table("fixed_models", blocks)
    table("spreads", spreads)
    table("coverage_select", coverage)
    table("selection", summary)
    table("preset", rivals)
    pd.DataFrame(details).to_csv(ROOT / "selection.csv", index=False)
    print(pd.DataFrame(details).iloc[:, :16].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize a complete fixed-model study.")
    parser.add_argument("runs", type=Path)
    ROOT = parser.parse_args().runs
    TABLES = ROOT / "tables"
    TABLES.mkdir(exist_ok=True)
    summarize()
