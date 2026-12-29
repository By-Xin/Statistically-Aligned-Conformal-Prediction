from pathlib import Path
import argparse

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import f, norm
import bounds as certificate

parser = argparse.ArgumentParser(
    description="Generate the simulation and regression figures from a full run."
)
parser.add_argument("runs", type=Path)
ROOT = parser.parse_args().runs
(ROOT / "figures").mkdir(exist_ok=True)
(ROOT / "tables").mkdir(exist_ok=True)
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
ink, teal, orange, blue, grey = "#183752", "#007871", "#BA512A", "#3A65A0", "#61778A"
mpl.rcParams.update(
    {
        "font.family": ["DejaVu Sans"],
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "axes.titlepad": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#A7B4C0",
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "pdf.fonttype": 42,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 1.8,
    }
)


def save(figure, name):
    figure.savefig(FIGURES / (name + ".pdf"), bbox_inches="tight", pad_inches=0.05)
    plt.close(figure)


def panels(count, height=2.85):
    figure, axes = plt.subplots(1, count, figsize=(8.6, height), layout="constrained")
    for axis in axes:
        axis.grid(axis="y", color="#DFE6EA", lw=0.7)
        axis.set_axisbelow(True)
        axis.tick_params(length=2)
    return figure, axes


def table(name, rows):
    text = "\\\\\n".join(" & ".join(map(str, row)) for row in rows)
    (TABLES / (name + ".tex")).write_text(text + "\n")


def paired_ratio(numerator, denominator):
    ratio = numerator.mean() / denominator.mean()
    width = 1.96 * (numerator - ratio * denominator).sem() / denominator.mean()
    return ratio, ratio - width, ratio + width


def read_study(name, factors):
    frame = pd.read_csv(ROOT / (name + ".csv.gz"), float_precision="round_trip")
    if frame.duplicated([*factors, "rep"]).any():
        raise ValueError(f"Duplicate repetition in {name}.")
    return frame


raw = read_study("rotation", ["mse", "frac"])
raw["delta"] = raw.acp - raw.vanilla
rotation = (
    raw.groupby(["mse", "frac"])
    .agg(
        crossing=("crossing", "first"),
        theory=("theory", "first"),
        diff=("delta", "mean"),
        se=("delta", "sem"),
    )
    .reset_index()
)
rotation["diff_hi"] = rotation["diff"] + 1.96 * rotation.se
rotation.to_csv(ROOT / "rotation_summary.csv", index=False)

# Preserve every amplitude, including zero, even though the plot uses a log axis.
raw = read_study("amplitude", ["n", "a"])
rows = []
for (n, a), cell in raw.groupby(["n", "a"]):
    ratio, low, high = paired_ratio(cell.q_ACP, cell.q_Vanilla)
    rows.append(
        dict(
            n=n,
            a=a,
            ratio_of_means=ratio,
            ratio_mc_lo=low,
            ratio_mc_hi=high,
            p_shorter=cell.win_ACP_Vanilla.mean(),
            p_tie=cell.tie_ACP_Vanilla.mean(),
        )
    )
amplitude = pd.DataFrame(rows)
amplitude.to_csv(ROOT / "amplitude_summary.csv", index=False)

raw = read_study("quality", ["learner", "n1", "tau"])
rows = []
for (learner, n1, tau), cell in raw.groupby(["learner", "n1", "tau"]):
    ratio, low, high = paired_ratio(cell.q_Add, cell.q_Target)
    rows.append(
        dict(
            learner=learner, n1=n1, tau=tau, ratio_of_means=ratio, ratio_mc_lo=low, ratio_mc_hi=high
        )
    )
quality = pd.DataFrame(rows)
quality.to_csv(ROOT / "quality_summary.csv", index=False)
table(
    "quality",
    [
        [
            *key,
            *[
                f"{row.ratio_of_means:.3f} [{row.ratio_mc_lo:.3f}, {row.ratio_mc_hi:.3f}]"
                for row in part.sort_values("tau").itertuples()
            ],
        ]
        for key, part in quality.groupby(["learner", "n1"])
    ],
)

# The empirical global envelope is the shortest qualifying global interval.
raw = read_study("gaussian", ["dim", "strength", "omega2", "fit"])
raw = raw.query("dim==5 and fit==100").copy()
for method in ["target", "priv"]:
    raw["joint_" + method] = (raw.acp < raw[method]) & (raw.acp < raw.envelope)
gaussian = raw.groupby(["strength", "omega2"])[["joint_target", "joint_priv"]].mean().reset_index()
delta = 0.01
s0_squared = certificate.sigma2 + gaussian.omega2
dg, nu = certificate.dg, certificate.nu
gaussian["upper"] = (
    np.sqrt(s0_squared)
    * certificate.w(certificate.n2, 1 - delta / 2)
    * np.sqrt(1 + dg / nu * f.ppf(1 - delta, dg, nu))
)
gaussian["global_lower"] = np.sqrt(s0_squared + certificate.gamma2) * norm.ppf(
    0.95 - np.sqrt(np.log(2 / delta) / (2 * certificate.n))
)

raw = read_study("real", ["dataset", "budget"])
real = raw.groupby(["dataset", "budget"]).mean(numeric_only=True).reset_index()
rows = []
for (dataset, budget), cell in raw.groupby(["dataset", "budget"]):
    for learner in ["RF", "KRR"]:
        row = dict(
            dataset=dataset, budget=budget, learner=learner, affine=cell.length_Affine.mean()
        )
        for rival in ["Vanilla", "Global", "TargetKRR", "TargetRF", "Affine"]:
            ratio, low, high = paired_ratio(cell["length_Add" + learner], cell["length_" + rival])
            row[rival], row[rival + "_lo"], row[rival + "_hi"] = ratio, low, high
        rows.append(row)
audit = pd.DataFrame(rows)
audit.to_csv(ROOT / "paired_ratios.csv", index=False)
real.to_csv(ROOT / "real_means.csv", index=False)
selection = pd.read_csv(ROOT / "selection.csv")
models = pd.read_csv(ROOT / "fixed_models.csv")

figure, axes = panels(3, 2.62)
for axis, (mse, part) in zip(axes, rotation.groupby("mse")):
    axis.axhline(0, color=grey, ls="--", lw=1)
    crossing = part.crossing.iloc[0]
    if crossing > 0:
        axis.axvline(crossing, color=orange, linewidth=1.3, ls=":")
        axis.text(
            0.04,
            0.91,
            f"Threshold {crossing:.4f}",
            transform=axis.transAxes,
            color=orange,
            fontsize=9,
        )
    axis.plot(part.frac, part.theory, color=teal, label="Theory")
    axis.errorbar(
        part.frac,
        part["diff"],
        yerr=part.diff_hi - part["diff"],
        fmt="o",
        ms=3.5,
        capsize=1.7,
        color=ink,
        elinewidth=0.8,
        label="Simulation",
    )
    axis.set(xlim=(-0.04, 1.04), xlabel="Fraction outside the space", title=f"Total M = {mse:g}")
    axis.margins(y=0.18)
axes[0].set_ylabel("Mean radius: ACP minus Vanilla")
axes[0].legend(loc="lower right")
save(figure, "rotation")

figure, axes = panels(2, 2.85)
for size, color, marker in [(200, orange, "o"), (1600, blue, "s"), (12800, teal, "^")]:
    part = amplitude.query("n==@size and a>0")
    for axis, field in zip(axes, ["ratio_of_means", "p_shorter"]):
        axis.plot(
            part.a, part[field], marker=marker, markersize=3.5, color=color, label=f"n = {size}"
        )
        axis.set_xscale("log")
        axis.set_xticks([0.01, 0.03, 0.1, 0.3, 1], ["0.01", "0.03", "0.1", "0.3", "1"])
        axis.set_xlabel("Misalignment amplitude a")
axes[0].axhline(1, color=ink, ls="--", lw=1)
axes[0].set_title("Mean length: ACP / Vanilla")
axes[0].set_ylim(0.68, 1.055)
axes[0].legend(loc="lower left")
axes[1].axhline(0.95, color=ink, ls="--", lw=1)
axes[1].set_title("Fraction with ACP strictly shorter")
axes[1].set_ylim(0.25, 1.04)
save(figure, "amplitude")

figure, axes = panels(2, 2.7)
for axis, (learner, part) in zip(axes, quality.groupby("learner")):
    for (level, sub), color, marker in zip(
        part.groupby("tau"), [teal, blue, orange], ["o", "s", "^"]
    ):
        axis.errorbar(
            sub.n1,
            sub.ratio_of_means,
            yerr=sub.ratio_mc_hi - sub.ratio_of_means,
            fmt=marker + "-",
            ms=4,
            capsize=2,
            color=color,
            label=rf"$\tau={level:g}$",
        )
    axis.axhline(1, color=ink, lw=1, ls="--")
    axis.set_xscale("log")
    axis.set_title(learner)
    axis.set_xticks(sub.n1, sub.n1)
    axis.set(xlabel="Fitting sample size", ylim=(0.43, 2.03))
axes[0].set_ylabel("Mean length: ACP / Target")
axes[0].legend(
    ncol=3,
    loc="center left",
    columnspacing=0.8,
    handlelength=1.2,
    handletextpad=0.25,
    bbox_to_anchor=(0.02, 0.49),
)
save(figure, "quality")

bounds = (
    pd.read_csv(ROOT / "comparisons/bounds.csv")
    .query('failure==0.01 and method=="fit"')
    .set_index("strength")
)
eligible = (gaussian.strength > 0) & (gaussian.upper < gaussian.global_lower)
gaussian["fixed"] = eligible & (gaussian.upper < gaussian.strength.map(bounds.at500))
gaussian["certified"] = eligible & (gaussian.upper < gaussian.strength.map(bounds.minimum))
figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.35), layout="constrained")
for axis, field, title in zip(
    axes,
    ["joint_target", "joint_priv"],
    ["Cross-validated Target", "Target with known adjustment and prior"],
):
    pivot = gaussian.pivot(index="omega2", columns="strength", values=field)
    axis.imshow(
        pivot,
        aspect="auto",
        vmin=0,
        vmax=1,
        cmap=mpl.colors.LinearSegmentedColormap.from_list("sea", ["#F5F3E8", "#A7D9D1", "#006961"]),
    )
    axis.set_xticks(range(4), pivot.columns)
    axis.set_yticks(range(7), [f"{value:g}" for value in pivot.index])
    axis.set(xlabel="Historical signal strength s", title=title)
    for row in gaussian.itertuples():
        col = pivot.columns.get_loc(row.strength)
        idx = pivot.index.get_loc(row.omega2)
        if row.fixed:
            axis.add_patch(
                Rectangle(
                    (col - 0.47, idx - 0.445),
                    0.94,
                    0.89,
                    edgecolor="#E7AB59",
                    facecolor="none",
                    lw=1.4,
                )
            )
        axis.text(
            col,
            idx,
            f"{getattr(row, field):.3f}" + ("*" if row.certified else ""),
            color="white" if getattr(row, field) > 0.65 else ink,
            va="center",
            ha="center",
            fontsize=9,
        )
axes[0].set_ylabel("Omitted component ω²")
save(figure, "joint")

figure, axes = panels(2, 2.94)
for axis, learner in zip(axes, ["KRR", "RF"]):
    axis.axhline(1, color=ink, ls="--", lw=1)
    for (dataset, part), color, marker in zip(
        audit.query("learner==@learner").groupby("dataset"),
        [teal, blue, orange, grey],
        ["o", "s", "^", "D"],
    ):
        key = "Target" + learner
        axis.errorbar(
            part.budget,
            part[key],
            yerr=part[key + "_hi"] - part[key],
            fmt=marker + "-",
            color=color,
            ms=4,
            label=dataset.title(),
            capsize=2,
        )
    axis.set_xticks([10, 25, 50, 100])
    axis.set(xlabel="Target budget (%)", title=learner, ylim=(0.45, 1.085))
axes[0].set_ylabel("Mean length: ACP / matched Target")
axes[0].legend(
    loc="center left",
    ncol=2,
    columnspacing=0.75,
    handlelength=1.25,
    handletextpad=0.35,
    bbox_to_anchor=(0, 0.54),
)
save(figure, "real")

figure, axes = panels(2, 2.96)
bike = real.query('dataset=="bike"')
bike_rf = audit.query('dataset=="bike" and learner=="RF"')
for field, label, color, style in [
    ("length_TargetRF", "Target RF", grey, "s--"),
    ("length_AddKRR", "ACP-KRR", blue, "d-"),
    ("length_AddRF", "ACP-RF", teal, "o-"),
    ("affine", "Affine", orange, "^-"),
]:
    axes[0].plot(
        bike.fit * 2,
        bike_rf.affine if field == "affine" else bike[field],
        style,
        color=color,
        label=label,
        ms=4,
    )
axes[0].set(title="Bike: mean interval length", ylim=(135, 410))
axes[0].legend(ncol=2, loc="upper right", columnspacing=0.7, handlelength=1.4)
axes[1].axhline(1, color=ink, lw=1, ls="--")
for learner, color, marker in [("RF", teal, "o"), ("KRR", blue, "d")]:
    part = audit.query('dataset=="bike" and learner==@learner')
    axes[1].errorbar(
        bike.fit * 2,
        part.Affine,
        yerr=part.Affine_hi - part.Affine,
        fmt=marker + "-",
        ms=4,
        capsize=3,
        color=color,
        label=learner,
    )
axes[1].legend(loc="lower left")
axes[1].set_title("Mean length: additive / affine")
for axis in axes:
    axis.set_xticks([400, 1000, 2000, 4000])
    axis.set_xlabel("Number of target labels")
save(figure, "bike")

figure, axes = panels(2, 3.05)
points = np.arange(8)
selected = selection.query('task in ["bike", "wine"]').reset_index(drop=True)
base = np.zeros(len(selected))
for key, title, color in [
    ("Affine", "Affine", blue),
    ("Add", "Additive", teal),
    ("Target", "Target", orange),
    ("Frozen", "Frozen", "#A9B6C4"),
]:
    values = selected["count_" + key].to_numpy() / 480
    axes[0].bar(points, values, bottom=base, width=0.78, color=color, label=title)
    base += values
axes[0].set_xticks(points, ["10", "25", "50", "100"] * 2)
axes[0].set(
    ylim=(0, 1.02),
    ylabel="Selection frequency",
    xlabel="Bike                 Budget (%)                Wine",
    title="Selection on the fitting sample",
)
axes[0].axvline(3.5, color=grey, lw=0.8, linestyle=":")
axes[0].legend(
    ncol=4,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.26),
    handlelength=0.9,
    handletextpad=0.3,
    columnspacing=0.8,
    fontsize=8.5,
)
for index, (task, color) in enumerate(
    zip(["bike", "concrete", "seoul", "wine"], [blue, teal, orange, grey])
):
    sample = models.query("task==@task")
    full = sample.loc[sample["size"] == sample["size"].max()].sort_values("model")
    gain = 100 * (1 - full["add"] / full.target)
    axes[1].scatter(
        index + np.linspace(-0.2, 0.2, 8),
        gain,
        color=color,
        s=21,
        edgecolors="white",
        linewidths=0.4,
        zorder=3,
    )
    axes[1].hlines(gain.median(), index - 0.31, index + 0.31, color=ink, linewidth=1.3, zorder=4)
axes[1].axhline(0, color=grey, lw=1, linestyle="--")
axes[1].set_xticks(np.arange(4), ["Bike", "Concrete", "Seoul", "Wine"])
axes[1].set(
    title="Full-budget gains by predictor",
    ylabel="Reduction vs. Target (%)",
    xlabel="One point per frozen predictor",
    ylim=(-5, 44),
    xlim=(-0.5, 3.5),
)
save(figure, "fixed")
