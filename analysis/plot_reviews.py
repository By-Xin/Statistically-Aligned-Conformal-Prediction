from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.font_manager import FontProperties

import argparse

parser = argparse.ArgumentParser(
    description="Make Figure 7 and the two review tables from new fits."
)
parser.add_argument("run", type=Path)
root = parser.parse_args().run
(root / "figures").mkdir(exist_ok=True)
(root / "tables").mkdir(exist_ok=True)
frames = []
for task in ("product", "yelp", "product2", "yelp2"):
    frame = pd.read_csv(root / "review" / task / "summary.csv")
    frame["dataset"] = task
    baseline = frame[frame.method == "Target"].set_index(["n", "scenario"])["clipped"]
    frame["clipped_ratio"] = (
        frame.clipped
        / baseline.reindex(pd.MultiIndex.from_frame(frame[["n", "scenario"]])).to_numpy()
    )
    frames.append(frame)
data = pd.concat(frames, ignore_index=True)
data.to_csv(root / "reviews.csv", index=False)
assert set(data.dataset) == {"product", "yelp", "product2", "yelp2"}
font = FontProperties(size=9)
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "text.color": "#17344b"})
figure, axes = plt.subplots(1, 2, figsize=(6.35, 2.13), sharey=True)
rows, checks = [], []
for axis, task, title in zip(
    axes, ["product", "yelp"], ["VADER product reviews", "Yelp business reviews"]
):
    current = data[(data.dataset == task) & (data.method == "Additive")].sort_values("n")
    for scenario, color, marker, label in [
        ("ICL", "#006A68", "o", "Original"),
        ("Shuffled", "#B65127", "s", "Permuted"),
    ]:
        subset = current[current.scenario == scenario]
        assert len(subset) == 6
        axis.errorbar(
            subset.n,
            subset.Target_ratio,
            yerr=subset.Target_hi - subset.Target_ratio,
            color=color,
            marker=marker,
            label=label,
            lw=1.4,
            ms=3,
            capsize=2,
        )
    axis.set_xscale("log")
    axis.set_xticks(subset.n, labels=subset.n)
    axis.minorticks_off()
    axis.axhline(1, color="#526779", ls="--", lw=1)
    axis.set_title(title, fontproperties=font)
    axis.set_xlabel("Number of target labels", fontproperties=font)
    axis.grid(axis="y", alpha=0.18)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(labelsize=8)
    for row in current[current.scenario == "ICL"].itertuples():
        rows.append(
            [
                title.split()[0] if row.n == 40 else "",
                str(row.n),
                f"{100 * row.coverage:.2f}",
                f"{row.Vanilla_ratio:.3f}",
                f"{row.Global_ratio:.3f}",
                f"{row.Target_ratio:.3f} [{row.Target_lo:.3f}, {row.Target_hi:.3f}]",
                f"{100 * row.joint:.1f}",
            ]
        )
    for extra in ["", "2"]:
        case = data[
            (data.dataset == task + extra) & (data.n == 400) & (data.scenario == "ICL")
        ].set_index("method")
        aligned = case.loc["Additive"]
        checks.append(
            [
                title.split()[0],
                "Initial" if not extra else "Check",
                f"{100 * aligned.coverage:.2f}",
                *[
                    f"{case.loc[method, 'width']:.3f}"
                    for method in ["Vanilla", "Global", "Target", "Additive"]
                ],
                f"{aligned.clipped_ratio:.3f}",
                f"{100 * aligned.joint:.1f}",
            ]
        )
axes[0].set_ylabel("Additive ACP / Target", fontproperties=font)
axes[0].legend(
    loc="center",
    bbox_to_anchor=(0.5, 0.4),
    frameon=False,
    prop=font,
    ncol=2,
    columnspacing=0.7,
    handlelength=1.2,
)
figure.subplots_adjust(wspace=0.13)
figure.savefig(root / "figures/reviews.pdf", bbox_inches="tight", pad_inches=0.04)
for name, values in [("reviews", rows), ("replication", checks)]:
    (root / "tables" / (name + ".tex")).write_text(
        (r"\\" + "\n").join(" & ".join(row) for row in values)
    )
