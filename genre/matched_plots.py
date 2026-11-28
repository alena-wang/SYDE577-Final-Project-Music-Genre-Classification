"""Figures for the fixed three-architecture comparison."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .dataset import GENRES
from .evaluate import read_csv

# Okabe–Ito colors; markers/line styles distinguish series without color.
BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"


def accuracy_plot(output, summaries):
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    axis = figure.subplots()
    x = np.arange(len(summaries))
    for split, offset, color, marker in (("validation", -0.10, ORANGE, "s"),
                                         ("test", 0.10, BLUE, "o")):
        axis.errorbar(x + offset, [100 * row[f"mean_{split}_accuracy"] for row in summaries],
                      yerr=[100 * row[f"sd_{split}_accuracy"] for row in summaries],
                      fmt=marker, color=color, capsize=5, label=split.title())
    axis.set_xticks(x, [row["configuration"] for row in summaries])
    axis.set(ylabel="Accuracy (%)", title="Selected checkpoints: accuracy (mean ± sample SD)")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.savefig(output / "validation-vs-test.png", dpi=180)


def learning_curves(output, cohort, records):
    figure = Figure(figsize=(11, 8), layout="constrained")
    axes = figure.subplots(len(cohort), 2, sharex=True, sharey="col", squeeze=False)
    figure.suptitle("Learning curves by architecture · one trace per seed and split")
    for (config, source), row in zip(cohort, axes):
        for run in [r for r in records if r["configuration"] == config.name]:
            history = read_csv(source / config.name / f"seed-{run['seed']}" / "history.csv")
            epochs = [int(r["epoch"]) for r in history]
            for axis, metric in zip(row, ("accuracy", "loss")):
                scale = 100 if metric == "accuracy" else 1
                for split, color, style in (("train", BLUE, "-"), ("validation", ORANGE, "--")):
                    values = [scale * float(r[f"{split}_{metric}"]) for r in history]
                    axis.plot(epochs, values, color=color, linestyle=style, alpha=0.65, linewidth=1)
                    if split == "validation":
                        best = run["best_epoch"]
                        axis.plot(best, values[best - 1], "o", mfc="white", mec=color, ms=4)
        row[0].set_ylabel(f"{config.name}\nAccuracy (%)")
        row[1].set_ylabel("Cross-entropy loss")
        for axis in row:
            axis.grid(alpha=0.18)
    axes[0, 0].set_ylim(0, 102)
    axes[0, 1].set_ylim(bottom=0)
    axes[0, 0].legend(handles=[Line2D([], [], color=BLUE, label="Training (online)"),
                               Line2D([], [], color=ORANGE, ls="--", label="Validation"),
                               Line2D([], [], color=ORANGE, ls="none", marker="o", mfc="white",
                                      label="Selected validation epoch")], loc="lower right")
    for axis in axes[-1]:
        axis.set_xlabel("Epoch")
    figure.savefig(output / "learning-curves.png", dpi=180)


def gap_plot(output, records, summaries):
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    axis = figure.subplots()
    for x, (row, color) in enumerate(zip(summaries, (BLUE, ORANGE, GREEN))):
        gaps = [r["accuracy_gap_pp"] for r in records if r["configuration"] == row["configuration"]]
        axis.scatter(x + np.linspace(-0.20, -0.06, len(gaps)), gaps, facecolor="none", edgecolor=color,
                     label="Individual seeds" if x == 0 else None)
        axis.errorbar(x + 0.08, row["mean_accuracy_gap_pp"], yerr=row["sd_accuracy_gap_pp"],
                      fmt="D", capsize=5, color=color, label="Mean ± sample SD" if x == 0 else None)
    axis.axhline(0, color="0.4", linewidth=0.8)
    axis.set_xticks(range(len(summaries)), [row["configuration"] for row in summaries])
    axis.set(ylabel="Training − validation accuracy (pp)", title="Accuracy gaps at selected checkpoints")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.savefig(output / "generalization-gaps.png", dpi=180)


def confusion_plot(output, matrices):
    figure = Figure(figsize=(17, 5.4), layout="constrained")
    axes = figure.subplots(1, len(matrices), squeeze=False)[0]
    figure.suptitle("Held-out confusion matrices · five predictions per recording · normalized by true genre")
    for axis, (name, counts) in zip(axes, matrices.items()):
        percentages = 100 * counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        image = axis.imshow(percentages, cmap="Blues", vmin=0, vmax=100)
        axis.set(title=name, xlabel="Predicted genre", ylabel="True genre")
        axis.set_xticks(range(len(GENRES)), GENRES, rotation=45, ha="right")
        axis.set_yticks(range(len(GENRES)), GENRES)
        for (i, j), value in np.ndenumerate(percentages):
            axis.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=8,
                      color="white" if value >= 60 else "black")
    figure.colorbar(image, ax=list(axes), shrink=0.81, label="Share of true genre (%)")
    figure.savefig(output / "test-confusion-matrices.png", dpi=180)


def write_figures(output, cohort, records, summaries, matrices):
    accuracy_plot(output, summaries)
    learning_curves(output, cohort, records)
    gap_plot(output, records, summaries)
    confusion_plot(output, matrices)
