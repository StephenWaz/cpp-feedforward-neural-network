"""Create the print figures from the verified result tables."""

import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/figures"
BENCHMARK = "results/benchmark.csv"
CHECKPOINTS = "results/waveform_checkpoints.csv"
SCALE = "results/scaling.csv"
MODELS = ("fnn", "tree", "knn", "logistic")
NAMES = ("FNN", "Decision Tree", "KNN", "Logistic Regression")
KEYS = ("iris", "wine", "wdbc", "votes", "car", "mushroom", "credit", "dry_bean", "magic", "banknote", "waveform")
SHORT = ("Iris", "Wine", "WDBC", "Voting Records", "Car Evaluation", "Mushroom", "Credit Approval",
         "Dry Bean", "MAGIC", "Banknote", "Waveform v2")
COLORS = ("#005783", "#9C4300", "#006A52", "#823760")
MARKERS = ("o", "s", "^", "D")
WIDTH = 6.9


def read(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, name, data):
    fig.savefig(OUTPUT / f"{name}.png", dpi=360, facecolor="white", metadata={"Description": json.dumps(data)})
    plt.close(fig)


def comparison(rows, field, name, xlabel, multiplier, limits, log=False):
    fig, ax = plt.subplots(figsize=(WIDTH, 3.35))
    fig.subplots_adjust(left=.237, right=.985, top=.858, bottom=.15)
    values = {m: [float(rows[key, m][field]) * multiplier for key in KEYS] for m in MODELS}
    for i, (code, label, color, mark) in enumerate(zip(MODELS, NAMES, COLORS, MARKERS, strict=True)):
        ax.scatter(values[code], np.arange(len(KEYS)) + (i - 1.5) * .23, s=16, marker=mark,
                   color=color, linewidths=.9, label=label, zorder=3)
    ax.set(yticks=np.arange(len(KEYS)), yticklabels=SHORT, ylim=(len(KEYS) - .43, -.6), xlim=limits, xlabel=xlabel)
    for j in range(0, len(KEYS), 2):
        ax.axhspan(j-.5, j+.5, color="#F5F6F6", zorder=0)
    if log:
        ax.set_xscale("log")
        ticks = [1, 10, 100, 1000, 10000] if multiplier == 1000 else [4, 8, 16, 32, 64, 128]
        ax.set_xticks(ticks, labels=[f"{t:,}" for t in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
    else:
        ax.set_xticks([70, 75, 80, 85, 90, 95, 100])
    ax.grid(axis="x", color="#CFD6D9", linewidth=.65)
    ax.tick_params(axis="y", length=0, pad=5)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.56, 1.005), ncol=4,
               frameon=False, columnspacing=1.2, handletextpad=.35)
    save(fig, name, {"source": BENCHMARK, "field": field, "datasets": KEYS, "models": values})


def waveform_loss():
    groups = {}
    for row in read(CHECKPOINTS):
        if row["trajectory_id"].startswith("waveform_") and row["trajectory_id"].endswith("_epochs_400"):
            groups.setdefault(int(row["epoch"]), []).append(row)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    fig.subplots_adjust(left=.113, right=.98, top=.80, bottom=.23)
    data = {}
    for i, (field, label) in enumerate((("train_loss", "Training"), ("test_loss", "Held-out"))):
        data[field] = {epoch: median(float(row[field]) for row in group) for epoch, group in sorted(groups.items())
                       if all(row[field] for row in group)}
        ax.plot(data[field].keys(), data[field].values(), label=label, color=COLORS[i], marker=MARKERS[i],
                linestyle=("-","None")[i], markersize=5)
    ax.set(xlabel="Epochs", ylabel="Mean half squared-error loss", xticks=sorted(groups), ylim=(0, .58))
    ax.grid(axis="y", color="#D6DADD", linewidth=.65)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    save(fig, "waveform_loss", {"source": CHECKPOINTS, "seeds": [327, 1327, 2327], "series": data})


def scaling(fields, filename):
    rows = read(SCALE)
    fig, panels = plt.subplots(1, len(fields), figsize=(WIDTH, 2.72), squeeze=False)
    axes = panels[0]
    fig.subplots_adjust(left=.107, right=.98, top=.80, bottom=.22, wspace=.34)
    result = {}
    for ax, (field, label, multiplier) in zip(axes, fields, strict=True):
        result[field] = {}
        for i, (key, name) in enumerate((("magic", "MAGIC"), ("dry_bean", "Dry Bean"))):
            series = sorted((row for row in rows if row["dataset_key"] == key), key=lambda row: int(row["setting"]))
            x = [int(row["train_rows"]) for row in series]
            y = [float(row[field]) * multiplier for row in series]
            result[field][key] = {"x": x, "y": y}
            ax.plot(x[:-1], y[:-1], color=COLORS[i], marker=MARKERS[i], linestyle=("-", "--")[i], markersize=5,
                    linewidth=1.35, label=name)
            ax.plot(x[-2:], y[-2:], color=COLORS[i], linestyle=":", linewidth=1.1)
            ax.scatter([x[-1]], [y[-1]], marker=MARKERS[i], facecolor="white", edgecolor=COLORS[i],
                       linewidth=1.2, s=29, zorder=4)
        ax.set(xlabel="Training rows", ylabel=label, xticks=[3000, 7000, 11000], xlim=(1700, 14100))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n/1000:g}k"))
        ax.grid(axis="y", color="#D6DADD", linewidth=.65)
        if field == "training_s":
            ax.set_ylim(bottom=0)
        if field == "accuracy":
            ax.set_ylim(84.8, 94.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    save(fig, filename, {"source": SCALE, "panels": result})


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.4, "axes.titlesize": 11, "axes.labelsize": 9.8,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 9.2,
                         "xtick.labelsize": 9.1, "ytick.labelsize": 9.1, "text.color": "black"})
    main = {(r["dataset_key"], r["classifier"]): r for r in read(BENCHMARK)}
    comparison(main, "accuracy_mean", "classifier_accuracy", "Mean test accuracy across three splits (%)", 100, (70, 102))
    comparison(main, "algorithm_s_median", "classifier_runtime", "Algorithm time (ms, logarithmic scale)", 1000, (1, 50000), True)
    comparison(main, "peak_mib_median", "classifier_memory", "Peak working set (MiB, logarithmic scale)", 1, (4, 175), True)
    waveform_loss()
    scaling((("training_s", "Training (s)", 1),), "scalability_runtime")
