"""Show paired pre-drape outcomes on the four registered garments."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open() as f:
        return {(int(r["position"]), r["arm"]): r for r in csv.DictReader(f)}


def plot(reports, out):
    coordinates = read(reports / "vertex_check_assemblies.csv")
    model = read(reports / "seam_memory_native_assembly.csv")
    cases = [1, 5, 10, 12]
    for idx in cases:
        if model[idx, "raw"] != coordinates[idx, "raw"]:
            raise ValueError("The input, trace coverage or initial assembly differs")
    rows = np.arange(4)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    choices = [
        (model, "raw", "Received", "o", "#575757", 0.19),
        (model, "all_marks", "Model + seam records", "^", "#a55512", 0),
        (coordinates, "panel3", "Panel coordinate checks", "s", "#145e83", -0.19),
    ]
    for ax, metric, title in zip(
        axes,
        ["local_curve_mm", "release_surface_mm"],
        ["Flagged seam curves", "Whole assembly surface"],
        strict=True,
    ):
        for records, arm, label, marker, color, offset in choices:
            data = [float(records[k, arm][metric]) for k in cases]
            ax.scatter(
                np.maximum(data, 0.001),
                rows + offset,
                s=28,
                marker=marker,
                color=color,
                label=label,
                zorder=3,
            )
        ax.set_xscale("log")
        ax.set_xlim(0.0007, 1.8)
        ax.set_xticks([0.001, 0.01, 0.1, 1], ["≤0.001", "0.01", "0.1", "1"])
        ax.minorticks_off()
        ax.grid(axis="x", alpha=0.25)
        ax.set_xlabel("Mean distance (mm)")
        ax.set_title(title, fontsize=10)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_yticks(rows, ["A · 1 seam", "B · 1 seam", "C · 3 seams", "D · 4 seams"])
    axes[0].set_ylim(3.48, -0.48)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        fontsize=8,
        frameon=False,
        handletextpad=0.35,
        columnspacing=1.25,
    )
    fig.subplots_adjust(left=0.15, right=0.985, top=0.88, bottom=0.33, wspace=0.24)
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reports", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    plot(args.reports, args.out)
