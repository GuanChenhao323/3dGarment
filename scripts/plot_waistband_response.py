"""Plot aggregate paired grade error on the 17 individual avatars."""

import argparse
import csv

import matplotlib.pyplot as plt
import numpy as np


def plot(source, output):
    with open(source, newline="") as f:
        rows = {
            (int(r["margin_mm"]), r["fault"], r["arm"]): r
            for r in csv.DictReader(f)
            if r["avatar"] == "random_body" and r["delta_mm"] == "-10"
        }
    faults = (
        "clean",
        "one_side",
        "four_sides",
        "opening",
        "darts",
        "sides_opening",
        "swapped_splits",
    )
    labels = (
        "Intact",
        "One hip point",
        "All hip points",
        "Opening",
        "Darts",
        "Hips + opening",
        "Band divisions",
    )
    arms = ("band", "splits", "median")
    grids = []
    for margin in (2, 14):
        values = [[rows[(margin, fault, arm)] for arm in arms] for fault in faults]
        if any(int(r["designs"]) != 17 for line in values for r in line):
            raise ValueError("Expected all 17 registered designs in every cell")
        grids.append(np.array([[float(r["band_mm"]) for r in line] for line in values]))
    fig, axes = plt.subplots(
        1, 2, figsize=(6.75, 2.95), sharey=True, layout="constrained"
    )
    limit = max(np.max(a) for a in grids)
    for ax, grid, title in zip(
        axes, grids, ("Band should widen", "Band should keep its width")
    ):
        ax.imshow(grid, cmap="Blues", aspect="auto", vmin=0, vmax=limit)
        ax.set_xticks(
            range(3), ["Upper\nwidths", "Band\ndivisions", "Skirt\nmedian"], fontsize=8
        )
        ax.xaxis.tick_top()
        ax.set_title(title, fontsize=10, pad=5)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.tick_params(length=0)
        for (i, j), x in np.ndenumerate(grid):
            ax.text(
                j,
                i,
                f"{x:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if x > 0.55 * limit else "#142b40",
            )
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    args = parser.parse_args()
    plot(args.source, args.output)
