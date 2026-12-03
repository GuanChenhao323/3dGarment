"""Compare frozen sleeve placements design by design before cloth simulation."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(source, output):
    with source.open(newline="") as f:
        src = [r for r in csv.DictReader(f) if r["policy"] == "estimated"]
    fig, axes = plt.subplots(
        1, 2, figsize=(6.8, 3.35), layout="constrained", sharex=True, sharey=True
    )
    tasks = ("repair_release", "edit_native")
    pointsets = []
    for task in tasks:
        vals = {
            (int(r["rank"]), r["placement"]): float(r["distal"])
            for r in src
            if r["task"] == task
        }
        ranks = sorted({k for k, p in vals})
        pointsets.append(
            np.array([[vals[k, "inherited"], vals[k, "follow"]] for k in ranks])
        )
    maximum = max(float(x.max()) for x in pointsets) * 1.1
    for ax, points, title in zip(
        axes, pointsets, ("First repair", "Subsequent edit"), strict=True
    ):
        if len(points) != 19:
            raise ValueError("Expected 19 complete paired designs")
        x, y = points.T
        ax.plot([0, maximum], [0, maximum], lw=0.8, color="#777777", ls="--")
        better = y < x
        ax.scatter(
            x[better],
            y[better],
            color="#006b78",
            s=23,
            label="Lower distance",
            zorder=3,
        )
        ax.scatter(
            x[~better],
            y[~better],
            color="#ad4b2c",
            marker="^",
            s=28,
            label="Higher distance",
            zorder=3,
        )
        ax.set(
            title=title,
            xlabel="Inherited placement (mm)",
            xlim=(-maximum * 0.025, maximum),
            ylim=(-maximum * 0.025, maximum),
            aspect="equal",
        )
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Updated placement (mm)")
    axes[0].legend(loc="upper left", fontsize=7, frameon=False)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    plot(**vars(p.parse_args()))
