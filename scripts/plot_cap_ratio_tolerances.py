"""Show observed front-depth errors against discrete tested CAD tolerances."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.85), sharex=True, sharey=True)
    levels = [1.0, 1.05, 1.1, 1.15, 1.2]
    for rank, axis in zip((3, 4), axes, strict=True):
        examples = [r for r in rows if int(r["design"]) == rank]
        observations = [r for r in examples if r["kind"] == "observed"]
        if len(examples) != 215 or len(observations) != 10:
            raise ValueError("Incomplete selected garment")
        for pos, r in enumerate(levels):
            passes = [
                float(row["choice"]) - r
                for row in examples
                if float(row["ratio"]) == r
                and row["kind"] == "grid"
                and row["joint"] == "1"
            ]
            axis.scatter(
                passes,
                [pos] * len(passes),
                marker="|",
                s=115,
                c="#646464",
                linewidths=1.4,
                zorder=2,
            )
            for row in observations:
                if float(row["ratio"]) != r:
                    continue
                passed = row["joint"] == "1"
                y = pos + (-0.14 if row["repeat"] == "0" else 0.14)
                axis.scatter(
                    float(row["choice"]) - r,
                    y,
                    marker="o" if passed else "x",
                    s=22,
                    c="#20697a" if passed else "#a74724",
                    linewidths=1.2,
                    zorder=3,
                )
        n = sum(int(row["joint"]) for row in observations)
        axis.set_title(f"Design {rank}   ·   {n}/10 passed", fontsize=10)
        axis.axvline(0, ls="--", lw=0.75, c="#929292", zorder=0)
        axis.set_ylim(-0.5, 4.5)
        axis.grid(axis="y", lw=0.5, c="#e4e4e4", zorder=0)
        axis.set_yticks(range(5), [f"{r:.2f}" for r in levels])
        axis.spines[["top", "right"]].set_visible(False)
    errors = [
        abs(float(r["choice"]) - float(r["ratio"]))
        for r in rows
        if r["kind"] == "observed" or r["joint"] == "1"
    ]
    limit = max(0.025, float(np.ceil(max(errors) / 0.025) * 0.025))
    axes[0].set_xlim(-limit - 0.006, limit + 0.006)
    axes[0].set_ylabel("Authored ratio")
    fig.supxlabel("Estimated ratio minus authored ratio", fontsize=9, y=0.16)
    handles = [
        Line2D([], [], color=color, marker=shape, linestyle="none", label=label)
        for shape, color, label in (
            ("|", "#646464", "Passing grid value"),
            ("o", "#20697a", "Observed pass"),
            ("x", "#a74724", "Observed failure"),
        )
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.87, bottom=0.33, wspace=0.17)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    with a.scores.open() as f:
        plot(list(csv.DictReader(f)), a.output)
