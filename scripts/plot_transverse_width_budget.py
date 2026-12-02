"""Decompose a transverse measurement at the released garment's true coefficient."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def residuals(path, expected):
    with path.open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["source"] == "geo_surface"
            and r["ruler_mm"] == "5"
            and float(r["fraction"]) == 0.25
        ]
    if len(rows) != expected or len({r["rank"] for r in rows}) != expected:
        raise ValueError("Incomplete released cohort")
    components = []
    for r in rows:
        fraction = (float(r["ratio"]) - 1) / 0.2
        low, high = (float(r[k]) for k in ("low_mm", "high_mm"))
        nodes = [low + fraction * (high - low)]
        nodes.extend(
            float(r[k])
            for k in ("geo_flat", "geo_material", "geo_surface", "reading_mm")
        )
        components.append([*np.diff(nodes), nodes[-1] - nodes[0]])
    return np.array(components)


def plot(paths, out):
    groups = [residuals(p, n) for p, n in zip(paths, (5, 4, 4), strict=True)]
    bound = max(abs(g).max() for g in groups)
    fig, axs = plt.subplots(
        1,
        3,
        sharey=True,
        figsize=(7.25, 2.9),
        layout="constrained",
        gridspec_kw={"width_ratios": [5, 4, 4]},
    )
    for ax, data, label in zip(
        axs, groups, ("Five donors", "First four", "Transfer four"), strict=True
    ):
        mesh = ax.imshow(data.T, cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
        for (row, col), val in np.ndenumerate(data.T):
            ax.text(
                col,
                row,
                f"{val:.1f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(val) > 0.64 * bound else "black",
            )
        ax.set_title(label, fontsize=10)
        ax.set_xticks(np.arange(len(data)), np.arange(1, len(data) + 1), fontsize=8)
        ax.axhline(3.5, color="black", linewidth=1)
        ax.tick_params(length=0)
    axs[0].set_yticks(
        range(5),
        ("Flat candidate", "Draping", "Station location", "Rounding", "Total"),
        fontsize=8,
    )
    fig.supxlabel("Design within cohort", fontsize=9)
    fig.colorbar(mesh, ax=axs, shrink=0.85, label="Signed change (mm)")
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=3)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.paths, args.output)
