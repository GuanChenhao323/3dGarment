"""Compare signed drape calibration with paired repair and edit outcomes."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def draw(budget, replication, out):
    blue, brown = "#20697a", "#ad5432"
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.3, 2.8), layout="constrained")
    points = [r for r in read(budget) if r["method"] == "transferred"]
    if len(points) != 14:
        raise ValueError("Expected both complete seams on seven designs")
    extent = []
    for seam, color, marker in (("underarm", blue, "o"), ("outer", brown, "^")):
        g = [r for r in points if r["seam"] == seam]
        x = [-float(r["minus_calibration_mm"]) for r in g]
        y = [float(r["draped_mm"]) - float(r["archived_flat_mm"]) for r in g]
        left.scatter(x, y, color=color, marker=marker, label=seam.capitalize(), s=22)
        extent.extend(x + y)
    low, high = np.floor(min(extent)) - 1, np.ceil(max(extent)) + 1
    left.plot([low, high], [low, high], "--", color=".55", lw=1, zorder=0)
    left.set(
        xlim=(low, high),
        ylim=(low, high),
        aspect="equal",
        xlabel="Transferred change (mm)",
        ylabel="Observed change (mm)",
    )
    left.set_title("Flat to draped seam length", fontsize=10)
    left.legend(frameon=False, fontsize=7, loc="upper left")
    group = [
        r
        for r in read(replication)
        if r["calibration"] == "transferred" and r["precision"] == "5mm"
    ]
    ranks = sorted({int(r["rank"]) for r in group})
    cells = {(int(r["rank"]), r["decoder"]): r for r in group}
    if len(cells) != 4 * len(ranks) or len(ranks) != 8:
        raise ValueError("Expected four decoders on each of eight designs")
    methods = (
        ("Keep input", "single", "keep_spatial"),
        ("One seam", "single", "spatial_joint"),
        ("Least squares", "least_squares", "spatial_joint"),
        ("Shared offset", "shared_offset", "spatial_joint"),
        ("Shared scale", "shared_scale", "spatial_joint"),
        ("Given fullness", "single", "supplied_spatial"),
    )
    matrix = np.array([[int(cells[i, m][k]) for i in ranks] for _, m, k in methods])
    right.imshow(
        matrix, aspect="auto", cmap=ListedColormap(["#ececea", blue]), vmin=0, vmax=1
    )
    right.set_xticks(range(len(ranks)), ranks)
    right.set_yticks(range(len(methods)), [m[0] for m in methods])
    right.set_xticks(np.arange(len(ranks) - 1) + 0.5, minor=True)
    right.set_yticks(np.arange(len(methods) - 1) + 0.5, minor=True)
    right.grid(which="minor", color="white", lw=1.5)
    right.tick_params(which="both", length=0)
    right.set_title("Both CAD tasks passed (teal)", fontsize=10)
    right.set_xlabel("Independent design rank")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("budget", "replication", "output"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    draw(a.budget, a.replication, a.output)
