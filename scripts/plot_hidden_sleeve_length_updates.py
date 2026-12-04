"""Show which downstream edit separates two identical receipts and the evidence it needs."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def run(a):
    pairs = table(a.histories)
    updates = table(a.bits)
    groups = ("9", "18")
    modes = ("restore", "plus_005", "maximum", "plain")
    labels = ("Restore", "Add 0.05", "Maximum", "Remove")
    methods = ("ruler", "fit", "length_4bit", "length_6bit", "length_8bit")
    fig, (left, right) = plt.subplots(1, 2, figsize=(7, 2.6), layout="constrained")
    locations = np.arange(len(modes))
    for i, (g, color) in enumerate(zip(groups, ("#186861", "#9a482a"), strict=True)):
        values = {r["mode"]: float(r["flat_mm"]) for r in pairs if r["rank"] == g}
        left.bar(
            locations + (i - 0.5) * 0.34,
            [values[m] for m in modes],
            width=0.32,
            color=color,
            label="Garment " + g,
        )
    left.set_xticks(locations, labels, fontsize=8)
    left.set_ylabel("Target separation (mm)")
    left.legend(frameon=False, fontsize=8, loc="upper left")
    left.set_title("A   Identical received patterns", loc="left", fontsize=10)
    series = []
    for m in methods:
        rows = [r for r in updates if r["method"] == m]
        if len(rows) != 13:
            raise ValueError("Incomplete collision histories")
        series.append(max(max(float(r["world_mm"]), float(r["flat_mm"])) for r in rows))
    right.bar(
        range(5), series, color=["#888d94", "#888d94", "#477184", "#186861", "#186861"]
    )
    right.axhline(3, color="#353b43", linestyle="--", linewidth=0.9)
    right.set_yscale("log")
    right.set_ylim(0.30, 200)
    right.set_yticks([0.5, 1, 3, 10, 30, 100], ["0.5", "1", "3", "10", "30", "100"])
    right.set_xticks(
        range(5), ["Ruler", "Fit", "4 bits", "6 bits", "8 bits"], fontsize=8
    )
    right.set_ylabel("Worst removal error (mm)")
    right.set_title("B   Length saved at the later edit", loc="left", fontsize=10)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(a.out)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("histories", "bits", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
