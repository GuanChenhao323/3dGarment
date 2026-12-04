"""Trace side decisions and executed edits for each of the sixteen published unilateral designs."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def run(a):
    op = {
        int(r["rank"]): r
        for r in read(a.audit)
        if r["arm"] == "pert"
        and r["method"] == "operator_only"
        and r["different_class"] == "1"
    }
    net = {
        int(r["rank"]): r
        for r in read(a.geometry)
        if r["arm"] == "pert"
        and r["method"] == "invariant"
        and r["different_class"] == "1"
    }
    ranked = {
        int(r["rank"]): r
        for r in read(a.ranked)
        if r["arm"] == "pert" and r["method"] == "relative_paired"
    }
    orig = {n: net[n]["source"] for n in op}
    ranks = sorted(op, key=lambda n: (orig[n] != "10", n))
    if len(ranks) != 16 or list(orig.values()).count("10") != 4:
        raise ValueError("Different published source roster")
    flat = {}
    for path in a.local:
        for r in read(path):
            n = int(r["rank"])
            if r["source"] != orig[n]:
                raise ValueError("Source identity mismatch")
            index = ("left", "right").index(r["damaged_side"])
            removed = orig[n][index] == "1"
            key = n, r["method"], removed
            if key in flat:
                raise ValueError("Duplicate grade")
            flat[key] = int(r["joint"])
    names = [
        "Frozen generator",
        "Geometry network",
        "Geometry, one gather given",
        "Segmented 3D source surface",
        "Archived generator decision",
    ]
    methods = [
        "receipt_model",
        "invariant",
        "relative_paired",
        "panel_draped_normalized_area",
        "source_model",
    ]
    values = [
        np.array(
            [
                [int(op[n]["both"]) for n in ranks],
                [int(net[n]["both"]) for n in ranks],
                [int(ranked[n]["correct"]) for n in ranks],
            ]
        ),
        *[
            np.array([[flat[n, m, removed] for n in ranks] for m in methods])
            for removed in (True, False)
        ],
    ]
    titles = [
        "Both sleeve classes correct under broad coordinate noise",
        "Successful repair and edit after removal of the original gather",
        "Successful repair and edit after introduction of an extra gather",
    ]
    colors = ["#c46b44", "#427c78"]
    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(3, 1, figsize=(7.3, 4.9), height_ratios=[3, 5, 5])
        fig.subplots_adjust(left=0.33, right=0.91, top=0.94, bottom=0.15, hspace=0.65)
        for i, (ax, data, title) in enumerate(zip(axes, values, titles, strict=True)):
            ax.imshow(
                data,
                vmin=0,
                vmax=1,
                cmap=ListedColormap(colors),
                aspect="auto",
                interpolation="nearest",
            )
            ax.set_title(title, loc="left", fontsize=9)
            ax.set_yticks(range(len(data)), names[: len(data)])
            ax.set_xticks(
                range(len(ranks)),
                [str(n) for n in ranks] if i == 2 else [""] * len(ranks),
            )
            ax.set_xticks(np.arange(len(ranks) - 1) + 0.5, minor=True)
            ax.set_yticks(np.arange(len(data) - 1) + 0.5, minor=True)
            ax.grid(which="minor", color="white", linewidth=1)
            ax.axvline(3.5, color="#252525", lw=1.3)
            for j, row in enumerate(data):
                ax.text(
                    1.02,
                    j,
                    f"{row.sum()}/16",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    fontsize=8,
                )
            ax.tick_params(which="both", length=0)
            ax.spines[:].set_visible(False)
        axes[-1].set_xlabel(
            "Validation rank (four left-gather designs followed by twelve right-gather designs)",
            fontsize=8,
        )
        fig.legend(
            handles=[
                Patch(facecolor=colors[1], label="Pass"),
                Patch(facecolor=colors[0], label="Fail"),
            ],
            loc="lower center",
            ncol=2,
            frameon=False,
        )
        fig.savefig(a.output, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("audit", "geometry", "ranked", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("local", nargs="+", type=Path)
    run(p.parse_args())
