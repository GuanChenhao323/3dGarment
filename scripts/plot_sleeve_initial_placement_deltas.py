"""Plot the registered initial boundary error after a separate sleeve-length edit."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with a.scores.open(newline="") as f:
        rows = list(csv.DictReader(f))
    methods = ("contour_only", "update_origins")
    errors = {}
    for m in methods:
        these = [x for x in rows if x["method"] == m]
        values = {
            int(x["rank"]): max(
                float(x[c]) for c in ("repair_world_mm", "edit_world_mm")
            )
            for x in these
        }
        if len(these) != 18 or set(values) != set(range(1, 19)):
            raise ValueError("Missing paired original placements")
        errors[m] = [values[i] for i in range(1, 19)]
    ranks = range(1, 19)
    fig, ax = plt.subplots(figsize=(6.65, 2.8), layout="constrained")
    ax.set_yscale("symlog", linthresh=1)
    ax.vlines(ranks, *errors.values(), color="#acb2b7", linewidth=1, zorder=1)
    ax.scatter(
        ranks,
        errors[methods[0]],
        s=32,
        marker="o",
        facecolor="white",
        edgecolor="#ad472b",
        label="Update flat contours",
        zorder=3,
    )
    ax.scatter(
        ranks,
        errors[methods[1]],
        s=26,
        marker="D",
        color="#12766c",
        label="Also translate panel origins",
        zorder=4,
    )
    ax.axhline(
        3,
        color="#46515b",
        linewidth=1,
        linestyle="--",
        label="3 mm tolerance",
        zorder=2,
    )
    ax.yaxis.set_major_locator(FixedLocator([0, 1, 3, 10, 30, 100]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_ylim(-0.12, 200)
    ax.set_xlim(0.5, 18.5)
    ax.set_xticks(list(ranks))
    ax.set_xlabel("Garment in registered order")
    ax.set_ylabel("Max. boundary error (mm)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncols=3,
        frameon=False,
        fontsize=8,
        columnspacing=1.0,
        handletextpad=0.3,
    )
    fig.savefig(a.out, dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
