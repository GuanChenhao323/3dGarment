"""Show released waistband readings and welded panel-center errors on the registered skirt."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def draw(root, out):
    released = [
        r for r in rows(root / "joint_waistband_released.csv") if r["status"] == "read"
    ]
    weld = {
        (r["method"], r["panel"]): float(r["center_mm"])
        for r in rows(root / "joint_waistband_weld.csv")
        if r["stage"] == "edit"
    }
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(8.4, 3.15), gridspec_kw={"width_ratios": [1, 1.08]}
    )
    controls = [
        ("outline_error_mm", "Vertical span"),
        ("shortest_error_mm", "Shortest edge"),
        ("style_error_mm", "Style geometry"),
        ("seam_error_mm", "Joined edges"),
    ]
    for i, (field, _) in enumerate(controls):
        start = 0
        for sty, color, label in (
            ("StraightWB", "#43859c", "Straight"),
            ("FittedWB", "#d18c44", "Curved"),
        ):
            count = sum(r["style"] == sty and float(r[field]) <= 3 for r in released)
            ax.barh(
                i,
                count,
                left=start,
                color=color,
                height=0.53,
                label=label if not i else None,
            )
            if count:
                ax.text(
                    start + count / 2,
                    i,
                    str(count),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8,
                )
            start += count
    ax.set_yticks(range(4), [s for _, s in controls])
    ax.set_xlim(0, 22)
    ax.set_xticks([0, 5, 10, 15, 21])
    ax.invert_yaxis()
    ax.set_title("Published patterns", loc="left", fontsize=11)
    ax.set_xlabel("Depth readings within 3 mm", fontsize=9)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(-0.04, -0.22),
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    panels = [
        ("wb_front", "Front waistband"),
        ("wb_back", "Back waistband"),
        ("skirt_front", "Front skirt"),
        ("skirt_back", "Back skirt"),
    ]
    for m, label, color, marker, dy in (
        ("nominal", "Nominal", "#864986", "o", -0.15),
        ("copy", "Copy panels", "#cf8137", "s", 0),
        ("measure", "Redraft depth", "#167185", "D", 0.15),
    ):
        bx.scatter(
            [weld[m, name] for name, _ in panels],
            np.arange(4) + dy,
            color=color,
            marker=marker,
            s=26,
            label=label,
        )
    bx.set_yticks(range(4), [s for _, s in panels])
    bx.invert_yaxis()
    bx.set_xlim(-2, 45)
    bx.set_xticks([0, 10, 20, 30, 40])
    bx.set_xlabel("Panel-center error after welding (mm)", fontsize=9)
    bx.set_title("Edited skirt assembly", loc="left", fontsize=11)
    bx.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, -0.22),
        ncol=3,
        frameon=False,
        fontsize=7,
        columnspacing=0.75,
        handletextpad=0.15,
    )
    for axis in (ax, bx):
        axis.tick_params(labelsize=8)
        axis.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.30, top=0.88, wspace=0.68)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    draw(a.reports, a.output)
