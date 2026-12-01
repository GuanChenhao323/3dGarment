"""Plot the design-level consequence of rounding a two-body calibration response."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

METHODS = (
    ("round_then_apply_mm", "Reuse exact-width code", "#777777", "o"),
    ("same_probe_repartition_mm", "Refit cells, same body", "#ad5932", "s"),
    ("best_rounded_mm", "Refit cells and select body", "#245b83", "^"),
)


def plot(path, destination):
    plt.switch_backend("Agg")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    for row in rows:
        if row["status"] == "scored":
            groups[float(row["step_mm"])].append(row)
    steps = sorted(groups)
    if steps != [0.5, 1, 2, 5, 10] or any(
        len(group) != 18 for group in groups.values()
    ):
        raise ValueError("Expected complete paired cohort")
    fig, axes = plt.subplots(2, 1, figsize=(4.1, 3.7), sharex=True)
    for field, name, color, marker in METHODS:
        by_step = [[float(row[field]) for row in groups[s]] for s in steps]
        style = {
            "color": color,
            "marker": marker,
            "markersize": 4,
            "linewidth": 1.2,
            "label": name,
        }
        axes[0].plot(steps, [max(v) for v in by_step], **style)
        axes[1].plot(
            steps, [np.count_nonzero(np.array(v) <= 3 + 1e-8) for v in by_step], **style
        )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="0.9", linewidth=0.6)
        ax.tick_params(labelsize=8)
    axes[0].axhline(3, color="black", linewidth=0.7, linestyle=":")
    axes[0].set(ylabel="Max. error (mm)", ylim=(0, 8.3), yticks=[0, 3, 5, 8])
    axes[1].set(
        ylabel="Passing designs",
        xlabel="Calibration ruler spacing (mm)",
        yticks=[0, 6, 12, 18],
        ylim=(-1, 19),
    )
    axes[1].set_xscale("log")
    axes[1].set_xticks(steps, ["0.5", "1", "2", "5", "10"])
    axes[1].minorticks_off()
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=7,
    )
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.17, right=0.98, hspace=0.15)
    fig.savefig(destination, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    plot(a.scores, a.out)
