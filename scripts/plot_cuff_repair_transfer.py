"""Plot matched width and native seam errors on wrists with discordant repairs."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw(table, output):
    values = defaultdict(dict)
    metrics = ("exported_width_error_mm", "upper_curve_mm")
    with table.open() as f:
        for r in csv.DictReader(f):
            if r["metric"] in metrics:
                k = r["repair_state"], int(r["position"]), r["side"]
                values[k][float(r["change"]), r["metric"]] = float(
                    r["two_predicted"]
                ) - float(r["eight_measured"])
    states = (
        "broken_model_only_valid",
        "broken_geometry_only_valid",
        "intact_geometry_only_valid",
        "intact_model_only_valid",
    )
    keys = sorted(values, key=lambda k: (states.index(k[0]), k[1]))
    if len(keys) != 7 or any(len(v) != 6 for v in values.values()):
        raise ValueError("Incomplete seven-wrist native assembly trace")
    names = {
        states[0]: "Model repaired",
        states[1]: "Geometry repaired",
        states[2]: "Model introduced fault",
        states[3]: "Geometry introduced fault",
    }
    fig, axes = plt.subplots(
        1, 2, figsize=(7.1, 3.75), sharey=True, layout="constrained"
    )
    styles = [
        (0.9, "o", "#23796e", -0.19, "−10%"),
        (1.0, "D", "#22292f", 0, "Repair"),
        (1.1, "^", "#aa5831", 0.19, "+10%"),
    ]
    for ax, metric, title in zip(
        axes, metrics, ("Circumference (mm)", "Upper seam distance (mm)"), strict=True
    ):
        ax.axvline(0, color="#626a70", lw=0.8)
        for i, k in enumerate(keys):
            ax.axhline(i, color="#e3e6e9", lw=0.7, zorder=0)
            for c, marker, color, dy, label in styles:
                ax.scatter(
                    values[k][c, metric],
                    i + dy,
                    s=24,
                    marker=marker,
                    color=color,
                    label=label if i == 0 else None,
                    zorder=3,
                )
        ax.set_title(title, loc="left", fontsize=10)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=8)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_yticks(range(len(keys)), [f"{k[1]}   {names[k[0]]}" for k in keys])
    axes[0].set_ylim(len(keys) - 0.45, -0.6)
    fig.supxlabel("Model error minus eight-edge geometry error", fontsize=9)
    axes[0].legend(
        loc="upper left",
        bbox_to_anchor=(0, -0.12),
        ncol=3,
        frameon=False,
        fontsize=8,
        handletextpad=0.2,
        columnspacing=1,
    )
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    draw(a.table, a.output)
