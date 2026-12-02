"""Plot a flat two-station reading collision and its incompatible continuation targets."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def plot(data, output):
    with data.open() as f:
        pair = sorted(
            (
                r
                for r in csv.DictReader(f)
                if r["rank"] == "2" and float(r["truth"]) in (1.05, 1.075)
            ),
            key=lambda r: float(r["truth"]),
        )
    if len(pair) != 2 or any(
        (r["quarter5_mm"], r["half5_mm"]) != ("240", "250") for r in pair
    ):
        raise ValueError("The registered pair no longer gives the same two readings")
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(7.4, 2.9),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.05, 1.25]},
    )
    colors = ("#246279", "#a34d29")
    left.add_patch(
        Rectangle(
            (237.5, 247.5), 5, 5, facecolor="#ebf0f1", edgecolor="0.45", linestyle="--"
        )
    )
    for r, color, offset in zip(pair, colors, [(4, -12), (-32, 4)], strict=True):
        x, y = float(r["quarter_mm"]), float(r["half_mm"])
        left.scatter(x, y, color=color, s=26, zorder=3)
        left.annotate(
            f'{float(r["truth"]):.3f}',
            (x, y),
            xytext=offset,
            textcoords="offset points",
            color=color,
            fontsize=9,
        )
    left.set(
        xlim=(236.5, 243.5),
        ylim=(246.8, 253.5),
        xticks=[237.5, 240, 242.5],
        yticks=[247.5, 250, 252.5],
        xlabel="Quarter-station width (mm)",
        ylabel="Half-station width (mm)",
        title="Same 5 mm reading",
    )
    left.set_aspect("equal", adjustable="box")
    for y, key in enumerate(("left_f_mm", "edit_left_f_mm")):
        delta = float(pair[1][key]) - float(pair[0][key])
        right.barh(y, delta, height=0.38, color=["#789399", "#246279"][y])
        right.text(delta + 0.08, y, f"{delta:.3f}", va="center", fontsize=9)
    right.axvline(6, color="#a34d29", lw=1.4, linestyle="--")
    right.text(
        5.95,
        1.48,
        "Two 3 mm tolerances",
        ha="right",
        va="center",
        fontsize=8,
        color="#904326",
    )
    right.set(
        xlim=(0, 7.35),
        ylim=(-0.55, 1.7),
        yticks=[0, 1],
        yticklabels=["Repair", "After +10%"],
        xticks=[0, 2, 4, 6],
        xlabel="Difference in front cap length (mm)",
        title="Different editing targets",
    )
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.title.set_fontsize(10)
        ax.tick_params(labelsize=8)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    plot(a.data, a.output)
