"""Draw a synthetic equal-length cubic pair and the certified gaps on twelve published sleeves."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def cubic(t, control):
    return (
        (1 - t) ** 3 * control[0]
        + 3 * (1 - t) ** 2 * t * control[1]
        + 3 * (1 - t) * t**2 * control[2]
        + t**3 * control[3]
    )


def draw(a):
    with a.scores.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 12 or any(r["status"] != "matched" for r in rows):
        raise ValueError("Expected twelve certified pairs")
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(7.6, 2.6),
        gridspec_kw={"width_ratios": [1.08, 1]},
        layout="constrained",
    )
    controls = np.array([[0, 0], [60, 40], [144, -20], [200, 0]], float)
    other = controls * np.array([1, -1])
    for c, color, style in ((controls, "#245c72", "-"), (other, "#a34332", "--")):
        line = cubic(np.linspace(0, 1, 201)[:, None], c)
        left.plot(*line.T, color=color, ls=style, lw=2)
    common = cubic(2 / 3, controls)
    left.scatter(*common, s=22, color="black", zorder=4)
    left.annotate(
        "Same point at $t=2/3$",
        xy=common,
        xytext=(104, 32),
        arrowprops={"arrowstyle": "-", "lw": 0.8},
        fontsize=8,
    )
    pt = cubic(1 / 3, controls)
    left.annotate(
        "",
        xy=pt,
        xytext=pt * np.array([1, -1]),
        arrowprops={"arrowstyle": "<->", "lw": 1},
    )
    left.text(28, -30, "Different at $t=1/3$", fontsize=8)
    left.set(xlim=(-4, 204), ylim=(-44, 47), title="Constructed cubic example")
    left.set_aspect("equal")
    left.axis("off")
    x = [int(r["rank"]) for r in rows]
    y = [float(r["profile_low_mm"]) for r in rows]
    right.scatter(x, y, s=22, color="#245c72")
    right.axhline(
        6, color="#a34332", linestyle="--", lw=1, label="Twice the 3 mm tolerance"
    )
    right.legend(frameon=False, fontsize=7, loc="upper left")
    right.set(
        xlim=(0.3, 12.7),
        ylim=(0, 29),
        xticks=[1, 4, 8, 12],
        ylabel="Contour gap lower bound (mm)",
        xlabel="Registered design",
        title="Source and alternative profiles",
    )
    right.spines[["right", "top"]].set_visible(False)
    for ax in (left, right):
        ax.title.set_fontsize(10)
        ax.tick_params(labelsize=8)
    fig.savefig(a.out, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("out", type=Path)
    draw(p.parse_args())
