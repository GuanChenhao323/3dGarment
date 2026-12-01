"""Draw an analytic, equal-scale sleeve example for the manuscript's introductory figure."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

CHORD = 170.0
BLUE = "#13647b"
OCHRE = "#a24e1d"
INK = "#253238"


def cap(length):
    # A quadratic Bezier with fixed endpoints, parametrized by its central height.
    t = np.linspace(0, 1, 401)
    x = CHORD * (t - 0.5)
    lo, hi = 0.0, length
    for _ in range(48):
        h = (lo + hi) / 2
        y = 4 * h * t * (1 - t)
        if np.hypot(np.diff(x), np.diff(y)).sum() < length:
            lo = h
        else:
            hi = h
    y = 4 * hi * t * (1 - t)
    assert abs(np.hypot(np.diff(x), np.diff(y)).sum() - length) < 1e-6
    return x, y


def sleeve(ax, cx, cy, length, color, overlay=True):
    x, y = cap(length)
    edges = np.column_stack((cx + x, cy + y)).tolist()
    edges += [(cx + 53, cy - 80), (cx - 53, cy - 80)]
    ax.add_patch(
        Polygon(
            edges, facecolor="#eef0ef", edgecolor="#86918f", linewidth=0.8, closed=True
        )
    )
    if overlay and length != 240:
        xo, yo = cap(240)
        ax.plot(
            cx + xo, cy + yo, color="#7b8585", linewidth=0.75, linestyle=(0, (3, 2))
        )
    ax.plot(cx + x, cy + y, color=color, linewidth=2)
    ax.text(
        cx,
        cy - 40,
        f"{length} mm",
        ha="center",
        va="center",
        color=color,
        fontsize=10,
        weight="bold",
    )


def draw(path):
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(7.1, 2.55))
    fig.subplots_adjust(0.015, 0.02, 0.985, 0.98)
    ax.set(xlim=(-170, 864), ylim=(-262, 128), aspect="equal")
    ax.axis("off")
    cols = (0, 365, 740)
    for x, label in zip(
        cols, ("Received sleeve", "After repair", "After fullness edit"), strict=True
    ):
        ax.text(
            x, 124, label, ha="center", va="top", fontsize=9, weight="bold", color=INK
        )
    sleeve(ax, cols[0], -100, 240, INK, False)
    for y, col, repair, grade, title in (
        (2, BLUE, 240, 264, "Gather"),
        (-173, OCHRE, 200, 220, "Plain"),
    ):
        sleeve(ax, cols[1], y, repair, col)
        sleeve(ax, cols[2], y, grade, col)
        ax.annotate(
            "",
            xy=(cols[1] - 93, y - 31),
            xytext=(cols[0] + 99, -118),
            arrowprops={"arrowstyle": "->", "color": col, "linewidth": 1.0},
        )
        ax.text(185, y - 21, title, color=col, ha="center", fontsize=8)
        ax.annotate(
            "",
            xy=(cols[2] - 100, y - 31),
            xytext=(cols[1] + 102, y - 31),
            arrowprops={"arrowstyle": "->", "color": col, "linewidth": 1.0},
        )
        ax.text(553, y - 15, "+10%", color=col, ha="center", fontsize=8)
    ax.plot([-80, -30], [-224, -224], color=INK, linewidth=1.4)
    ax.text(-55, -237, "50 mm", ha="center", va="top", fontsize=7, color=INK)
    fig.savefig(path, transparent=False, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    draw(p.parse_args().out)
