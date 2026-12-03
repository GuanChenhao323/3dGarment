"""Show an analytic pair of reflected cubic caps with identical lengths and a common mark."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(path):
    t = np.linspace(0, 1, 481)

    def height(s):
        return 3 * (1 - s) ** 2 * s * 40 - 3 * (1 - s) * s**2 * 20

    fig, ax = plt.subplots(figsize=(3.44, 1.62), layout="constrained")
    blue, orange = "#165479", "#b35428"
    ax.axhline(0, color="#9a9a9a", lw=0.7, zorder=0)
    ax.plot(240 * t, height(t), color=blue, lw=1.8, label="Cap A")
    ax.plot(240 * t, -height(t), color=orange, lw=1.8, ls="--", label="Cap B")
    ax.scatter(
        [80, 80], [height(1 / 3), -height(1 / 3)], s=18, c=[blue, orange], zorder=4
    )
    ax.scatter([160], [0], c="black", s=18, zorder=5)
    ax.annotate(
        "shared mark",
        (160, 0),
        (153, 20),
        fontsize=7,
        arrowprops={"arrowstyle": "-", "lw": 0.6},
    )
    ax.set(
        xlim=(-3, 243),
        ylim=(-22, 27),
        xticks=[0, 80, 160, 240],
        yticks=[-15, 0, 15],
        xlabel="Distance along chord (mm)",
        ylabel="Offset (mm)",
    )
    ax.tick_params(labelsize=7)
    ax.xaxis.label.set_size(7)
    ax.yaxis.label.set_size(7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        loc="upper left",
        ncol=2,
        frameon=False,
        fontsize=6,
        handlelength=1.4,
        borderaxespad=0,
    )
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    plot(p.parse_args().output)
