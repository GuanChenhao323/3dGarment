"""Draw analytic sleeve-cap examples; no garment dataset coordinates are used."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def point(handles, t):
    a, b = handles
    t = np.asarray(t)[:, None]
    return 3 * (1 - t) ** 2 * t * a + 3 * (1 - t) * t**2 * b + t**3 * [150, 0]


def length(handles):
    a, b, c = 3 * np.diff(np.vstack(([0, 0], handles, [150, 0])), axis=0)
    return quad(
        lambda t: np.linalg.norm((1 - t) ** 2 * a + 2 * t * (1 - t) * b + t**2 * c),
        0,
        1,
        epsabs=1e-11,
    )[0]


def equalize(handles, target):
    k = brentq(lambda k: length(handles * [1, k]) - target, 0, 16)
    return handles * [1, k]


def draw(out):
    original = np.array([[26.0, 64.0], [105.0, -11.0]])
    tangent = original + [23.0, 0.0]
    normal = original.copy()
    y = normal[:, 1]
    y[:] = y.mean() + 0.25 * (y - y.mean())
    target = length(original)
    variants = [equalize(tangent, target), equalize(normal, target)]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.2), sharey=True)
    colors = ["#232a33", "#006c91"]
    for ax, variant, title in zip(
        axes,
        variants,
        ("Shift along the chord", "Redistribute normal offsets"),
        strict=True,
    ):
        ax.axhline(0, color="#a5adb5", lw=0.7, zorder=0)
        for h, color, style in zip(
            (original, variant), colors, ("-", "--"), strict=True
        ):
            xy = point(h, np.linspace(0, 1, 301))
            mid = point(h, [0.5])[0]
            ax.plot(*xy.T, color=color, lw=2, ls=style)
            ax.plot([mid[0], mid[0]], [0, mid[1]], color=color, ls=":", lw=0.9)
            ax.scatter(*mid, s=15, color=color, zorder=3)
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlim(-3, 153)
        ax.set_ylim(-5, 42)
        ax.set_xticks([0, 50, 100, 150])
        ax.set_yticks([0, 20, 40])
        ax.tick_params(labelsize=8, length=2)
        ax.set_xlabel("Along chord (mm)", fontsize=8)
        for k in ("top", "right"):
            ax.spines[k].set_visible(False)
    axes[0].set_ylabel("Normal (mm)", fontsize=8)
    fig.legend(
        axes[0].lines[1::2],
        ["Original cap", "Modified cap"],
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.28, top=0.9, wspace=0.15)
    fig.savefig(
        out, bbox_inches="tight", pad_inches=0.04, metadata={"CreationDate": None}
    )
    plt.close(fig)
    print(f"Common arc length {target:.3f} mm")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    draw(p.parse_args().out)
