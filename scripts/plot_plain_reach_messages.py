"""Plot source messages and downstream repair errors for the six controlled drafts."""

import argparse
import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(source, output):
    with source.open() as f:
        rows = list(csv.DictReader(f))

    def data(policy):
        pts = sorted(
            (r for r in rows if r["policy"] == policy),
            key=lambda x: float(x["plain_mm"]),
        )
        if len(pts) != 6:
            raise ValueError("Expected six drafts")
        return pts

    one = data("bisect_1")
    x = np.array([float(r["plain_mm"]) for r in one])
    if not np.allclose(x, np.arange(50, 61, 2), atol=0.001):
        raise ValueError("Different source dimensions")
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(7.6, 2.9), width_ratios=(1, 1.45), layout="constrained"
    )
    vals = [int(r["message"]) for r in one]
    for i, (name, bits) in enumerate(
        (("Floor?", [int(abs(v - 50) < 0.001) for v in x]), ("Upper half?", vals))
    ):
        for v, bit in zip(x, bits):
            a.text(
                v,
                i,
                str(bit),
                ha="center",
                va="center",
                fontsize=10,
                color="#134f5c" if bit else "#444444",
            )
    a.axvspan(51, 60.9, color="#e8eff2", zorder=-2)
    a.set(
        xlim=(49.1, 60.9),
        ylim=(-0.65, 1.65),
        yticks=(0, 1),
        yticklabels=("At floor?", "Upper half?"),
        xticks=x,
    )
    a.set_title("Answer from the source", fontsize=10)
    a.set_xlabel("Plain-reference reach (mm)")
    a.tick_params(length=0)
    for policy, label, marker, color in (
        ("floor_bit", "Floor question", "o", "#963b33"),
        ("bisect_1", "One interval split", "s", "#00677a"),
        ("bisect_2", "Two splits", "^", "#66649c"),
        ("millimetre", "Rounded dimension", "x", "#373737"),
    ):
        b.plot(
            x,
            [float(r["repair_mm"]) for r in data(policy)],
            label=label,
            marker=marker,
            lw=1.3,
            ms=4,
            color=color,
        )
    b.axhline(3, color="#777777", lw=0.8, ls="--")
    b.text(59.9, 3.12, "3 mm", ha="right", fontsize=7, color="#555555")
    b.set(
        xlim=(49.5, 60.5),
        ylim=(0, 5.8),
        xticks=x,
        xlabel="Plain-reference reach (mm)",
        ylabel="Repair error bound (mm)",
    )
    b.set_title("Resulting cutting contour", fontsize=10)
    b.legend(
        loc="upper right", fontsize=7, frameon=True, handlelength=1.4, borderpad=0.3
    )
    for ax in (a, b):
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "output"):
        p.add_argument(arg, type=Path)
    draw(**vars(p.parse_args()))
