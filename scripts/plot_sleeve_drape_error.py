"""Plot observed and counterfactual fullness errors for the same sewing patterns."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODES = ("baseline", "exact_surface", "paired_offset_only", "paired_offset_and_exact")
LABELS = (
    "Rounded surface",
    "Exact surface",
    "Known offset, rounded",
    "Known offset, exact",
)


def load(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    designs = sorted({int(r["rank"]) for r in rows})
    groups = []
    for mode in MODES:
        part = sorted(
            (r for r in rows if r["mode"] == mode), key=lambda r: int(r["rank"])
        )
        if [int(r["rank"]) for r in part] != designs:
            raise ValueError("Unpaired designs")
        groups.append(part)
    return groups


def plot(paths, out):
    groups = [load(p) for p in paths]
    fig, (ax, bx) = plt.subplots(
        1,
        2,
        figsize=(7, 2.85),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.2]},
    )
    for group, label, marker, color in zip(
        groups,
        ("24-design block", "8-design block"),
        ("o", "^"),
        ("#147b79", "#9e4b32"),
        strict=True,
    ):
        rows = group[0]
        x = [float(r["drape_offset"]) for r in rows]
        y = [float(r["choice"]) - float(r["truth"]) for r in rows]
        ax.scatter(
            x, y, s=26, facecolors="none", edgecolors=color, marker=marker, label=label
        )
    bounds = np.array(
        [min(*ax.get_xlim(), *ax.get_ylim()), max(*ax.get_xlim(), *ax.get_ylim())]
    )
    ax.plot(bounds, bounds, ls="--", lw=0.8, color="#777777", zorder=0)
    ax.set(
        xlim=bounds,
        ylim=bounds,
        aspect="equal",
        xlabel="Drape contribution to fullness error",
        ylabel="Total signed fullness error",
    )
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7, frameon=False)
    for index, (group, color) in enumerate(
        zip(groups, ("#147b79", "#9e4b32"), strict=True)
    ):
        for j, rows in enumerate(group):
            n = len(rows)
            count = sum(int(r["joint"]) for r in rows)
            pos = j + (index - 0.5) * 0.34
            bx.barh(pos, count / n, height=0.3, color=color)
            bx.text(count / n + 0.018, pos, f"{count}/{n}", va="center", fontsize=7)
    bx.set(
        yticks=np.arange(4),
        yticklabels=LABELS,
        xlim=(0, 1.2),
        xticks=[0, 0.5, 1],
        xlabel="Fraction passing both CAD tasks",
    )
    bx.invert_yaxis()
    bx.tick_params(labelsize=8)
    for a in (ax, bx):
        a.spines[["right", "top"]].set_visible(False)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path, nargs=2)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    plot(a.sources, a.out)
