"""Plot a wrist-limited drafting example and the measured native width errors."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(table, out):
    with table.open() as f:
        rows = list(csv.DictReader(f))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7, 2.7), layout="constrained")
    r = np.linspace(1.85, 2.9, 220)
    for c, style, color, label in [
        (1.0, "-", "#265380", "Source"),
        (0.9, "--", "#a54820", "After −10%"),
    ]:
        ax.plot(r, np.maximum(160, 352 / (r * c)), style, color=color, label=label)
        for q in (2.25, 2.65):
            ax.plot(q, max(160, 352 / (q * c)), marker="o", ms=4, color=color)
    ax.set(
        xlabel="Authored fullness factor",
        ylabel="Cuff circumference (mm)",
        title="A. Same cut, different edit",
    )
    ax.legend(frameon=False, fontsize=8)
    budgets = sorted({int(x["bits"]) for x in rows})
    worst = [
        max(float(x["max_response_error_mm"]) for x in rows if int(x["bits"]) == b)
        for b in budgets
    ]
    bx.plot(budgets, worst, "o-", color="#265380", lw=1.8, ms=5)
    bx.axhline(3, color="#a54820", ls="--", lw=1)
    bx.text(
        0.96,
        3.25,
        "3 mm",
        ha="right",
        va="bottom",
        color="#86401e",
        fontsize=8,
        transform=bx.get_yaxis_transform(),
    )
    bx.set(
        xticks=budgets,
        ylim=(0, max(worst) * 1.13),
        xlabel="Bits for the edit response",
        ylabel="Worst width error (mm)",
        title="B. Native redraft comparison",
    )
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=8)
        a.title.set_fontsize(10)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    draw(a.table, a.out)
