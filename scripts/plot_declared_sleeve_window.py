"""Plot source declaration accuracy and complete CAD outcomes on the same 41-design crossover."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(source, out):
    with source.open(newline="") as f:
        rows = {r["method"]: r for r in csv.DictReader(f)}
    labels = {
        "received_only": "Receipt only",
        "paper_class": "Read repaired cut",
        "old_code": "Original code",
        "fine": "Fine source ruler",
        "guarded": "Ruler + query",
        "declared": "Source declaration",
    }
    if rows.keys() != labels.keys():
        raise ValueError("Expected six policies")
    fig, axs = plt.subplots(
        1, 2, sharey=True, figsize=(3.45, 2.25), layout="constrained"
    )
    for ax, col, total, title, color in zip(
        axs,
        ["correct_class", "all_four_designs"],
        ["handoffs", "designs"],
        ["Correct action", "Full design pass"],
        ["#31666a", "#98462a"],
        strict=True,
    ):
        scale = int(next(iter(rows.values()))[total])
        for j, k in enumerate(labels):
            r = rows[k]
            if int(r[total]) != scale:
                raise ValueError("Different denominators")
            val = int(r[col])
            ax.plot([0, val], [j, j], color=color, lw=2, solid_capstyle="round")
            ax.plot(val, j, "o", color=color, ms=3)
            ax.annotate(
                str(val),
                (val, j),
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                fontsize=7,
            )
        ax.set(
            xlim=(-0.04 * scale, 1.28 * scale),
            xticks=[0, scale],
            xlabel=f"out of {scale}",
            title=title,
        )
        ax.title.set_fontsize(8)
        ax.xaxis.label.set_size(7)
        ax.tick_params(axis="both", labelsize=7, length=2)
        ax.tick_params(axis="y", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axs[0].set_yticks(range(len(labels)), labels.values())
    axs[0].set_ylim(len(labels) - 0.5, -0.55)
    fig.savefig(out, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    plot(a.summary, a.output)
