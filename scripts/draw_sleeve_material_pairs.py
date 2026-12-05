"""Plot same-coordinate paired drape results from the registered aggregate ledger."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def draw(source, output):
    with source.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if r["status"] == "overlap"]
    ys = np.arange(len(rows), dtype=float)
    for i in range(1, len(rows)):
        if rows[i]["rank"] != rows[i - 1]["rank"]:
            ys[i:] += 0.65
    fig, axes = plt.subplots(1, 2, figsize=(6.25, 3.05), sharey=True)
    for ax, unit, title in zip(
        axes,
        ("mm", "deg"),
        ("Position error (mm)", "Plane-angle error (degrees)"),
        strict=True,
    ):
        for i, (y, r) in enumerate(zip(ys, rows, strict=True)):
            x1, x2 = (float(r[k + "_" + unit]) for k in ("base", "exchange"))
            ax.plot([x1, x2], [y, y], color="#737b84", lw=1.0)
            ax.plot(
                x1,
                y,
                marker="o",
                markersize=5,
                markerfacecolor="white",
                markeredgecolor="#262a30",
            )
            ax.plot(
                x2, y, marker="x", markersize=6, markeredgewidth=1.5, color="#086a96"
            )
            if i and rows[i - 1]["rank"] != r["rank"]:
                ax.axhline((ys[i - 1] + y) / 2, color="#d0d4d7", lw=0.75)
        ax.set_xlabel(title, fontsize=9)
        ax.set_xlim(left=0)
        ax.grid(axis="x", alpha=0.18)
        ax.tick_params(length=2, labelsize=8)
        for key in ("top", "right", "left"):
            ax.spines[key].set_visible(False)
    labels = [
        f"{r['rank']}   {r['stage'].title()} {r['side'][0].upper()}   {100 * float(r['coverage']):.0f}%"
        for r in rows
    ]
    axes[0].set_yticks(ys, labels)
    axes[0].invert_yaxis()
    axes[0].set_title("Common reference material", loc="left", fontsize=9)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color="#262a30",
                marker="o",
                markerfacecolor="white",
                ls="none",
                label="Base record",
            ),
            Line2D(
                [], [], color="#086a96", marker="x", ls="none", label="Refined record"
            ),
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    fig.subplots_adjust(left=0.255, right=0.985, top=0.89, bottom=0.27, wspace=0.16)
    fig.savefig(
        output, bbox_inches="tight", pad_inches=0.025, metadata={"CreationDate": None}
    )
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    draw(a.scores, a.out)
