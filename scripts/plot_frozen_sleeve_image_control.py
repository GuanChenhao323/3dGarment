"""Show frozen declarations for paired papers with identical intended garment images."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(source, out):
    with source.open(newline="") as f:
        data = {(r["block"], r["rank"], r["view"]): r for r in csv.DictReader(f)}
    keys = sorted(
        {(b, n) for b, n, _ in data},
        key=lambda k: float(data[k[0], k[1], "redraft"]["truth"]),
    )
    if len(keys) != 43:
        raise ValueError("Expected all 43 registered designs")
    x = np.arange(1, len(keys) + 1)
    fig, axes = plt.subplots(
        1, 2, figsize=(7.1, 2.65), layout="constrained", sharex=True, sharey=True
    )
    for ax, view, title in zip(
        axes,
        ("redraft", "received"),
        ("Intact native paper", "Same image, excess-fullness paper"),
        strict=True,
    ):
        rows = [data[b, n, view] for b, n in keys]
        truths = [float(r["truth"]) for r in rows]
        lo, hi = ([float(r[k]) for r in rows] for k in ("uncapped_lo", "uncapped_hi"))
        ax.vlines(x, lo, hi, color="#287d82", alpha=0.7, lw=1)
        ax.scatter(x, hi, color="#287d82", s=10, label="Model interval or point")
        ax.plot(x, truths, color="#9b412b", lw=1.3, label="Authored fullness")
        if view == "received":
            ax.axhline(1.2, color="#555", ls="--", lw=0.75, zorder=0)
        ax.set(
            title=title,
            xlabel="Design, sorted by authored fullness",
            xticks=[1, 10, 20, 30, 43],
            ylim=(0.990, 1.216),
        )
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Sleeve fullness ratio")
    axes[1].legend(loc="lower right", fontsize=7, frameon=False)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    plot(a.source, a.out)
