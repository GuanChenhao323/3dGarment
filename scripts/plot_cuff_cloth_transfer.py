"""Plot the change in upper cuff seam distance for each registered garment."""

import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import mean

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def paired_changes(rows, rank, phase):
    subset = [r for r in rows if int(r["rank"]) == rank and r["phase"] == phase]
    base = ("interval", "interval_repeat")
    mirror = ("interval_mirror", "interval_mirror_repeat")
    refs = ("repeat", "repeat2")
    scores = {}
    for arm, ref in product(base + mirror, refs):
        run = [r for r in subset if r["arm"] == arm and r["reference"] == ref]
        if len(run) != 4 or len({(r["side"], r["half"]) for r in run}) != 4:
            raise ValueError("Missing paired upper curves")
        scores[arm, ref] = mean(float(r["curve_mm"]) for r in run)
    return np.array(
        [scores[m, r] - scores[b, r] for m, b, r in product(mirror, base, refs)]
    )


def render(path, out):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    ranks = [12, 16, 41, 93, 101, 112, 122, 126]
    fig, ax = plt.subplots(figsize=(3.45, 2.6), layout="constrained")
    ax.axvline(0, color="#647076", lw=0.8)
    for idx, rank in enumerate(ranks):
        initial = paired_changes(rows, rank, "initial").mean()
        final = paired_changes(rows, rank, "final")
        ax.hlines(idx, final.min(), final.max(), color="#28677b", lw=1)
        ax.scatter(
            final.mean(),
            idx,
            color="#28677b",
            s=19,
            label="After draping" if idx == 0 else None,
        )
        ax.scatter(
            initial,
            idx - 0.19,
            marker="D",
            color="#b65025",
            s=17,
            label="Initial assembly" if idx == 0 else None,
        )
    ax.set_yticks(np.arange(len(ranks)), labels=list(map(str, ranks)))
    ax.invert_yaxis()
    ax.set(xlabel="Change in upper-seam distance (mm)", ylabel="Design rank")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.legend(loc="lower right", fontsize=7.5, frameon=False)
    fig.savefig(out, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("figure", type=Path)
    a = p.parse_args()
    render(a.trace, a.figure)
