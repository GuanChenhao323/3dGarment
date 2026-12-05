"""Plot the verified all-frame digital contact diagnostic for the two-sleeve rounding factorial."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm


def run(source, out):
    with source.open(newline="") as f:
        data = list(csv.DictReader(f))
    methods = {
        "target": "Direct target",
        "left_rounded": "Left only",
        "right_rounded": "Right only",
        "both_rounded": "Both rounded",
    }
    palette = ("#222222", "#0072B2", "#D55E00", "#009E73")
    by = {m: [r for r in data if r["method"] == m] for m in methods}
    frames = np.array([int(r["frame"]) for r in by["target"]])
    if not np.array_equal(frames, np.arange(-1, frames[-1] + 1)) or any(
        [int(r["frame"]) for r in rows] != frames.tolist() for rows in by.values()
    ):
        raise ValueError("Incomplete or mismatched solver replay")
    tracked = np.array([[int(r["tracked_count"]) for r in by[m]] for m in methods])
    fig, (counts, heat) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(6.5, 3.7),
        layout="constrained",
        height_ratios=(1.5, 1),
    )
    for (m, label), color in zip(methods.items(), palette, strict=True):
        counts.plot(
            frames,
            [int(r["cloth_pairs"]) for r in by[m]],
            label=label,
            color=color,
            linewidth=1,
            alpha=0.85,
        )
    counts.set(yscale="symlog", ylabel="All intersecting pairs")
    counts.set_yticks([0, 1, 5, 20, 100], ["0", "1", "5", "20", "100"])
    counts.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=4, fontsize=8
    )
    counts.grid(axis="y", alpha=0.23)
    max_count = int(tracked.max())
    cmap = plt.get_cmap("Blues", max_count + 1)
    im = heat.imshow(
        tracked,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        norm=BoundaryNorm(np.arange(-0.5, max_count + 1.5), cmap.N),
        extent=(frames[0] - 0.5, frames[-1] + 0.5, len(methods) - 0.5, -0.5),
    )
    heat.set_yticks(range(len(methods)), list(methods.values()), fontsize=8)
    heat.set(xlabel="Native solver frame", ylabel="Final-pair set")
    cb = fig.colorbar(im, ax=heat, pad=0.02, shrink=0.94)
    cb.set_ticks([0, max_count // 2, max_count])
    cb.set_label("Pairs", fontsize=8)
    for ax in (counts, heat):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.source, a.out)
