"""Compare executed-midpoint deformation and downstream results of the one-tape rule."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def draw(a):
    mids = read(a.mid)
    legacy = read(a.original) + read(a.remaining)
    corrected = [r for r in read(a.connected) if r["method"] == "transport"]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1, 1.12]}
    )
    shades = ("#20697a", "#a74724")
    extent = []
    for cohort, shade in zip(("original", "replication"), shades, strict=True):
        pairs = []
        for rank in range(1, 5):
            for seam in ("underarm", "outer"):
                rows = [
                    r
                    for r in mids
                    if (r["cohort"], int(r["design"]), r["seam"])
                    == (cohort, rank, seam)
                ]
                if len(rows) != 2:
                    raise ValueError("Incomplete midpoint replay")
                x = mean(float(r["measured_mm"]) - float(r["flat_mm"]) for r in rows)
                y = mean(float(r["predicted_mm"]) - float(r["flat_mm"]) for r in rows)
                pairs.append((x, y))
                extent.extend((x, y))
        left.scatter(
            *zip(*pairs, strict=True),
            c=shade,
            s=24,
            label="First four" if cohort == "original" else "Next four",
            alpha=0.86,
        )
    lim = [min(extent) - 1, max(extent) + 1]
    left.plot(lim, lim, "--", c=".45", lw=0.8, zorder=0)
    left.set(
        xlim=lim,
        ylim=lim,
        xlabel="Measured change (mm)",
        ylabel="Predicted change (mm)",
    )
    left.set_aspect("equal")
    left.legend(frameon=False, fontsize=7, loc="upper left")
    positions = np.arange(3)
    for off, rows, color, name in (
        (-0.18, legacy, "#a6aaa9", "Archived reference"),
        (0.18, corrected, shades[0], "Corrected reference"),
    ):
        counts = []
        for cohort, total in zip(
            ("original", "replication", "remaining"), (40, 40, 16), strict=True
        ):
            vals = [int(r["joint"]) for r in rows if r["cohort"] == cohort]
            if len(vals) != total:
                raise ValueError("Incomplete CAD scores")
            counts.append((sum(vals), total))
        bars = right.bar(
            positions + off,
            [n / d * 100 for n, d in counts],
            width=0.34,
            color=color,
            label=name,
        )
        right.bar_label(
            bars, labels=[f"{n}/{d}" for n, d in counts], fontsize=7, padding=2
        )
    right.set_xticks(positions, ["First four", "Next four", "Endpoints"])
    right.set(ylabel="Both CAD tasks passed (%)", ylim=(0, 88))
    right.legend(frameon=False, fontsize=7, loc="upper left")
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=8)
    left.set_title("Sleeve-seam deformation", fontsize=10)
    right.set_title("One measurement per observation", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.output, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("mid", "original", "remaining", "connected", "output"):
        p.add_argument(k, type=Path)
    draw(p.parse_args())
