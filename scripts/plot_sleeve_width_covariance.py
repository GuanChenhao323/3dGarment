"""Show donor deformation correlation and held-out CAD repair and edit outcomes."""

import argparse
import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def values(s):
    return np.asarray([float(x) for x in s.split("|")])


def run(reports, out):
    original = {r["block"] for r in rows(reports / "cap_hem_sewn_original.csv")}
    residuals = []
    for b in sorted(original):
        items = rows(reports / f"cap_profile_release_{b}.csv")
        parts = {
            source: {
                r["rank"]: r
                for r in items
                if r["source"] == source
                and r["method"] == "absolute"
                and r["step"] == "0"
            }
            for source in ("geo_flat", "geo_surface")
        }
        if parts["geo_flat"].keys() != parts["geo_surface"].keys():
            raise ValueError("Mismatched donor readings")
        for rank, flat in parts["geo_flat"].items():
            scale = 0.5 * (values(flat["low_mm"]) + values(flat["high_mm"]))
            residuals.append(
                (
                    values(parts["geo_surface"][rank]["widths_mm"])
                    - values(flat["widths_mm"])
                )
                / scale
            )
    if len(residuals) != 30:
        raise ValueError("Expected the 30 calibration donors")
    first = [
        r
        for r in rows(reports / "cap_width_covariance_transfer.csv")
        if r["split"] == "previous_holdout"
    ]
    second = rows(reports / "cap_width_covariance_official_test.csv")
    fig, (ax, bars) = plt.subplots(
        1,
        2,
        figsize=(7.25, 2.7),
        gridspec_kw={"width_ratios": [1.0, 1.35]},
        layout="constrained",
    )
    im = ax.imshow(
        np.corrcoef(np.asarray(residuals).T),
        vmin=-1,
        vmax=1,
        cmap="RdBu_r",
        origin="lower",
    )
    ax.set(
        xticks=range(7),
        yticks=range(7),
        xticklabels=range(1, 8),
        yticklabels=range(1, 8),
        xlabel="Station (eighths from cap)",
        ylabel="Station (eighths from cap)",
        title="Correlation of width errors",
    )
    fig.colorbar(im, ax=ax, shrink=0.68, ticks=[-1, 0, 1])
    methods = ("both", "absolute", "mean", "diagonal", "full")
    x = np.arange(len(methods))
    for i, (group, n, color, label) in enumerate(
        (
            (first, 13, "#8bb8c7", "Validation (13)"),
            (second, 12, "#236583", "Official test (12)"),
        )
    ):
        counts = []
        for rule in methods:
            records = [r for r in group if r["rule"] == rule]
            if len(records) != n:
                raise ValueError("Incomplete paired results")
            counts.append(sum(int(r["joint"]) for r in records))
        centers = x + (i - 0.5) * 0.38
        bars.bar(centers, counts, width=0.36, color=color, label=label)
        for loc, count in zip(centers, counts):
            bars.text(loc, count + 0.22, str(count), ha="center", fontsize=7)
    bars.set(
        xticks=x,
        xticklabels=["2 raw", "7 raw", "Mean", "Diagonal", "Full"],
        ylim=(0, 14),
        yticks=[0, 3, 6, 9, 12],
        ylabel="Garments passing both tasks",
        title="Repair followed by +10% edit",
    )
    bars.legend(frameon=False, fontsize=7, loc="upper left")
    bars.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.reports, a.output)
