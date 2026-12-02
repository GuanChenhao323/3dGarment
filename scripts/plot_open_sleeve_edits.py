"""Show paired intermediate coefficient recovery and the coverage of open-set sleeve edits."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def draw(repeats, natural, out):
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(8.1, 3.1),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.25]},
    )
    x = np.arange(8)
    values = {"flat_width": [], "transport_width": []}
    for path in repeats:
        obs = rows(path)
        for rank in range(1, 5):
            for method, series in values.items():
                part = [
                    r for r in obs if r["method"] == method and int(r["rank"]) == rank
                ]
                if len(part) != 6:
                    raise ValueError("Incomplete intermediate cohort")
                series.append(sum(int(r["joint"]) for r in part))
    left.bar(x - 0.18, values["flat_width"], width=0.36, color="#9da9b3", label="Flat")
    left.bar(
        x + 0.18,
        values["transport_width"],
        width=0.36,
        color="#236479",
        label="Drape-corrected",
    )
    left.axvline(3.5, color="0.75", lw=0.7)
    left.set_xticks(x, [f"{g}{i}" for g in ("A", "B") for i in range(1, 5)], fontsize=8)
    left.set_yticks([0, 2, 4, 6])
    left.set_ylim(0, 7.7)
    left.set(
        xlabel="Garment",
        ylabel="Joint passes (six observations)",
        title="Within-design calibration",
    )
    left.legend(frameon=False, ncol=2, loc="upper center", fontsize=8)
    combined = [r for path in natural for r in rows(path)]
    methods = ("nearest", "compatible", "continuous", "shifted_continuous", "supplied")
    bars = []
    for m in methods:
        part = [r for r in combined if r["method"] == m]
        if len(part) != 30:
            raise ValueError("Expected the five registered natural blocks")
        accepted = sum(int(r["accepted"]) for r in part)
        passed = sum(int(r["joint"]) for r in part)
        bars.append([passed, accepted - passed, 30 - accepted])
    base = np.zeros(5)
    for counts, label, color in zip(
        np.array(bars).T,
        ("Pass", "Fail", "Withheld"),
        ("#236479", "#cd7959", "#d9dce0"),
        strict=True,
    ):
        right.barh(range(5), counts, left=base, color=color, label=label, height=0.67)
        for y, (n, start) in enumerate(zip(counts, base, strict=True)):
            if n:
                right.text(
                    start + n / 2,
                    y,
                    str(n),
                    va="center",
                    ha="center",
                    color="white" if label == "Pass" else "#161b21",
                    fontsize=8,
                )
        base += counts
    right.set_yticks(
        range(5),
        (
            "Nearest endpoint",
            "Gated endpoint",
            "Continuous",
            "Donor-corrected",
            "Supplied ratio",
        ),
        fontsize=8,
    )
    right.invert_yaxis()
    right.set_xlim(0, 30)
    right.set_xticks([0, 10, 20, 30])
    right.set(xlabel="Released garments", title="Natural sleeve fullness")
    right.legend(
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        fontsize=8,
    )
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.title.set_fontsize(11)
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repeats", type=Path, nargs=2)
    p.add_argument("natural", type=Path, nargs=5)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    draw(a.repeats, a.natural, a.output)
