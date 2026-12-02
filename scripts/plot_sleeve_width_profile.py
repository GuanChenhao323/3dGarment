"""Show a traced wrong repair and all three interior targets on the two four-garment cohorts."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare_sleeve_width_profiles import RATIOS, rows, rounded


def draw(reports, output):
    scores = [
        r
        for r in rows(reports / "cap_width_profile_five.csv")
        if r["model"] == "draped" and r["step"] == "5"
    ]
    case = next(
        r
        for r in scores
        if r["method"] == "absolute"
        and r["original_choice"]
        and r["original_joint"] == "0"
        and r["joint"] == "1"
    )
    data = sorted(
        [
            r
            for r in rows(reports / f"cap_site_bank_{case['cohort']}.csv")
            if all(r[k] == case[k] for k in ("rank", "truth", "repeat"))
        ],
        key=lambda r: float(r["site"]),
    )
    if len(data) != 7:
        raise ValueError("Missing stations in the traced case")
    blue, orange = "#19698b", "#ab4d22"
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 2.65), layout="constrained")
    left.axhspan(-2.5, 2.5, color="#eeeeee")
    left.axhline(0, color="#555555", linewidth=0.7)
    for value, label, color, marker in (
        (case["truth"], "Authored", blue, "o"),
        (case["original_choice"], "Single-site choice", orange, "s"),
    ):
        i = RATIOS.index(float(value))
        diff = [
            rounded(float(r["measured_mm"]), 5) - float(r[f"draped_{i}"]) for r in data
        ]
        left.plot(
            range(1, 8),
            diff,
            marker=marker,
            ms=4,
            color=color,
            lw=1.4,
            label=f"{label} ({value})",
        )
    left.set(
        xticks=range(1, 8),
        xlabel="Distance from sleeve cap (eighths)",
        ylabel="Readout minus prediction (mm)",
        title="One recovered sleeve",
    )
    left.legend(frameon=False, fontsize=7, loc="best")
    for group, style, color in (
        ("original", "-o", blue),
        ("replication", "--s", orange),
    ):
        for j, method in enumerate(("proximal", "absolute")):
            sub = [r for r in scores if r["cohort"] == group and r["method"] == method]
            if len(sub) != 24:
                raise ValueError("Cohort changed")
            counts = [
                sum(int(r["joint"]) for r in sub if float(r["truth"]) == ratio)
                for ratio in (1.05, 1.10, 1.15)
            ]
            x = [v + (-0.1 if group == "original" else 0.1) for v in range(3)]
            right.plot(
                x,
                counts,
                style if j else style[-1],
                color=color,
                ms=5,
                markerfacecolor=color if j else "white",
                lw=1.3,
                label=("Group A" if group == "original" else "Group B")
                + (" / seven" if j else " / one"),
            )
    right.set(
        xticks=(0, 1, 2),
        xticklabels=("1.05", "1.10", "1.15"),
        xlim=(-0.4, 2.4),
        ylim=(-0.2, 8.5),
        yticks=(0, 2, 4, 6, 8),
        xlabel="Authored fullness",
        ylabel="Joint passes (of 8)",
        title="One or seven stations",
    )
    right.legend(frameon=False, ncol=2, fontsize=6.8, loc="lower center")
    for ax in (left, right):
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.title.set_fontsize(10)
        ax.xaxis.label.set_fontsize(9)
        ax.yaxis.label.set_fontsize(9)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    draw(a.reports, a.output)
