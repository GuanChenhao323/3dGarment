"""Show the source-query trigger and its action outcomes on the 24 confirmation designs."""

import argparse
import csv
from pathlib import Path
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def draw(reports, output):
    fam = read(reports / "cap_shared_reach_families_24.csv")
    results = read(reports / "cap_shared_reach_actions_24.csv")
    selections = ("none", "floor_bit", "bisect_1", "bisect_2", "millimetre")
    labels = (
        "No question",
        "At 50 mm?",
        "One interval split",
        "Two splits",
        "Nearest millimetre",
    )
    groups = defaultdict(dict)
    for r in results:
        k = (int(r["rank"]), int(r["setting"]))
        if k in groups[r["policy"]]:
            raise ValueError("Repeated action")
        groups[r["policy"]][k] = int(r["joint"])
    if (
        len(fam) != 24
        or any(r["status"] != "identical" for r in fam)
        or any(len(groups[p]) != 72 for p in selections)
    ):
        raise ValueError(
            "Expected 24 identical-receipt families with three histories each"
        )
    fam.sort(key=lambda r: float(r["repair_separation_lo_mm"]))
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7.25, 2.75), width_ratios=(1.3, 1), layout="constrained"
    )
    for val, marker, col, label in (
        (0, "o", "#666666", "No question"),
        (1, "D", "#006979", "Asked source"),
    ):
        pts = [
            (i + 1, float(r["repair_separation_lo_mm"]))
            for i, r in enumerate(fam)
            if int(r["trigger"]) == val
        ]
        left.scatter(*zip(*pts), color=col, marker=marker, s=22, label=label, zorder=3)
    left.axhline(6, lw=0.75, ls="--", color="#745c47")
    left.text(1, 6.25, "6 mm", fontsize=7, color="#6d5039")
    missed = [
        (i + 1, float(r["repair_separation_lo_mm"]))
        for i, r in enumerate(fam)
        if not int(r["trigger"]) and float(r["repair_separation_lo_mm"]) > 6
    ]
    if len(missed) != 1:
        raise ValueError("Unexpected missed incompatibility")
    left.annotate(
        "Missed query",
        xy=missed[0],
        xytext=(11, 9.6),
        ha="center",
        fontsize=7,
        arrowprops=dict(arrowstyle="->", lw=0.7, color="#444444"),
    )
    left.set(
        xlabel="Designs, ordered by separation",
        ylabel="Target repair separation (mm)",
        xticks=(1, 6, 12, 18, 24),
        xlim=(0, 25),
        ylim=(-0.6, 17),
    )
    left.legend(loc="upper left", frameon=False, fontsize=7, handlelength=0.8)
    counts = [sum(groups[p].values()) for p in selections]
    right.barh(range(5), counts, color=["#7f8588"] + ["#287a83"] * 4, height=0.56)
    for i, num in enumerate(counts):
        right.text(num + 1, i, str(num), va="center", fontsize=8)
    right.set(
        yticks=range(5),
        yticklabels=labels,
        xlim=(0, 73),
        xlabel="Histories passing both tasks (of 72)",
        xticks=(0, 18, 36, 54, 72),
    )
    right.invert_yaxis()
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.xaxis.label.set_size(9)
        ax.yaxis.label.set_size(9)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("output", type=Path)
    draw(**vars(p.parse_args()))
