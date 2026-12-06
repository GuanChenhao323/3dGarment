"""Plot measured target separation and downstream CAD errors for the ordered edits."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def draw(reports, output):
    stages = read(reports / "gather_edit_sequence_witness.csv")
    if [r["stage"] for r in stages] != ["repair", "reduce", "increase"]:
        raise ValueError("Incomplete target trajectory")
    scores = read(reports / "gather_edit_sequence_diagnostic.csv")
    methods = ("endpoint", "center", "split")
    sources = sorted({float(r["source"]) for r in scores})
    records = {(r["method"], float(r["source"])): r for r in scores}
    if len(scores) != 24 or set(records) != {(m, q) for m in methods for q in sources}:
        raise ValueError("Expected all diagnostic sources and codecs")
    with plt.rc_context(
        {
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlelocation": "left",
        }
    ):
        fig, (left, right) = plt.subplots(
            1,
            2,
            figsize=(7.1, 2.1),
            gridspec_kw={"width_ratios": [1, 2.15]},
            layout="constrained",
        )
        gaps = [float(r["placed_mm"]) for r in stages]
        left.bar(range(3), gaps, color=["#84919a", "#84919a", "#294f67"], width=0.62)
        for i, mm in enumerate(gaps):
            left.text(i, mm + 0.8, f"{mm:.2f}", ha="center", fontsize=7)
        left.axhline(6, color="#8e432b", linestyle="--", linewidth=0.9)
        left.text(-0.38, 7.4, "6 mm", fontsize=7, color="#803b25")
        left.set(
            xticks=[0, 1, 2],
            xticklabels=["Repair", "Reduce", "Increase"],
            ylim=(0, 32),
            ylabel="Distance (mm)",
            title="Distance between correct targets",
        )
        left.tick_params(axis="x", length=0)
        flags = np.array(
            [[int(records[m, q]["increase_pass"]) for q in sources] for m in methods]
        )
        right.imshow(
            flags,
            aspect="auto",
            vmin=0,
            vmax=1,
            cmap=ListedColormap(["#aa493a", "#e1f0e9"]),
        )
        for j, m in enumerate(methods):
            for i, q in enumerate(sources):
                mm = float(records[m, q]["increase_placed_mm"])
                right.text(
                    i,
                    j,
                    f"{mm:.1f}",
                    ha="center",
                    va="center",
                    fontsize=7.6,
                    color="#162d32" if flags[j, i] else "white",
                )
        right.set(
            xticks=range(len(sources)),
            xticklabels=[f"{q:.3f}" for q in sources],
            yticks=range(3),
            yticklabels=["Endpoint", "Center", "Split at 1.05"],
            xlabel="Original fullness",
            title="Placed error after the selective increase (mm)",
        )
        right.tick_params(length=0, labelsize=7.5)
        for spine in right.spines.values():
            spine.set_visible(False)
        fig.savefig(output, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    draw(a.reports, a.output)
