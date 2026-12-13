"""Plot illustrative, synthetic admissible lengths and aggregate feasibility counts."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def figure():
    with (ROOT / "reports/allocation_capacity.csv").open(encoding="utf-8") as f:
        data = {r["method"]: r for r in csv.DictReader(f) if r["support"] == "other"}
    methods = ("free", "orthogonal", "outline")
    assert all(int(data[k]["eligible"]) == 62 for k in methods)
    navy = "#172E45"
    teal = "#007B72"
    rust = "#B34523"
    grey = "#586977"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "svg.fonttype": "none",
            "svg.hashsalt": "material-1212",
            "text.color": navy,
            "axes.labelcolor": navy,
            "xtick.color": grey,
            "ytick.color": grey,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.7, 4.6))
    fig.subplots_adjust(left=0.076, right=0.976, top=0.751, bottom=0.215, wspace=0.29)
    fig.text(
        0.038,
        0.92,
        "Satisfying a predicted ratio can leave the reference out of reach",
        weight="bold",
        fontsize=17,
    )
    fig.text(
        0.038, 0.854, "A    One donor, two possible ratios", weight="bold", fontsize=12
    )
    fig.text(0.55, 0.854, "B    Feasible designs at 10 mm", weight="bold", fontsize=12)
    x = np.linspace(85, 145, 181)
    for ratio, color, name in (
        (1.25, teal, "Predicted   1.25"),
        (1.65, rust, "Reference   1.65"),
    ):
        y = x / ratio
        a.fill_between(x, y - 3, y + 3, color=color, alpha=0.22, linewidth=0)
        a.plot(x, y, color=color, lw=2)
        a.text(88, 89 if ratio < 1.5 else 43, name, color=color, weight="bold")
    a.set(
        xlabel="Donor length (mm)",
        ylabel="Receiver length (mm)",
        xlim=(85, 145),
        ylim=(38, 125),
    )
    a.set_xticks([85, 100, 115, 130, 145])
    names = ["Own rules", "Reference", "Both together"]
    for j, (k, label, c) in enumerate(
        zip(
            methods,
            ("Free", "Orthogonal", "Outline"),
            (grey, "#365D98", "#976123"),
            strict=True,
        )
    ):
        counts = [
            int(data[k][h]) for h in ("own_possible", "possible", "joint_possible")
        ]
        bars = b.bar(
            np.arange(3) + (j - 1) * 0.242, counts, width=0.215, color=c, label=label
        )
        b.bar_label(bars, padding=2, fontsize=10)
    b.set_xticks(range(3), names)
    b.set_ylim(0, 72)
    b.set_yticks([0, 15, 30, 45, 62])
    b.set_ylabel("Designs out of 62")
    b.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.165),
        ncol=3,
        frameon=False,
        handlelength=1.1,
        columnspacing=1.4,
    )
    for ax in (a, b):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#89969D")
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", color="#E1E6EB", lw=0.7)
        ax.set_axisbelow(True)
    fig.text(
        0.038,
        0.044,
        "Synthetic lengths. Shading marks the ±3 mm tolerance.",
        color=grey,
        fontsize=9.5,
    )
    fig.text(
        0.55,
        0.044,
        "Fixed initial matches. Feasibility excludes cutting and draping.",
        color=grey,
        fontsize=9.5,
    )
    return fig


if __name__ == "__main__":
    path = ROOT / "paper/allocation_capacity.svg"
    figure().savefig(path, metadata={"Date": None})
    cleaned = "\n".join(line.rstrip() for line in path.read_text("utf8").splitlines())
    path.write_bytes((cleaned + "\n").encode("utf8"))
