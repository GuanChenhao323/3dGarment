"""Plot material hem distances for each of the six cuts in the registered assembly comparison."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

METHODS = (
    ("received_prediction", "Prediction, damaged"),
    ("received_five", "Prediction + 5 bits, damaged"),
    ("archived_prediction", "Prediction, repaired"),
    ("archived_five", "Prediction + 5 bits, repaired"),
    ("archived_training_rule", "Training rule, repaired"),
    ("archived_given", "Exact reach, repaired"),
)


def main():
    root = Path(__file__).resolve().parents[1]
    with (root / "reports/published_sleeve_assembly_landmarks.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(5.3, 2.9))
    for i, (method, _) in enumerate(METHODS):
        group = [r for r in rows if r["method"] == method]
        assert len(group) == 4
        x = np.asarray([float(r["hem_mm"]) for r in group])
        ok = all(int(r["valid_pair"]) for r in group)
        color = "#25665e" if ok else "#a24826"
        ax.plot([x.min(), x.max()], [i, i], color=color, lw=1.6)
        ax.scatter(
            x,
            i + np.linspace(-0.12, 0.12, 4),
            s=16,
            facecolor="white",
            edgecolor=color,
            lw=0.75,
        )
        ax.scatter(x.mean(), i, s=27, color=color, marker="D", zorder=4)
    ax.set_yticks(range(len(METHODS)), [n for _, n in METHODS], fontsize=8)
    ax.set_xlim(0, 30)
    ax.set_ylim(5.55, -0.55)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_xlabel("Distance to target hem (mm)", fontsize=9)
    ax.grid(axis="x", alpha=0.16)
    handles = [
        Line2D([], [], marker="D", ls="none", color=c, markersize=5, label=t)
        for c, t in (("#25665e", "Contact-free"), ("#a24826", "Contacts detected"))
    ]
    fig.legend(handles=handles, loc="lower right", frameon=False, ncol=2, fontsize=8)
    fig.subplots_adjust(left=0.35, bottom=0.31, top=0.96, right=0.98)
    fig.savefig(
        root / "paper/published_hem_transfer.pdf",
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
