"""Plot the registered sparse corruption model and its held-out editing consequences."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from summarize_sparse_intent_marks import read


def plot(a):
    rows = read(a.capacity)
    with plt.rc_context(
        {
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        fig, (left, right) = plt.subplots(
            1,
            2,
            figsize=(7.0, 2.85),
            layout="constrained",
            gridspec_kw={"width_ratios": [1, 1.3]},
        )
        labels = ("Plain", "Left", "Right", "Both")
        levels = np.asarray(
            [
                [0 if (s ^ r) == 3 else (1 if s == r else 2) for r in range(4)]
                for s in range(4)
            ]
        )
        left.imshow(
            levels,
            cmap=ListedColormap(["#fafafa", "#d2e7e1", "#c6d7e6"]),
            vmin=0,
            vmax=2,
        )
        for s in range(4):
            for r in range(4):
                change = s ^ r
                left.text(
                    r,
                    s,
                    {0: "keep", 1: "L", 2: "R", 3: "—"}[change],
                    ha="center",
                    va="center",
                    color="#25323c" if change != 3 else "#aaaaaa",
                )
        left.set(
            xticks=range(4),
            xticklabels=labels,
            yticks=range(4),
            yticklabels=labels,
            xlabel="Received sleeve state",
            ylabel="Original sleeve state",
        )
        left.set_title("One sleeve can change", fontsize=9)
        for x in (0.5, 1.5, 2.5):
            left.axhline(x, color="white", lw=1)
            left.axvline(x, color="white", lw=1)
        right.set_title("Repair and edit both pass", fontsize=9)
        for name, label, offset, color in (
            ("symmetric_receipts", "Symmetric receipts", -0.18, "#429180"),
            ("all_receipts", "All receipts", 0.18, "#41678a"),
        ):
            group = [r for r in rows if r["receipts"] == name]
            for n in range(1, 5):
                batch = [r for r in group if int(r["symbols"]) == n]
                if len(batch) != 8 or len({(r["rank"], r["half"]) for r in batch}) != 8:
                    raise ValueError("Missing garment-length groups")
                total = sum(int(r["commands"]) for r in batch)
                observed = 100 * sum(int(r["achieved"]) for r in batch) / total
                upper = 100 * sum(int(r["upper"]) for r in batch) / total
                right.bar(n + offset, observed, width=0.30, color=color)
                right.plot(
                    [n + offset - 0.15, n + offset + 0.15],
                    [upper, upper],
                    color="#151b20",
                    lw=1.5,
                )
        right.set(
            xticks=range(1, 5),
            xlabel="Available source symbols",
            ylabel="Commands passing (%)",
            ylim=(0, 110),
            yticks=(0, 25, 50, 75, 100),
        )
        fig.legend(
            handles=[
                Patch(color="#429180", label="Symmetric receipts"),
                Patch(color="#41678a", label="All receipts"),
                plt.Line2D(
                    [], [], color="#151b20", lw=1.5, label="Conflict upper bound"
                ),
            ],
            loc="outside lower center",
            ncols=3,
            frameon=False,
        )
        fig.savefig(a.output, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capacity", type=Path)
    p.add_argument("output", type=Path)
    plot(p.parse_args())
