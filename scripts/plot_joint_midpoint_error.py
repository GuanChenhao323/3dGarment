"""Plot the effect of an unseen sleeve length on a frozen executable response dictionary."""

import argparse
import csv
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def readings(file, *, midpoints):
    values = defaultdict(dict)
    with file.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["rank"] != "5" or row["side"] != "right":
                continue
            if not midpoints and row["group"] != "followup":
                continue
            if midpoints and row["method"] not in ("nearest", "uniform"):
                continue
            key = float(row["length"])
            edition = int(row["source_edition"])
            for label in ("nearest", "uniform") if not midpoints else (row["method"],):
                prefix = "packed_" if label == "uniform" and not midpoints else ""
                arm = (edition, label)
                if arm in values[key]:
                    raise ValueError("Duplicate source action")
                values[key][arm] = max(
                    float(row[prefix + k]) for k in ("edit_mm", "repair_mm")
                )
    expected = {(v, s) for v in (0, 1) for s in ("nearest", "uniform")}
    if len(values) != (16 if midpoints else 17) or any(
        set(r) != expected for r in values.values()
    ):
        raise ValueError("Expected both editions on the complete grid")
    xs = sorted(values)
    return xs, {
        s: [max(values[x][v, s] for v in (0, 1)) for x in xs]
        for s in ("nearest", "uniform")
    }


def draw(reports, output):
    grid, g = readings(reports / "joint_native_message_bounds.csv", midpoints=False)
    mids, m = readings(reports / "joint_native_midpoints.csv", midpoints=True)
    if mids != [(a + b) / 2 for a, b in pairwise(grid)]:
        raise ValueError("Grid and interstitial settings do not match")
    with plt.rc_context(
        {
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    ):
        fig, ax = plt.subplots(figsize=(3.65, 2.4), layout="constrained")
        ax.axhline(3, linewidth=0.8, color="#777777", linestyle="--", zorder=0)
        ax.text(grid[0], 3.12, "3 mm tolerance", color="#555555", fontsize=7)
        ax.scatter(
            grid,
            g["nearest"],
            label="Frozen, original grid",
            marker="o",
            s=20,
            facecolors="white",
            edgecolors="#973d11",
            zorder=3,
        )
        ax.scatter(
            mids,
            m["nearest"],
            label="Frozen, midpoints",
            marker="^",
            s=21,
            color="#973d11",
            zorder=4,
        )
        ax.scatter(
            grid + mids,
            g["uniform"] + m["uniform"],
            label="One byte, all lengths",
            marker="_",
            s=42,
            linewidths=1.3,
            color="#00668a",
            zorder=5,
        )
        ax.set(
            xlabel="Authored left sleeve length (program fraction)",
            ylabel="Maximum error (mm)",
            ylim=(-0.30, 5.85),
        )
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.legend(
            frameon=False,
            loc="upper left",
            fontsize=7,
            handletextpad=0.3,
            borderaxespad=0.35,
        )
        fig.savefig(output)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    draw(args.reports, args.output)
