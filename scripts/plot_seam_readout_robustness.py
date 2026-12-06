"""Plot paired guarantees for a bounded digital reading on the three enrolled garments."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    idx = {
        (r["edition"], r["side"], r["stratum"], r["length"], float(r["radius_mm"])): r
        for r in rows
    }
    if len(rows) != len(idx) or len(idx) != 256:
        raise ValueError("Expected 64 distinct commands at four radii")
    return idx


def run(a):
    fig, axes = plt.subplots(
        1, 3, figsize=(7.4, 2.35), sharey=True, layout="constrained"
    )
    radii = [0, 0.5, 1, 2]
    for ax, (name, title) in zip(
        axes,
        (
            ("followup5", "Development garment"),
            ("initial1", "First transfer garment"),
            ("followup2", "Second transfer garment"),
        ),
        strict=True,
    ):
        old, new = [
            read(a.reports / f"joint_{prefix}_{name}.csv")
            for prefix in ("measured_error", "refined_error")
        ]
        if old.keys() != new.keys() or any(
            old[k][f] != new[k][f]
            for k in old
            for f in ("base_label", "first_label", "last_label")
        ):
            raise ValueError("Source commands or transmitted label ranges differ")
        for table, label, color, marker, ls in (
            (old, "Five-knot inverse", "#965220", "o", "--"),
            (new, "Refined inverse", "#145775", "x", "-"),
        ):
            counts = []
            for radius in radii:
                eligible = [r for k, r in table.items() if k[-1] == radius]
                if len(eligible) != 64:
                    raise ValueError("Missing commands")
                counts.append(sum(int(r["joint_all"]) for r in eligible))
            ax.plot(
                radii,
                counts,
                color=color,
                marker=marker,
                markerfacecolor="none",
                linestyle=ls,
                label=label,
                linewidth=1.5,
            )
        ax.grid(axis="y", color=".87", linewidth=0.65)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set(title=title, xticks=radii, yticks=[40, 48, 56, 64], ylim=(39, 66))
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Guaranteed passes (of 64)", fontsize=9)
    axes[-1].legend(loc="lower left", frameon=False, fontsize=8)
    fig.supxlabel("Digital seam-reading error radius (mm)", fontsize=10)
    fig.savefig(a.output)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("output", type=Path)
    run(p.parse_args())
