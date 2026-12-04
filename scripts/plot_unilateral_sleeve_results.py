"""Plot flat-input ambiguity and template-free repair evidence on the registered sleeve cohort."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(p):
    with p.open(newline="") as stream:
        return list(csv.DictReader(stream))


def plot(a):
    col = {
        (r["rank"], r["enrollment"], r["gathered_side"], r["operation"]): r
        for r in read(a.collisions)
    }
    ids = {(n, h) for n, h, s, o in col}
    distances = []
    for n, h in sorted(ids):
        repair, edit = (col[n, h, "left", op] for op in ("repair", "edit"))
        for op in ("repair", "edit"):
            l, r = (col[n, h, side, op] for side in ("left", "right"))
            for field in ("same_flat_native_sorted", "rigid_common_lower_mm"):
                if l[field] != r[field]:
                    raise ValueError("Different bounds for the two damage directions")
        if repair["same_flat_native_sorted"] == "1":
            distances.append(
                (
                    float(repair["rigid_common_lower_mm"]),
                    float(edit["rigid_common_lower_mm"]),
                )
            )
    if not distances:
        raise ValueError("No complete flat-record collisions")
    distances.sort(key=lambda pair: pair[1])
    grades = {
        (r["damage"], r["method"]): r for r in read(a.summary) if r["subset"] == "all"
    }
    colors = ("#4b7087", "#bf6438")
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
            figsize=(7.0, 2.45),
            layout="constrained",
            gridspec_kw={"width_ratios": [1.08, 1]},
        )
        x = np.arange(1, len(distances) + 1)
        low, high = np.asarray(distances).T
        left.vlines(x, low, high, color="#a9acae", lw=1.4)
        for y, c, m, label in (
            (low, colors[0], "o", "Repair"),
            (high, colors[1], "s", "Later edit"),
        ):
            left.scatter(x, y, color=c, marker=m, s=22, label=label, zorder=3)
        left.axhline(3, ls="--", color="#555555", lw=0.9, label="3 mm tolerance")
        left.set(
            title="Identical flat inputs",
            ylabel="Lower bound on worst error (mm)",
            xlabel="Designs ordered by edit bound",
            xticks=[1, (len(x) + 1) // 2, len(x)],
            ylim=(0, max(high) * 1.24),
        )
        left.legend(
            frameon=False,
            ncol=2,
            fontsize=7,
            loc="upper left",
            columnspacing=0.9,
            handletextpad=0.3,
        )
        x = np.arange(3)
        for i, (m, label) in enumerate(
            (
                ("received_ruler", "Received paper"),
                ("query_when_split", "Ask on disagreement"),
            )
        ):
            rs = [grades[d, m] for d in ("intact", "unilateral", "bilateral")]
            if any(int(r["designs"]) != len(ids) for r in rs):
                raise ValueError("Figure cohorts differ")
            nums = [int(r["design_joint"]) for r in rs]
            bars = right.bar(
                x + (i - 0.5) * 0.34, nums, width=0.32, color=colors[i], label=label
            )
            right.bar_label(bars, fontsize=7, padding=1)
        right.set(
            title="Repair and edit without a template",
            ylabel=f"Designs passing both (of {len(ids)})",
            xticks=x,
            xticklabels=["Intact", "One side", "Both sides"],
            ylim=(0, len(ids) * 1.35),
        )
        right.legend(frameon=False, fontsize=7, loc="upper right")
        for ax in (left, right):
            ax.tick_params(length=3, width=0.6)
            ax.spines[["left", "bottom"]].set_linewidth(0.65)
        fig.savefig(a.output, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("collisions", "summary", "output"):
        p.add_argument(n, type=Path)
    plot(p.parse_args())
