"""Plot the effect of observation time and the edit failures hidden by the repair tolerance."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def run(a):
    rates = {(r["method"], r["arm"]): int(r["correct"]) for r in table(a.decisions)}
    grades = {(int(r["rank"]), r["method"], r["arm"]): r for r in table(a.edits)}
    fig, (ax, edit) = plt.subplots(
        1,
        2,
        figsize=(7.05, 2.9),
        gridspec_kw={"width_ratios": [1.15, 1]},
        layout="constrained",
    )
    colors = {"frozen": "#206374", "fine_ruler": "#c37829", "ruler_3mm": "#595568"}
    for i, (m, label) in enumerate(
        (
            ("frozen", "Frozen v2"),
            ("fine_ruler", "Fine ruler"),
            ("ruler_3mm", "3 mm ruler"),
        )
    ):
        xs = [j + (i - 1) * 0.24 for j in range(3)]
        ys = [rates[m, arm] for arm in ("original", "plain", "full")]
        ax.bar(xs, ys, 0.22, color=colors[m], label=label)
        for x, y in zip(xs, ys, strict=True):
            ax.text(x, y + 0.23, str(y), ha="center", va="bottom", fontsize=7)
    ax.set(
        xticks=[0, 1, 2],
        xticklabels=["Original", "Both plain", "Both full"],
        ylim=(0, 20.9),
        yticks=[0, 6, 12, 18],
        ylabel="Designs with both sides correct",
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=3,
        fontsize=7,
        frameon=False,
        columnspacing=0.7,
        handlelength=0.85,
    )
    ax.set_title("A   Original intent read from each paper", loc="left", fontsize=9)
    ranks = sorted(
        n
        for n, m, arm in grades
        if arm == "plain" and m == "ruler" and grades[n, m, arm]["joint"] == "0"
    )
    if ranks != [8, 13, 16]:
        raise ValueError("Mixed cohort or grading rule changed")
    for n in range(1, 19):
        for m in ("ruler", "fine_ruler", "model"):
            for k in ("repair_mm", "edit_mm"):
                value = float(grades[n, m, "plain"][k])
                if abs(value - float(grades[n, m, "full"][k])) > 1e-6 or (
                    m == "model"
                    and abs(value - float(grades[n, "fine_ruler", "plain"][k])) > 1e-6
                ):
                    raise ValueError("Receipt or reader outcomes differ")
    edit.axhline(3, color="#999999", ls="--", lw=1)
    edit.text(1.2, 3.4, "3 mm tolerance", ha="right", color="#555555", fontsize=7)
    for n, mark in zip(ranks, ("o", "s", "^"), strict=True):
        for m, color in (
            ("ruler", colors["ruler_3mm"]),
            ("fine_ruler", colors["frozen"]),
        ):
            r = grades[n, m, "plain"]
            edit.plot(
                [0, 1],
                [float(r[k]) for k in ("repair_mm", "edit_mm")],
                color=color,
                marker=mark,
                ms=4,
                lw=1.5,
            )
            if m == "ruler":
                edit.text(
                    1.025,
                    float(r["edit_mm"]),
                    f"#{n}",
                    fontsize=7,
                    va="center",
                    color=color,
                )
    edit.set(
        xticks=[0, 1],
        xticklabels=["Repair", "Next edit"],
        xlim=(-0.14, 1.25),
        ylim=(-0.5, 18.5),
        yticks=[0, 3, 6, 9, 12, 15, 18],
        ylabel="Maximum contour error (mm)",
    )
    edit.set_title("B   Three weakly gathered sleeves", loc="left", fontsize=9)
    edit.legend(
        handles=[
            Line2D([0], [0], color=colors["ruler_3mm"], label="3 mm ruler"),
            Line2D([0], [0], color=colors["frozen"], label="Fine ruler / v2"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=2,
        frameon=False,
        fontsize=7,
        columnspacing=0.9,
        handlelength=1.2,
    )
    for axis in (ax, edit):
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=8)
        axis.yaxis.label.set_size(8)
    fig.savefig(a.out, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("decisions", "edits", "out"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
