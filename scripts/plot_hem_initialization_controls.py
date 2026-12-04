"""Compare two edits across three initializations of the same published target garment."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

METHODS = ("published_target", "received_five", "archived_five")


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def compare(scores, body, mode):
    marks = {r["method"]: r for r in rows(scores) if r["method"] in METHODS}
    geo = {
        r["method"]: r
        for r in rows(body)
        if r["mode"] == mode and r["method"] in METHODS
    }
    if marks.keys() != geo.keys() or set(marks) != set(METHODS):
        raise ValueError("Incomplete registered comparison")
    valid = {}
    for k in METHODS:
        a, b = marks[k], geo[k]
        if (
            int(a["completed"]) != 1
            or int(b["completed"]) != 1
            or int(b["oriented_closed"]) != 1
            or int(a["body"]) != int(b["solver_count"])
        ):
            raise ValueError("Unverified registration")
        valid[k] = int(a["static"]) and all(
            int(v) == 0
            for v in (
                a["body"],
                a["self_count"],
                a["triangle_pairs"],
                b["avatar_pairs"],
                b["inside_vertices"],
            )
        )
    prefix = "four_" if mode == "cold" else ""
    return {
        k: (
            bool(valid[k] and valid["published_target"]),
            float(marks[k][prefix + "cap_mm"]),
            float(marks[k][prefix + "hem_mm"]),
        )
        for k in METHODS[1:]
    }


def run(a):
    series = [
        compare(a.cold, a.original_body, "cold"),
        compare(a.common, a.original_body, "warm"),
        compare(a.cleared, a.cleared_body, "warm"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(5.7, 2.25), sharey=True)
    colors = ("#12645b", "#a1482f")
    for j, (ax, title) in enumerate(
        zip(axes, ("Sleeve cap", "Wrist hem"), strict=True), start=1
    ):
        for m, stats in enumerate(series):
            vals = [stats[k][j] for k in METHODS[1:]]
            ax.plot(vals, [m, m], color="#a5a5a5", linewidth=1, zorder=1)
            for i, k in enumerate(METHODS[1:]):
                ok = stats[k][0]
                ax.scatter(
                    vals[i],
                    m,
                    marker=("o", "s")[i],
                    s=36,
                    facecolors=colors[i] if ok else "white",
                    edgecolors=colors[i],
                    linewidths=1.2,
                    zorder=2,
                )
        ax.set_xlim(left=-0.09)
        ax.set_ylim(2.45, -0.45)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("Mean discrepancy (mm)", fontsize=8)
        ax.tick_params(axis="both", labelsize=8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=0.18)
    axes[0].set_yticks(range(3), ["Native placement", "Published pose", "Cleared pose"])
    handles = [
        Line2D(
            [],
            [],
            marker=m,
            color=c,
            markerfacecolor="white",
            linestyle="none",
            label=t,
        )
        for m, c, t in zip(
            ("o", "s"), colors, ("Direct edit", "Repair then edit"), strict=True
        )
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.23, right=0.98, top=0.87, bottom=0.34, wspace=0.16)
    fig.savefig(a.output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cold", "common", "cleared", "original_body", "cleared_body", "output"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
