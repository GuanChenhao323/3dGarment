"""Render paired changes of native sewn seam distance and declared 2D residual."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def draw(table, out):
    with table.open(newline="") as f:
        records = list(csv.DictReader(f))
    groups = {}
    for r in records:
        if r["arm"] in ("single", "four"):
            groups.setdefault((int(r["position"]), int(r["join"])), {})[r["arm"]] = r
    if len(groups) != 12 or any(set(v) != {"single", "four"} for v in groups.values()):
        raise ValueError("Expected all twelve matched joins")
    plt.rcParams.update(
        {"font.size": 9, "pdf.fonttype": 42, "font.family": "DejaVu Sans"}
    )
    fig, ax = plt.subplots(figsize=(6.7, 3.5), layout="constrained")
    styles = {
        "Restored": ("#22715d", "o"),
        "Newly invalid": ("#a14124", "s"),
        "Same status": ("#536276", "D"),
    }
    ax.axhline(0, color="#aaa", lw=0.75)
    ax.axvline(0, color="#aaa", lw=0.75)
    annotations = {
        (7, 3): ("7.3", (5, 4)),
        (10, 4): ("10.4", (-24, 5)),
        (10, 6): ("10.6", (-24, 5)),
        (10, 5): ("10.5", (6, -9)),
    }
    for key, v in groups.items():
        a, b = v["single"], v["four"]
        if a["declared_type"] != "gather" or b["declared_type"] != "gather":
            raise ValueError("Non-gather source")
        aa, bb = map(float, [a["achieved_residual_mm"], b["achieved_residual_mm"]])
        dx = bb - aa
        dy = float(b["curve_distance_mm"]) - float(a["curve_distance_mm"])
        group = (
            "Restored"
            if aa > 3 >= bb
            else "Newly invalid"
            if aa <= 3 < bb
            else "Same status"
        )
        c, m = styles[group]
        ax.scatter(
            dx, dy, c=c, marker=m, s=44, edgecolors="white", linewidths=0.5, zorder=3
        )
        if key in annotations:
            label, xy = annotations[key]
            ax.annotate(
                label,
                (dx, dy),
                xytext=xy,
                textcoords="offset points",
                color=c,
                fontsize=8,
            )
    ax.set(
        xlabel="Change in declared sewing-length residual (mm)",
        ylabel="Change in sewn curve distance (mm)",
        xlim=(-4, 4),
        ylim=(-0.65, 0.16),
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        handles=[
            Line2D([], [], marker=m, color=c, ls="", label=k)
            for k, (c, m) in styles.items()
        ],
        loc="lower right",
        frameon=False,
        fontsize=8,
    )
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("table", type=Path)
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    draw(a.table, a.out)
