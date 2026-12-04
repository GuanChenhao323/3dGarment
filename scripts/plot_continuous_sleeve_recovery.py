"""Show per-design paper errors from absolute and paired original surface areas."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from summarize_sleeve_material_repair import read


def panel(ax, roster, path, title):
    data = {(int(r["rank"]), r["method"]): r for r in read(path)}
    methods = ("archived_contour", "draped_panels", "draped_panels_ratio")
    colors = ("#445060", "#197773", "#ba5635")
    marks = ("_", "o", "D")
    ax.axhline(3, linewidth=1, linestyle="--", color="#555555", zorder=0)
    for i, rank in enumerate(roster):
        positions = []
        for j, (m, color, marker) in enumerate(
            zip(methods, colors, marks, strict=True)
        ):
            r = data.get((rank, m))
            if r and r["repair_mm"]:
                error = float(r["repair_mm"])
                ax.scatter(
                    i, error, s=24 if j else 40, color=color, marker=marker, zorder=3
                )
                if j:
                    positions.append(error)
        if len(positions) == 2:
            ax.plot([i, i], positions, lw=1, color="#898989")
        elif not positions:
            ax.text(i, 0.05, "脳", ha="center", transform=ax.get_xaxis_transform())
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xticks(range(len(roster)), labels=[str(n) for n in roster], fontsize=7)
    ax.set_yscale("log")
    ax.set_xlim(-0.6, len(roster) - 0.4)
    ax.set_ylabel("Repair error (mm)", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return [
        Line2D([], [], marker=m, color=c, ls="", label=l)
        for m, c, l in zip(
            marks,
            colors,
            (
                "Original flat areas",
                "Absolute draped areas",
                "Paired draped area ratios",
            ),
            strict=True,
        )
    ]


def run(a):
    ranks = sorted({int(r["rank"]) for r in read(a.contacts)})
    if len(ranks) != 16:
        raise ValueError("Incomplete development cohort")
    groups = [(ranks, a.development, "Development garments in frozen source order")]
    if a.test:
        roster = [int(r["rank"]) for r in read(a.coverage)]
        if roster != list(range(1, 10)):
            raise ValueError("Missing independently enrolled designs")
        groups.append((roster, a.test, "Independent test garments in enrollment order"))
    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(
            len(groups),
            1,
            squeeze=False,
            sharey=True,
            figsize=(6.7, 1.9 * len(groups) + 0.75),
        )
        for ax, group in zip(axes[:, 0], groups, strict=True):
            handles = panel(ax, *group)
        handles.append(
            Line2D([], [], ls="--", lw=1, color="#555555", label="3 mm tolerance")
        )
        fig.legend(handles=handles, ncol=2, loc="lower center", frameon=False)
        fig.subplots_adjust(
            left=0.12,
            right=0.98,
            bottom=0.72 / fig.get_figheight(),
            top=0.9,
            hspace=0.65,
        )
        fig.savefig(a.out, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("development", "contacts", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--coverage", type=Path)
    run(parser.parse_args())
