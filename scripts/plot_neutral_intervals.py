"""Plot paired rule effects with common or policy-dependent starting coordinates."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
INK = "#18364C"
TEAL = "#007D73"
MUTED = "#52697C"


def read(suffix, early):
    prefix = "cone_" if early else "neutral_joint_"
    with (ROOT / "reports" / (prefix + suffix + ".csv")).open() as f:
        return list(csv.DictReader(f))


def figure(early=False):
    a = {
        (r["metric"], r["control"]): r
        for r in read("pairs", early)
        if r["support"] == "all" and r["method"] == "interval"
    }
    b = {
        (r["metric"], r["control"]): r
        for r in read("clusters", early)
        if r["scope"] == "exact" and r["method"] == "interval"
    }
    controls = ["equal", "ease_count", "separate", "categorical"]
    names = ["Equality", "Ease count", "Separate", "Categorical"]
    if early:
        controls = [
            "erase",
            "separate",
            "categorical",
            "equal",
            "ease_count",
            "measured",
        ]
        names = [
            "Erase",
            "Separate",
            "Categorical",
            "Equality",
            "Ease count",
            "Measured",
        ]
    plt.rcParams.update(
        {
            "svg.hashsalt": "early-intervals" if early else "neutral-intervals",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.3 if early else 4.4))
    fig.subplots_adjust(left=0.16, right=0.965, bottom=0.24, top=0.68, wspace=0.13)
    fig.text(
        0.02,
        0.9,
        "What changes when predicted allowances guide initial lengths?"
        if early
        else "What changes when the model predicts all seam operations?",
        weight="bold",
        size=15,
        color=INK,
    )
    fig.text(
        0.02,
        0.825,
        "Interval minus each control   /   500 development images   /   Difference in percentage points",
        size=10,
        color=MUTED,
    )
    for ix, (ax, metric, title) in enumerate(
        zip(
            axes,
            ["verified", "joint"],
            ["A   Geometric verification", "B   Verification and program recovery"],
            strict=True,
        )
    ):
        ax.set_title(title, loc="left", weight="bold", size=11, color=INK, pad=10)
        ax.set_xlim(*((-7.5, 17) if early else (-4.5, 14.5)))
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_xticks([-6, 0, 6, 12, 16] if early else [-4, 0, 4, 8, 12])
        ax.set_yticks(range(len(names)), names if ix == 0 else [""] * len(names))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E7EDF0")
        ax.axvline(0, lw=1.1, color=MUTED)
        ax.tick_params(length=0, pad=6, labelsize=10, labelcolor=INK)
        ax.spines[:].set_visible(False)
        for j, k in enumerate(controls):
            ra, rb = a[metric, k], b[metric, k]
            assert (
                ra["delta_ppm"] == rb["delta_ppm"]
                and ra["n"] == "500"
                and rb["groups"] == "325"
            )
            for r, dy, color, m in [(ra, -0.105, MUTED, "o"), (rb, 0.105, TEAL, "s")]:
                x, l, h = (int(r[t]) / 10000 for t in ("delta_ppm", "lo_ppm", "hi_ppm"))
                ax.plot([l, h], [j + dy] * 2, c=color, lw=1.8)
                ax.plot(x, j + dy, marker=m, ms=5, c=color)
    handles = [
        Line2D([], [], color=c, marker=m, lw=1.8, ms=5, label=t)
        for t, c, m in [
            ("Resample designs", MUTED, "o"),
            ("Resample reference graphs", TEAL, "s"),
        ]
    ]
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.01, 0.012),
        frameon=False,
        ncol=2,
        labelcolor=INK,
        fontsize=10,
    )
    fig.text(0.63, 0.055, "95% paired intervals, 10,000 draws", color=MUTED, size=10)
    return fig


def save(early=False):
    fig = figure(early)
    path = ROOT / (
        "paper/cone_intervals.svg" if early else "paper/neutral_intervals.svg"
    )
    fig.savefig(path, metadata={"Date": None})
    path.write_bytes(
        (
            "\n".join(x.rstrip() for x in path.read_text(encoding="utf8").splitlines())
            + "\n"
        ).encode()
    )
    plt.close(fig)


if __name__ == "__main__":
    save()
    save(True)
