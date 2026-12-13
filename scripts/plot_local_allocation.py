"""Plot a synthetic join and paired aggregate outcomes. No garment samples needed."""

import csv
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from run_ratio_bounds import interval
from uniform_seam_runs import redistribute

ROOT = Path(__file__).resolve().parents[1]
INK = "#172f43"
SUB = "#445d72"
PLAIN = "#256887"
GATHER = "#bd5716"
ACCENT = "#006d61"
LIGHT = "#d7e3e8"


def synthetic():
    keys = [(("a", 0), ("b", 1)), (("a", 1), ("b", 0))]
    ops = {keys[0]: ["seam_equal", *keys[0]], keys[1]: ["gather", *keys[1], 1.3]}
    lengths = {keys[0][0]: 100, keys[0][1]: 100, keys[1][0]: 130, keys[1][1]: 100}
    ratio = redistribute(keys, ops, lengths.get)[keys[0]][3]
    rows = [
        (
            sum(lengths[e] for e in k) * ratio / (1 + ratio),
            sum(lengths[e] for e in k) / (1 + ratio),
        )
        for k in keys
    ]
    return ratio, rows


def build():
    ratio, pooled = synthetic()
    with (ROOT / "reports/run_pool.csv").open(encoding="utf8", newline="") as f:
        totals = {r["method"]: r for r in csv.DictReader(f) if r["support"] == "total"}
    fig = Figure(figsize=(12, 6.5), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1200), ylim=(650, 0))
    ax.axis("off")

    def label(x, y, s, size=11, color=INK, bold=False, align="left"):
        ax.text(
            x,
            y,
            s,
            ha=align,
            va="center",
            fontsize=size,
            color=color,
            fontweight="bold" if bold else "normal",
        )

    def line(x, y, x1, y1, col=LIGHT, width=1, style="-"):
        ax.plot([x, x1], [y, y1], color=col, lw=width, ls=style, solid_capstyle="round")

    label(
        34, 36, "The same total material can give different local fits", 19, INK, True
    )
    label(
        34,
        73,
        "Illustrative join in millimeters. Side A totals 230 mm and side B totals 200 mm in both allocations.",
        12,
        SUB,
    )
    for x, title, parts in [
        (34, "a   Local ratios of 1.00 and 1.30", [(100, 100), (130, 100)]),
        (630, "b   Uniform ratio of 1.15", pooled),
    ]:
        label(x, 122, title, 14, INK, True)
        for side, name in enumerate(("A", "B")):
            y = 158 + side * 52
            label(x, y + 18, name, 12, INK, True)
            u = x + 36
            for (a, b), color in zip(parts, (PLAIN, GATHER), strict=True):
                val = (a, b)[side]
                ax.add_patch(
                    Rectangle((u, y), val * 2, 36, facecolor=color, edgecolor="white")
                )
                label(u + val, y + 18, f"{val:.1f}", 11, "white", True, "center")
                u += val * 2
        for (a, b), center, col, kind, r in zip(
            parts,
            (135, 368),
            (PLAIN, GATHER),
            ("Plain", "Gather"),
            (1.0, 1.3),
            strict=True,
        ):
            label(
                x + center,
                276,
                f"{kind}  ·  {abs(a / r - b):.1f} mm error",
                11,
                col,
                True,
                "center",
            )
    line(34, 314, 1164, 314)
    label(34, 353, "c   Feasible ratios A/B", 14, INK, True)
    label(34, 390, "3 mm tolerance, at least half of each original length", 10.5, SUB)

    def pos(v):
        return 143 + (v - 0.9) * 780

    for y, a, k, r, name, col in [
        (458, 100, "seam_equal", None, "Plain", PLAIN),
        (523, 130, "gather", 1.3, "Gather", GATHER),
    ]:
        lo, hi = interval(a, 100, k, 0, r, 0.5)
        label(34, y, name, 11, col, True)
        line(pos(0.9), y, pos(1.4), y)
        line(pos(lo), y, pos(hi), y, col, 6)
        label(
            (pos(lo) + pos(hi)) / 2,
            y - 24,
            f"{lo:.3f} – {hi:.3f}",
            9.5,
            col,
            True,
            "center",
        )
    line(pos(ratio), 417, pos(ratio), 547, INK, 1.2, "--")
    for v in (0.9, 1, 1.1, 1.2, 1.3, 1.4):
        label(pos(v), 567, f"{v:.1f}", 10, SUB, False, "center")
    label(
        34,
        612,
        f"The uniform ratio {ratio:.2f} falls between the two intervals.",
        11,
        INK,
    )
    label(630, 353, "d   Generated joins", 14, INK, True)
    label(630, 390, "Runs passing both section checks, out of 128 selected", 10.5, SUB)
    label(1013, 429, "Local", 10.5, ACCENT, True, "right")
    label(1150, 429, "Uniform", 10.5, SUB, True, "right")
    for j, m in enumerate(("separate", "coupled", "measured")):
        y = 466 + j * 44
        row = totals[m]
        label(630, y, m.title(), 11, INK)
        n = int(row["critical"])
        x = int(row["local_solved"])
        line(760, y, 952, y, LIGHT, 8)
        line(760, y, 760 + 192 * x / n, y, ACCENT, 8)
        label(1013, y, str(x), 12, ACCENT, True, "right")
        label(1150, y, row["pool_solved"], 12, SUB, True, "right")
    label(
        630,
        612,
        "64 development designs, two runs each. Missing joins fail.",
        10.5,
        INK,
    )
    return fig


if __name__ == "__main__":
    with mpl.rc_context(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "paired-material",
            "font.family": "DejaVu Sans",
        }
    ):
        dst = ROOT / "paper/local_allocation.svg"
        build().savefig(dst, metadata={"Date": None})
        lines = dst.read_text(encoding="utf8").splitlines()
        dst.write_text(
            "".join(s.rstrip() + "\n" for s in lines), encoding="utf8", newline="\n"
        )
