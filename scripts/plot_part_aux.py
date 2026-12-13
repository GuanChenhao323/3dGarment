"""Plot all independent passes for the paired auxiliary supervision study."""

import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("raw", "equal", "measured", "program_fixed", "independent")
LABELS = (
    "Unsolved",
    "Equality",
    "Length-trained roles, 1.10",
    "Program-trained roles, 1.10",
    "Program-trained, learned ratio",
)
ARMS = ("plain", "both")


def results(folder):
    series = {}
    for file in ("part_raw", "part_role", "part_verify"):
        with (folder / (file + "_500.csv")).open(encoding="utf8", newline="") as f:
            for row in csv.DictReader(f):
                if row["support"] != "total" or row["method"] not in ARMS:
                    continue
                policy = row.get("policy", "raw")
                if policy == "declared":
                    policy = "program_fixed"
                key = row["method"], policy
                value = int(row["verified"]), int(row["t2"])
                if (
                    not (0 <= value[0] <= value[1] <= int(row["n"]) == 500)
                    or series.get(key, value) != value
                ):
                    raise ValueError("Different denominators or fixed controls")
                series[key] = value
    if set(series) != {(m, p) for m in ARMS for p in POLICIES}:
        raise ValueError("Missing policy")
    return series


def figure(data, plt):
    from matplotlib.lines import Line2D

    blue, red, ink = "#096d75", "#b84c19", "#1e3543"
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.248, right=0.97, top=0.77, bottom=0.21, wspace=0.12)
    upper = 25 * ((max(b for _, b in data.values()) + 24) // 25)
    for ax, m, title in zip(
        axes,
        ARMS,
        ("A   Action supervision", "B   Actions, panel identity and degree"),
        strict=True,
    ):
        ax.set_title(
            title, color=ink, loc="left", fontsize=10.5, pad=13, fontweight="bold"
        )
        ax.set(xlim=(-0.07 * upper, 1.08 * upper), ylim=(-0.5, 4.5))
        ax.set_xticks(list(range(0, upper + 1, 50)))
        ax.set_yticks(range(5), list(reversed(LABELS)))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dee4e7", lw=0.8)
        ax.tick_params(colors=ink, length=0, labelsize=9, pad=7)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i, p in enumerate(POLICIES):
            y = 4 - i
            a, b = data[m, p]
            ax.plot([a, b], [y, y], lw=2, color="#a9b8c0", zorder=1)
            for x, c, dx, align, mark in (
                (a, blue, -7, "right", "o"),
                (b, red, 7, "left", "D"),
            ):
                dy = (2 if dx < 0 else -2) if b - a < upper * 0.035 else 0
                ax.plot(x, y + dy * 0.03, marker=mark, ms=5, color=c)
                ax.annotate(
                    str(x),
                    (x, y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=align,
                    va="center",
                    color=c,
                    fontsize=9,
                    fontweight="bold",
                )
    handles = [
        Line2D([], [], marker=m, linestyle="none", color=c, label=s)
        for m, c, s in (("o", blue, "Whole-design verification"), ("D", red, "T2 pass"))
    ]
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.97, 1),
        frameon=False,
        ncol=2,
        fontsize=9,
    )
    fig.text(
        0.02,
        0.935,
        "Paired development results",
        fontsize=12,
        color=ink,
        fontweight="bold",
    )
    fig.text(
        0.60,
        0.044,
        "Designs passing out of 500, including generation failures in the denominator",
        ha="center",
        fontsize=9,
        color=ink,
    )
    return fig


def main():
    with TemporaryDirectory(dir=Path.home()) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update({"svg.hashsalt": "paired-aux-1212", "svg.fonttype": "none"})
        fig = figure(results(ROOT / "reports"), plt)
        fig.savefig(ROOT / "paper/part_aux.svg", metadata={"Date": None})
        plt.close(fig)
        svg = ROOT / "paper/part_aux.svg"
        svg.write_bytes(
            (
                "\n".join(
                    line.rstrip()
                    for line in svg.read_text(encoding="utf8").splitlines()
                )
                + "\n"
            ).encode("utf8")
        )


if __name__ == "__main__":
    main()
