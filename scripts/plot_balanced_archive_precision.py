"""Plot the paired repair-and-edit success rate for both archived-source representations."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot(files, output):
    bits = (3, 4, 5, 6, 8)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.65), sharey=True)
    for ax, (n, path) in zip(axes, files, strict=True):
        with path.open(newline="") as f:
            data = {r["method"]: r for r in csv.DictReader(f) if r["group"] == "all"}
        if any(int(r["designs"]) != n for r in data.values()):
            raise ValueError("Unexpected cohort denominator")
        for family, color, marker, style in (
            ("uniform", "#57606a", "s", "--"),
            ("reserved", "#00756b", "o", "-"),
        ):
            values = [100 * int(data[f"{family}{b}"]["all_four"]) / n for b in bits]
            ax.plot(
                bits, values, marker=marker, color=color, linestyle=style, markersize=4
            )
        measured = 100 * int(data["measured"]["all_four"]) / n
        ax.axhline(measured, color="#935b20", linestyle=":", zorder=0)
        ax.set_title(f"{n} designs", fontsize=10)
        ax.set_xticks(bits)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylim(-5, 105)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Designs passing all four (%)", fontsize=9)
    fig.supxlabel("Bits stored per sleeve design", y=0.16, fontsize=9)
    styles = [
        ("Uniform cells", "#57606a", "s", "--"),
        ("Equality symbol", "#00756b", "o", "-"),
        ("Unquantized ratio", "#935b20", None, ":"),
    ]
    keys = [
        Line2D([], [], color=c, marker=m, linestyle=l, markersize=4, label=label)
        for label, c, m, l in styles
    ]
    fig.legend(handles=keys, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.34, top=0.88, wspace=0.2)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("summary24", "summary17", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    plot([(24, a.summary24), (17, a.summary17)], a.out)
