"""Plot validated source settings and decoded program representatives for each common receipt."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def draw(source, output):
    grouped = defaultdict(list)
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream):
            grouped[row["window"], int(row["rank"])].append(row)
    examples = [("initial", 1), ("followup", 2), ("followup", 5)]
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.25))
    for ax, key in zip(axes, examples, strict=True):
        rows = sorted(grouped[key], key=lambda r: int(r["index"]))
        if [int(r["index"]) for r in rows] != list(range(17)) or any(
            r["joint"] != "1" for r in rows
        ):
            raise ValueError("Incomplete grid")
        x = [float(r["length"]) for r in rows]
        y = [float(r["decoded_length"]) for r in rows]
        a, b = (
            int(rows[0]["required_symbols_lower"]),
            int(rows[0]["native_symbols_upper"]),
        )
        count = f"{a} symbols" if a == b else f"{a}–{b} symbols"
        name = "Initial" if key[0] == "initial" else "Follow-up"
        ax.set_title(f"{name}, rank {key[1]}\n{count}", fontsize=10, loc="left")
        ax.plot(
            [x[0], x[-1]], [x[0], x[-1]], linestyle=":", linewidth=1, color="#767676"
        )
        ax.scatter(x, y, s=20, color="#086586", zorder=2)
        ax.set_aspect("equal", adjustable="box")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(labelsize=8)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_xlabel("Authored length fraction", fontsize=9)
    axes[0].set_ylabel("Decoded length fraction", fontsize=9)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    draw(args.source, args.output)
