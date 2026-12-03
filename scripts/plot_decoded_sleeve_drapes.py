"""Compare mesh resolution and actual reconstructed lengths on the same curved seam."""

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


def plot(a):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")
    for path, color, offset, shape, label in (
        (a.coarse, "#246962", -0.9, "o", "8 mm mesh"),
        (a.fine, "#a55122", 0.9, "s", "4 mm mesh"),
    ):
        rows = [r for r in table(path) if r["test_cap"] == r["reference_cap"]]
        if len(rows) != 8:
            raise ValueError("Incomplete resolution study")
        for r in rows:
            x = (
                float(r["test_cap"])
                + offset
                + (-0.32 if r["test_start"] == "0" else 0.32)
            )
            ax.scatter(
                x,
                float(r["drop_mm"]),
                marker=shape if int(r["usable_test"]) else "x",
                s=23,
                color=color,
            )
    ax.set(
        xlabel="Cap sewing length (mm)",
        ylabel="Hem drop below mount (mm)",
        title="Mounted curved seam",
        xticks=[200, 220, 240, 264],
    )
    handles = [
        Line2D([], [], ls="", marker=m, c=c, label=l, ms=5)
        for m, c, l in (
            ("o", "#246962", "8 mm"),
            ("s", "#a55122", "4 mm"),
            ("x", "#555555", "Failed quality"),
        )
    ]
    ax.legend(handles=handles, frameon=False, fontsize=7, loc="upper left")
    rows = table(a.decoded)
    if len(rows) != 64:
        raise ValueError("Incomplete decoded roster")
    for i, (src, inc) in enumerate(((200, 240), (240, 200))):
        for j, (m, c) in enumerate(
            (("keep", "#737d87"), ("matched", "#246962"), ("supplied", "#a55122"))
        ):
            group = [
                r
                for r in rows
                if int(r["source"]) == src
                and int(r["receipt"]) == inc
                and r["method"] == m
            ]
            if len(group) != 4:
                raise ValueError("Missing seed or stage")
            for r in group:
                x = (
                    i
                    + (j - 1) * 0.195
                    + (-0.022 if r["seed"] == "0" else 0.022)
                    + (-0.045 if r["phase"] == "repair" else 0.045)
                )
                bx.scatter(
                    x,
                    float(r["hem_error_mm"]),
                    c=c,
                    marker=("o" if r["phase"] == "repair" else "^")
                    if int(r["usable"])
                    else "x",
                    s=22,
                )
    bx.axhline(3, c="#555555", lw=0.8, ls=":")
    bx.set(
        title="Error against intended hem",
        ylabel="Drop/depth error (mm)",
        xticks=[0, 1],
        xticklabels=["240 to 200 mm", "200 to 240 mm"],
        xlabel="Received to intended sewing length",
    )
    bx.legend(
        handles=[
            Line2D([], [], c=c, lw=3, label=l)
            for c, l in (
                ("#737d87", "Keep"),
                ("#246962", "3 bits"),
                ("#a55122", "Exact"),
            )
        ],
        loc="center",
        fontsize=7,
        ncols=3,
        frameon=False,
    )
    for p in (ax, bx):
        p.spines[["top", "right"]].set_visible(False)
        p.set_axisbelow(True)
        p.grid(axis="y", color="#e4e7e6", lw=0.6)
        p.tick_params(labelsize=8)
        p.title.set_fontsize(10)
        p.xaxis.label.set_fontsize(8)
        p.yaxis.label.set_fontsize(8)
    fig.savefig(a.out)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("coarse", "fine", "decoded", "out"):
        p.add_argument(k, type=Path)
    plot(p.parse_args())
