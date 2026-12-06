"""Show how a transferred breakpoint maps distinct sleeve commands to the same response."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def records(path, rule):
    with path.open(newline="") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["edition"] == "1"
            and r["side"] == "right"
            and r.get("method", r.get("mode")) == rule
        ]
    rows.sort(key=lambda r: int(r["stratum"]))
    if [int(r["stratum"]) for r in rows] != list(range(16)):
        raise ValueError("Expected sixteen matched right-gather commands")
    return rows


def plot(a):
    old = records(a.transfer, "joint6")
    new = records(a.program, "joint6")
    if [r["length"] for r in old] != [r["length"] for r in new]:
        raise ValueError("Private commands differ")
    x = [float(r["length"]) for r in new]
    (split,) = {float(r["split"]) for r in new}
    with plt.rc_context(
        {
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    ):
        fig, (top, bottom) = plt.subplots(
            2, 1, sharex=True, figsize=(3.7, 3.45), layout="constrained"
        )
        for ax in (top, bottom):
            ax.axvline(split, ls=":", lw=0.9, color="0.4", zorder=0)
        top.plot([x[0], x[-1]], [x[0], x[-1]], lw=0.7, color="0.8", zorder=0)
        bottom.axhline(3, lw=0.8, ls="--", color="0.4", zorder=0)
        bottom.text(0.60, 3.65, "3 mm", ha="right", color="0.3", fontsize=7)
        for rows, label, color, marker in (
            (old, "Transferred split", "#a64b16", "o"),
            (new, "Native-rule split", "#006780", "x"),
        ):
            for ax, field in ((top, "decoded_length"), (bottom, "edit_mm")):
                style = (
                    {"facecolors": "none", "edgecolors": color}
                    if marker == "o"
                    else {"color": color}
                )
                ax.scatter(
                    x,
                    [float(r[field]) for r in rows],
                    marker=marker,
                    s=20,
                    linewidths=1,
                    label=label,
                    **style,
                )
        top.set_ylabel("Decoded parameter")
        top.legend(
            frameon=True, framealpha=1, edgecolor="none", loc="upper left", fontsize=7.5
        )
        bottom.set_ylabel("Edited boundary\nerror (mm)")
        bottom.set_xlabel("Source sleeve-length parameter")
        bottom.set_ylim(-0.8, 20.5)
        fig.align_ylabels()
        fig.savefig(a.output, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("transfer", "program", "output"):
        p.add_argument(key, type=Path)
    plot(p.parse_args())
