"""Plot one registered transfer error through paper, welding, and an accepted drape."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path, stage):
    with path.open(newline="") as stream:
        return {
            (r["panel_a"], r["edge_a"], r["panel_b"], r["edge_b"]): r
            for r in csv.DictReader(stream)
            if r["method"] == "joint6"
            and r["stage"] == stage
            and r["panel_a"].endswith("_sleeve_b")
            and r["panel_b"].endswith("_sleeve_f")
        }


def plot(a):
    paper = read(a.paper, "edit")
    welded = read(a.welded, "welded")
    settled = read(a.settled, "settled")
    if len(paper) != 4 or set(paper) != set(welded) or set(welded) != set(settled):
        raise ValueError("Unmatched front--back material seams")
    keys = sorted(paper)
    x = np.arange(4)
    with plt.rc_context(
        {
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    ):
        fig, (l, r) = plt.subplots(1, 2, figsize=(6.9, 2.65), layout="constrained")
        for ax in (l, r):
            ax.set_xticks(x, ["Left 1", "Left 2", "Right 1", "Right 2"])
            ax.axhline(0, color="0.65", lw=0.65, zorder=0)
        for offset, stage, m, color, marker in (
            (-0.17, paper, "Paper", "#909090", "s"),
            (0, welded, "Welded", "#367a91", "o"),
            (0.17, settled, "Settled", "#b85021", "D"),
        ):
            val = [
                (float(stage[k]["a_delta_mm"]) + float(stage[k]["b_delta_mm"])) / 2
                if stage is paper
                else float(stage[k]["length_delta_mm"])
                for k in keys
            ]
            l.scatter(x + offset, val, label=m, color=color, marker=marker, s=25)
            if stage is not paper:
                r.scatter(
                    x + offset,
                    [float(stage[k]["endpoint_mm"]) for k in keys],
                    color=color,
                    marker=marker,
                    s=25,
                )
        l.set_ylabel("Candidate minus target length (mm)")
        r.set_ylabel("Maximum endpoint distance (mm)")
        l.set_ylim(-23, 2)
        r.set_ylim(-1, 26)
        fig.legend(
            *l.get_legend_handles_labels(),
            loc="outside lower center",
            ncols=3,
            frameon=False,
        )
        fig.savefig(a.out, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paper", "welded", "settled", "out"):
        p.add_argument(k, type=Path)
    plot(p.parse_args())
