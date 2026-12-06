"""Plot every contact-valid wrong/correct pair, using the paired sleeve-cap shapes."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def run(a):
    rows = {}
    for path in a.files:
        with path.open(newline="") as source:
            for r in csv.DictReader(source):
                if r["points_per_track"] != "101" or r["method"] not in (
                    "receipt_model",
                    "source_model",
                ):
                    continue
                group = (int(r["rank"]), r["changed"], r["step"])
                key = group, r["method"], r["side"]
                if key in rows:
                    raise ValueError("Repeated side or action")
                rows[key] = r
    groups = [
        g
        for g in sorted(
            {k[0] for k in rows}, key=lambda g: (g[0], g[1], g[2] != "repair")
        )
        if all(
            (g, m, s) in rows
            for m in ("receipt_model", "source_model")
            for s in ("left", "right")
        )
    ]
    fig, axes = plt.subplots(
        1, 2, figsize=(7.3, 2.35), sharex=True, sharey=True, layout="constrained"
    )
    labels = []
    for y, g in enumerate(groups):
        rank, changed, step = g
        intended = {309: "right", 353: "left"}[rank]
        event = "deleted" if changed == intended else "added"
        labels.append(f"{rank} · {event} {changed} gather · {step}")
        for ax, side in zip(
            axes, (changed, "right" if changed == "left" else "left"), strict=True
        ):
            old, new = [rows[g, m, side] for m in ("receipt_model", "source_model")]
            if old["reference"] != new["reference"]:
                raise ValueError("Different native reference")
            x1, x2 = [float(r["rigid_aligned_mm"]) for r in (old, new)]
            ax.plot([x1, x2], [y, y], color=".68", zorder=1)
            ax.plot(
                x1,
                y,
                "o",
                color="#874523",
                markerfacecolor="white",
                label="Receipt model" if y == 0 else None,
            )
            ax.plot(
                x2,
                y,
                "D",
                color="#126078",
                markersize=5,
                label="Corrected cut" if y == 0 else None,
            )
    for ax, title in zip(axes, ("Changed side", "Opposite side"), strict=True):
        ax.set(title=title, yticks=range(len(labels)), yticklabels=labels)
        ax.grid(axis="x", color=".9")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=8)
    axes[0].invert_yaxis()
    axes[-1].legend(frameon=False, loc="lower right", fontsize=7)
    fig.supxlabel("Rigid-aligned sleeve-cap RMS error (mm)", fontsize=10)
    fig.savefig(a.output)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("files", nargs="+", type=Path)
    run(p.parse_args())
