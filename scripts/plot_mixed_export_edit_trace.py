"""Plot each declared sleeve state and both received-pattern outcomes from scalar reports."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle


def load(path, method):
    with path.open(newline="", encoding="utf8") as stream:
        return {
            (int(r["rank"]), r["arm"]): r
            for r in csv.DictReader(stream)
            if r["method"] == method
        }


def run(reports, dest):
    source = reports / "independent_mixed_export_actions.csv"
    heads = reports / "mixed_export_stemnet_forward_actions.csv"
    series = [
        ("StEm-Net CPU head", load(heads, "threshold")),
        ("One-to-one centers", load(source, "component_centers_mesh")),
        ("Adjacency and centers", load(source, "component_graph_mesh")),
        ("Known face labels", load(source, "registered")),
    ]
    optimized = reports / "mixed_export_stemnet_tto_actions.csv"
    if optimized.is_file():
        series.insert(1, ("StEm-Net optimized", load(optimized, "threshold")))
    start = reports / "mixed_export_stemnet_gpu_start_actions.csv"
    if start.is_file():
        series.insert(1, ("StEm-Net GPU start", load(start, "threshold")))
    likelihood = reports / "independent_mixed_export_likelihood.csv"
    if likelihood.is_file():
        series.append(("Role-specific area model", load(likelihood, "by_role")))
    states = {
        "00": "Plain",
        "10": "Left gather",
        "01": "Right gather",
        "11": "Both gathered",
    }
    keys = series[0][1]
    ordered = sorted(
        (n for n, arm in keys if arm == "plain"),
        key=lambda n: (list(states).index(keys[n, "plain"]["source_mask"]), n),
    )
    if not ordered or any(set(data) != set(keys) for _, data in series):
        raise ValueError("Mismatched paired cases")
    palette = {
        "Repair + edit pass": "#076a65",
        "Correct sides, CAD fails": "#9fc9c3",
        "Wrong sides": "#cb763e",
        "No output": "#d1d4d9",
    }

    def category(r):
        if not int(r["returned"]):
            return "No output"
        if int(r["joint"]):
            return "Repair + edit pass"
        return "Correct sides, CAD fails" if int(r["exact"]) else "Wrong sides"

    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42}
    )
    fig, ax = plt.subplots(figsize=(7.2, 2.35 + 0.18 * (len(series) - 4)))
    for col, n in enumerate(ordered):
        for row, (_, data) in enumerate(series):
            for half, arm in enumerate(("plain", "both_1.50")):
                ax.add_patch(
                    Rectangle(
                        (col + 0.06 + half * 0.45, row + 0.08),
                        0.43,
                        0.74,
                        facecolor=palette[category(data[n, arm])],
                        edgecolor="none",
                    )
                )
    for mask, label in states.items():
        cols = [
            j for j, n in enumerate(ordered) if keys[n, "plain"]["source_mask"] == mask
        ]
        center = (min(cols) + max(cols) + 1) / 2
        ax.text(center, -0.56, label, ha="center", va="center", weight="bold")
        ax.plot(
            [min(cols) + 0.05, max(cols) + 0.96],
            [-0.29, -0.29],
            color="#657071",
            lw=0.65,
        )
    ax.set_xlim(0, len(ordered))
    ax.set_ylim(len(series) - 0.02, -0.85)
    ax.set_xticks([i + 0.5 for i in range(len(ordered))], ordered, fontsize=7)
    ax.set_xlabel("Garment rank within the fixed test window", fontsize=8)
    ax.set_yticks(
        [i + 0.48 for i in range(len(series))], [name for name, _ in series], fontsize=8
    )
    ax.tick_params(length=0, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.legend(
        handles=[Patch(color=c, label=k) for k, c in palette.items()],
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=7,
        handlelength=0.9,
        columnspacing=1.35,
    )
    fig.subplots_adjust(left=0.21, right=0.99, top=0.96, bottom=0.33)
    fig.savefig(dest, metadata={"Title": "Paired sleeve repairs and edits"})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.reports, a.out)
