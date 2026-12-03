"""Plot measured length and whole-garment outcomes for paired native editing conditions."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def matched(path, method):
    with path.open() as stream:
        rows = [
            r
            for r in csv.DictReader(stream)
            if r["method"] == method
            and r["status"] == "scored"
            and r["mode"] in ("received", "archived")
        ]
    indexed = {(r["history"], int(r["rank"]), r["mode"]): r for r in rows}
    ids = sorted({(h, n) for h, n, _ in indexed})
    if len(indexed) != len(rows) or any(
        (h, n, m) not in indexed for h, n in ids for m in ("received", "archived")
    ):
        raise ValueError("Expected paired source conditions")
    return ids, indexed


def draw(data, out):
    ids, p = matched(data / "official_aipparel_size_transfer_72.csv", "generator_size")
    other, q = matched(
        data / "official_aipparel_given_reach_72.csv", "given_target_reach"
    )
    if ids != other or len(ids) != 23:
        raise ValueError("The two interventions must use the same 23 donors")
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(6.8, 2.95),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.32, 1]},
    )
    for history, marker, color, label in (
        ("plain", "o", "#234e70", "Plain"),
        ("gather", "^", "#be6318", "Gathered"),
    ):
        pairs = [
            (
                float(p[h, n, "received"]["reach_error_mm"]),
                float(p[h, n, "archived"]["reach_error_mm"]),
            )
            for h, n in ids
            if h == history
        ]
        a.scatter(
            *zip(*pairs, strict=True),
            marker=marker,
            s=27,
            color=color,
            alpha=0.85,
            linewidths=0.35,
            edgecolors="white",
            label=label,
            zorder=3,
        )
    lim = max(float(r["reach_error_mm"]) for r in p.values()) * 1.05
    a.plot([0, lim], [0, lim], color=".55", linestyle="--", linewidth=0.8)
    a.set(
        xlim=(0, lim),
        ylim=(0, lim),
        aspect="equal",
        xlabel="Damaged input (mm)",
        ylabel="Restored input (mm)",
    )
    a.set_title("A   Error in predicted sleeve length", loc="left", fontsize=9)
    a.legend(frameon=False, fontsize=7, loc="upper left")
    colors = ["#87929a", "#146e68"]
    for i, (table, label) in enumerate(((p, "Predicted"), (q, "Given"))):
        for j, mode in enumerate(("received", "archived")):
            count = sum(int(table[h, n, mode]["reorigin_full"]) for h, n in ids)
            x = i + (j - 0.5) * 0.31
            b.bar(x, count, 0.29, color=colors[j])
            b.text(x, count + 0.4, str(count), ha="center", fontsize=9)
    b.set(
        xticks=[0, 1],
        xticklabels=["Predicted length", "Given length"],
        ylim=(0, 25),
        yticks=[0, 5, 10, 15, 20, 23],
        ylabel="Whole garments passing (of 23)",
    )
    b.set_title("B   Match to the published edit", loc="left", fontsize=9)
    b.legend(
        handles=[
            Line2D([0], [0], marker="s", ls="none", color=c, label=t)
            for c, t in zip(colors, ("Damaged input", "Restored input"), strict=True)
        ],
        loc="upper left",
        frameon=False,
        fontsize=7,
    )
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
    fig.savefig(out, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    draw(a.data, a.out)
