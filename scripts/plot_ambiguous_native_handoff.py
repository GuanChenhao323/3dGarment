"""Plot end-to-end outcomes and the exact four-history conflict graphs from the scalar reports."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def rows(root, stem):
    for group in ("pilot", "followup", "tail"):
        with (root / f"{stem}_{group}.csv").open(newline="") as f:
            for r in csv.DictReader(f):
                yield (group, int(r["rank"])), r


def draw(reports, out):
    counts = defaultdict(Counter)
    for _, r in rows(reports, "ambiguous_native_handoff"):
        counts[r["method"]][r["receipt"]] += int(r["joint"])
    proofs = defaultdict(list)
    graphs = defaultdict(set)
    for key, r in rows(reports, "ambiguous_message_alphabet"):
        if r["min_messages_lower"] != r["min_messages_upper"]:
            raise ValueError("Unresolved codebook")
        proofs[key].append(int(r["min_messages_lower"]))
    for key, r in rows(reports, "ambiguous_native_bounds"):
        if r["conflict"] == "1":
            graphs[key].add(
                tuple(
                    sorted(
                        (
                            (r["side_a"], int(r["first"])),
                            (r["side_b"], int(r["second"])),
                        )
                    )
                )
            )
    groups = defaultdict(list)
    for k, x in proofs.items():
        groups[sum(x)].append(k)
    if set(groups) != {2, 4}:
        raise ValueError("Unexpected certificate sizes")
    fig = plt.figure(figsize=(7, 2.85), layout="constrained")
    area = fig.add_gridspec(1, 3, width_ratios=[2.2, 1, 1])
    ax = fig.add_subplot(area[0, 0])
    colors = ("#286478", "#D38742")
    methods = [
        ("equalize", "Equalize"),
        ("longer", "Longer side"),
        ("side_donor_redraw", "Side + donor redraw"),
        ("side_flat", "Side + flat transfer"),
        ("side_global", "Side + all origins"),
        ("side_mounted", "Side + sleeve mounts"),
        ("source_edition_redraw", "Side + source edition"),
    ]
    for i, (m, _) in enumerate(methods):
        p, b = (counts[m][k] for k in ("plain", "both"))
        ax.barh(i, p, color=colors[0], height=0.61)
        ax.barh(i, b, left=p, color=colors[1], height=0.61)
        ax.text(p + b + 1, i, str(p + b), va="center", fontsize=7)
    ax.set_yticks(range(len(methods)), [x[1] for x in methods], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 72)
    ax.set_xticks([0, 16, 32, 48, 64])
    ax.set_xlabel("Joint passes (64 handoffs)", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Repair and subsequent edit", loc="left", fontsize=9, weight="bold")
    ax.legend(
        [Line2D([], [], color=x, lw=5) for x in colors],
        ["Two plain", "Two gathered"],
        title="Received cut",
        loc="upper left",
        bbox_to_anchor=(0, -0.22),
        ncol=2,
        frameon=False,
        fontsize=6.8,
        title_fontsize=7,
    )
    coords = {
        ("left", 0): (-0.70, 0.57),
        ("left", 1): (-0.70, -0.57),
        ("right", 0): (0.70, 0.57),
        ("right", 1): (0.70, -0.57),
    }
    for j, n in enumerate((2, 4), 1):
        a = fig.add_subplot(area[0, j])
        shapes = {frozenset(graphs[k]) for k in groups[n]}
        if len(shapes) != 1:
            raise ValueError("Different conflicts within grouped diagrams")
        for u, v in next(iter(shapes)):
            x, y = zip(coords[u], coords[v], strict=True)
            a.plot(x, y, color="#697480", lw=1.1, zorder=1)
        for (side, edition), (x, y) in coords.items():
            a.scatter(
                x, y, s=385, color="#F0F4F5", edgecolor="#374651", zorder=2, linewidth=1
            )
            a.text(
                x,
                y,
                ("L" if side == "left" else "R") + str(edition + 1),
                ha="center",
                va="center",
                fontsize=8,
                zorder=3,
            )
        a.set(xlim=(-1.15, 1.15), ylim=(-1.1, 1.1), aspect="equal")
        a.axis("off")
        a.set_title(
            f"{int(n).bit_length() - 1} bit"
            + ("s" if n > 2 else "")
            + f" · {len(groups[n])} designs",
            fontsize=8.5,
            weight="bold",
        )
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    draw(a.reports, a.out)
