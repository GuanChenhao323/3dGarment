"""Plot reconstructed sew-vertex agreement and independent published fabric observations."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def draw(data, output):
    with (data / "sewn_sleeve_material_marks.csv").open() as f:
        material = [r for r in csv.DictReader(f) if float(r["resolution_cm"]) == 1]
    with (data / "sewn_sleeve_ease_finish.csv").open() as f:
        finish = [r for r in csv.DictReader(f) if r["max_error_mm"]]
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(7, 2.52),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.32, 1]},
    )
    methods = [
        ("whole_ratio", "Uniform ratio"),
        ("known_halves", "Front/back totals"),
        ("reversed_donors", "Reversed segments"),
        ("nearest_ratio_donor", "One reference"),
        ("two_donors", "Two references"),
        ("known_divisions", "Supplied marks"),
    ]
    for y, (m, label) in enumerate(methods):
        rows = [r for r in material if r["method"] == m]
        assert len(rows) == 3
        n = sum(int(r["within_3_mm"]) for r in rows)
        a.barh(y, n, color="#15677c" if m == "two_donors" else "#83969a", height=0.55)
        a.text(n + 0.3, y, str(n), ha="left", va="center", fontsize=8)
    a.set_yticks(range(len(methods)), [label for _, label in methods])
    a.invert_yaxis()
    a.set_xlim(0, 23.5)
    a.set_xticks([0, 7, 14, 21])
    a.set_xlabel("Material marks within 3 mm (of 21)")
    a.set_title("A   Reconstructed sewing correspondence", loc="left", fontsize=10)
    b.axvspan(0, 3, color="#e8f2f2")
    b.axvline(3, color="#315b60", lw=0.8, ls="--")
    for y, (level, color) in enumerate((("poor", "#a34b21"), ("good", "#15677c"))):
        xs = sorted(
            float(r["max_error_mm"]) for r in finish if r["appearance"] == level
        )
        locations = []
        for x in xs:
            for shift in (0, 1, -1, 2, -2, 3, -3):
                if all(abs(x - v) > 0.27 or s != shift for v, s in locations):
                    locations.append((x, shift))
                    break
            else:
                raise ValueError("Overlapping fabric markers")
        b.scatter(
            [v for v, _ in locations],
            [y + 0.09 * s for _, s in locations],
            s=18,
            color=color,
            linewidths=0.3,
            edgecolors="white",
            zorder=3,
        )
    b.set_yticks([0, 1], ["Poor", "Good"])
    b.set_ylim(-0.44, 1.46)
    b.set_xlim(-0.15, 7.75)
    b.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    b.set_xlabel("Larger sewn-length error (mm)")
    b.set_title("B   Published finish ratings", loc="left", fontsize=10)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.xaxis.label.set_size(9)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    draw(a.reports, a.out)
