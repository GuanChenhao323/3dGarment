"""Display the distinct evidence required for sleeve-side and gathering-amount recovery."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def run(a):
    grade = read(a.material) + read(a.model) + read(a.normalized)
    amounts = read(a.amounts)
    refs = {int(r["rank"]): r["source"] for r in grade}
    if len(refs) != 16:
        raise ValueError("Expected the full sixteen-design experiment")
    colors = ["#487773", "#b65c3c"]
    panels = [
        (
            "Selecting the side with the amount supplied",
            [
                "receipt_model",
                "panel_draped_normalized_area",
                "material_drape_free",
                "source_model",
            ],
            [
                "Generator on received paper",
                "Normalized original 3D sleeve area",
                "Four repaired panel areas vs. original 3D",
                "Archived generator decision",
            ],
        ),
        (
            "Selecting the amount with the side supplied",
            [
                "incoming",
                "original_4bit",
                "original_8bit",
                "original_ruler",
                "registered",
            ],
            [
                "Received seam lengths",
                "Original ruler, 4 bits",
                "Original ruler, 8 bits",
                "Original ruler, full precision",
                "Original program amount",
            ],
        ),
    ]
    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 1, figsize=(6.7, 4.6), height_ratios=[4, 5])
        fig.subplots_adjust(left=0.42, right=0.91, top=0.93, bottom=0.15, hspace=0.55)
        for i, (ax, (title, methods, names)) in enumerate(
            zip(axes, panels, strict=True)
        ):
            for j, removed in enumerate((True, False)):
                counts = []
                for m in methods:
                    if i == 0:
                        group = [
                            r
                            for r in grade
                            if r["method"] == m
                            and (
                                r["source"][("left", "right").index(r["damaged_side"])]
                                == "1"
                            )
                            == removed
                        ]
                    else:
                        group = [
                            r
                            for r in amounts
                            if r["method"] == m and bool(int(r["removed"])) == removed
                        ]
                    if len(group) != 16 or {int(r["rank"]) for r in group} != set(refs):
                        raise ValueError("Different damage or source roster")
                    counts.append(sum(int(r["joint"]) for r in group))
                bars = ax.barh(
                    np.arange(len(names)) + (j - 0.5) * 0.36,
                    counts,
                    height=0.34,
                    color=colors[j],
                    label=("Original gather deleted", "Extra gather added")[j],
                )
                ax.bar_label(bars, fontsize=7, padding=2)
            ax.set(
                yticks=np.arange(len(names)),
                yticklabels=names,
                xlim=(0, 17.5),
                xticks=[0, 4, 8, 12, 16],
            )
            ax.invert_yaxis()
            ax.set_title(title, loc="left", fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
        axes[-1].set_xlabel("Designs passing repair and subsequent edit (of 16)")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, ncol=2, loc="lower center", frameon=False)
        fig.savefig(a.output, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("material", "model", "normalized", "amounts", "output"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
