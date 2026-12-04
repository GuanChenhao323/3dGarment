"""Draw one measured flat-paper confusion graph and its paired editing results."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def draw(a):
    (cert,) = read(a.certificate)
    if cert["triangle_certified"] != "1":
        raise ValueError("A complete measured triangle is required")
    data = read(a.summary)
    pairs = {"below", "triangle_ac", "triangle_bc"}
    methods = [
        ("received", "Received geometry"),
        ("conditional_class", "Ask for class if split"),
        ("class_order", "Class + relative length"),
        ("measured_1bit", "Archive: 1 bit"),
        ("measured_2bit", "Archive: 2 bits"),
        ("measured_adaptive", "Query source measure"),
    ]
    vertices = [(0.20, 0.19), (0.80, 0.19), (0.50, 0.85)]
    with plt.rc_context(
        {
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(7.1, 2.65), gridspec_kw={"width_ratios": [1, 1.25]}
        )
        for i, j, name, dx, dy in (
            (0, 1, "below", 0, -0.115),
            (0, 2, "triangle_ac", -0.10, 0.02),
            (1, 2, "triangle_bc", 0.10, 0.02),
        ):
            x, y = vertices[i]
            u, v = vertices[j]
            left.plot([x, u], [y, v], c="#777777", lw=1.4, zorder=1)
            left.text(
                (x + u) / 2 + dx,
                (y + v) / 2 + dy,
                f"{float(cert[name + '_bound_mm']):.2f} mm",
                ha="center",
                va="center",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.7},
            )
        for (x, y), q in zip(vertices, ("1.04", "1.08", "1.16"), strict=True):
            left.text(
                x,
                y,
                q,
                ha="center",
                va="center",
                weight="bold",
                color="white",
                bbox={"boxstyle": "round,pad=.36", "fc": "#3e6279", "ec": "none"},
            )
        left.set(xlim=(0, 1), ylim=(-0.03, 1.08))
        left.axis("off")
        left.set_title(
            "Three possible source ratios", loc="left", fontsize=9, weight="bold"
        )
        for n, (method, _) in enumerate(methods):
            matches = [
                r
                for r in data
                if r["pair"] in pairs and r["subset"] == "all" and r["method"] == method
            ]
            if len(matches) != 3 or sum(int(r["receipts"]) for r in matches) != 12:
                raise ValueError("Incomplete single-design evidence")
            val = sum(int(r["receipt_joint"]) for r in matches)
            right.barh(n, val, color="#447969" if n >= 4 else "#64849a", height=0.6)
            right.text(val + 0.18, n, str(val), va="center")
        right.set_yticks(range(len(methods)), [s for _, s in methods])
        right.invert_yaxis()
        right.set_xticks([0, 4, 8, 12])
        right.set_xlim(0, 13.4)
        right.tick_params(axis="y", length=0)
        right.set_xlabel("Repair and edit passes (12 receipts)")
        right.set_title(
            "Actions on the same design", loc="left", fontsize=9, weight="bold"
        )
        fig.tight_layout(w_pad=1)
        fig.savefig(a.output)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("certificate", "summary", "output"):
        p.add_argument(k, type=Path)
    draw(p.parse_args())
