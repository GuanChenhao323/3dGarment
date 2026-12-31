"""Render the paired supervision check directly from the public 500-image tables."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
INK = "#153446"
MUTED = "#46606e"
RUST = "#a34418"
TEAL = "#006b63"
GRID = "#d6e2e6"


def load(name):
    with (HERE.parent / "reports" / (name + ".csv")).open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def figure():
    data = {
        r["method"]: r for r in load("measured_vote_scores") if r["support"] == "all"
    }
    pairs = {
        r["metric"]: r for r in load("measured_vote_pairs") if r["contrast"] == "vote"
    }
    if any(int(r["n"]) != 500 for r in data.values()):
        raise ValueError("Cohort")
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="494" viewBox="0 0 1140 494" role="img" aria-labelledby="title desc">',
        '<title id="title">Effect of training labels on the same generated drawings</title>',
        '<desc id="desc">Left, pass counts with length and procedure supervision. Right, the paired difference in percentage points and its 95 percent contour bootstrap interval. All 500 development attempts are retained.</desc>',
        '<rect width="1140" height="494" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, t, c=INK, size=16, b=False, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{700 if b else 400}" text-anchor="{anchor}">{t}</text>'
        )

    def line(x, y, u, v, c=GRID, w=1):
        out.append(
            f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}"/>'
        )

    def dot(x, y, c, r=6):
        out.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')

    def square(x, y):
        out.append(
            f'<rect x="{x - 6}" y="{y - 6}" width="12" height="12" fill="{RUST}"/>'
        )

    label(
        24,
        35,
        "What changes when the training program supplies the sewing instructions?",
        INK,
        25,
        True,
    )
    label(
        24,
        66,
        "One image decode per design   /   Identical raw Geometry drawings   /   500 development attempts",
        MUTED,
        17,
    )
    line(24, 84, 1116, 84)
    label(24, 116, "Pass counts", INK, 18, True)
    square(199, 110)
    label(215, 116, "From lengths", RUST)
    dot(373, 110, TEAL)
    label(389, 116, "From declarations", TEAL)
    label(601, 116, "Paired change in percentage points", INK, 18, True)
    label(1114, 116, "95% interval", MUTED, 16, False, "end")

    def left(x):
        return 189 + (x - 40) * 4.35

    def right(x):
        return 616 + 42 * x

    for x in range(40, 121, 20):
        line(left(x), 143, left(x), 385)
        label(left(x), 408, str(x), MUTED, 15, False, "middle")
    for x in range(0, 9, 2):
        line(right(x), 143, right(x), 385, MUTED if x == 0 else GRID)
        label(right(x), 408, str(x), MUTED, 15, False, "middle")
    for j, (k, name) in enumerate(
        (
            ("t2", "T2"),
            ("strict", "Strict"),
            ("verified", "Verified"),
            ("full_rule", "All requests"),
            ("joint", "Joint"),
        )
    ):
        y = 163 + j * 51
        a, b = (int(data[m][k]) for m in ("measured", "declared"))
        label(24, y + 6, name, INK, 17, k == "joint")
        line(left(a), y, left(b), y, "#94adb4", 3)
        square(left(a), y)
        dot(left(b), y, TEAL, 7)
        label(left(a) - 13, y + 6, a, RUST, 17, True, "end")
        label(left(b) + 13, y + 6, b, TEAL, 17, True)
        d, lo, hi = [int(pairs[k][f + "_ppm"]) / 10000 for f in ("delta", "lo", "hi")]
        if abs(d - (b - a) / 5) > 1e-6:
            raise ValueError("Unpaired")
        line(right(lo), y, right(hi), y, TEAL, 3)
        for x in (lo, hi):
            line(right(x), y - 6, right(x), y + 6, TEAL, 2)
        dot(right(d), y, TEAL, 7)
        label(
            1114,
            y + 6,
            f"{d:+.1f}   [{lo:.2f}, {hi:.2f}]",
            INK,
            16,
            k == "joint",
            "end",
        )
    line(24, 426, 1116, 426)
    label(
        24,
        453,
        "Joint requires independent verification, full reference instruction recovery and compliance with the proposed requests.",
        MUTED,
        16,
    )
    label(
        24,
        478,
        "Intervals resample 325 target contour groups. Unseen generated keys fall back to the corresponding training lookup.",
        MUTED,
        16,
    )
    return "\n".join(out + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    (HERE / "program_supervision.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
